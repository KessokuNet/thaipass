import { z } from "zod";

import { randomHex } from "./lib/id";

/**
 * AI Pass carries text only, so tools travel in the prompt: the model is told
 * which tools exist and asked to call one with a fenced `tool_call` block
 * holding one JSON object, and the reply is split back into text and calls.
 */

export interface ToolDefinition {
  readonly name: string;
  readonly description?: string;
  readonly inputSchema?: unknown;
}

export const toolInputSchema = z.record(z.string(), z.unknown());

export type ToolInput = z.infer<typeof toolInputSchema>;

export interface ToolCall {
  readonly id: string;
  readonly name: string;
  readonly input: ToolInput;
}

export type ReplyPart =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "call"; readonly call: ToolCall };

export interface ReplySplitter {
  readonly push: (text: string) => ReplyPart[];
  readonly flush: () => ReplyPart[];
}

export const FENCE_OPEN = "```tool_call\n";
export const FENCE_CLOSE = "\n```";
/** Some models write the call as a tag instead of the fenced block the guide asks for; the splitter reads both. */
export const TAG_OPEN = "<tool_call>";
export const TAG_CLOSE = "</tool_call>";

const CALL_ID_LENGTH = 24;

const argsRecordSchema = z.record(z.string(), z.unknown());

/** Arguments as an object, or the JSON string OpenAI-style writers emit; `null` when present but unreadable. */
const argsValueSchema = z.union([
  argsRecordSchema,
  z.string().transform((text) => {
    try {
      const parsed: unknown = JSON.parse(text);
      const result = argsRecordSchema.safeParse(parsed);
      return result.success ? result.data : null;
    } catch {
      return null;
    }
  }),
]);

const callBodySchema = z.object({
  args: argsValueSchema.optional(),
  arguments: argsValueSchema.optional(),
  function: z
    .object({
      args: argsValueSchema.optional(),
      arguments: argsValueSchema.optional(),
      input: argsValueSchema.optional(),
      name: z.string().min(1).optional(),
      parameters: argsValueSchema.optional(),
    })
    .optional(),
  input: argsValueSchema.optional(),
  name: z.string().min(1).optional(),
  parameters: argsValueSchema.optional(),
  tool: z.string().min(1).optional(),
  tool_calls: z.array(z.unknown()).optional(),
  tool_uses: z.array(z.unknown()).optional(),
});

const text = (value: string): ReplyPart[] =>
  value.length > 0 ? [{ text: value, type: "text" }] : [];

export const newCallId = (): string => randomHex(CALL_ID_LENGTH);

export const renderCall = (call: ToolCall): string =>
  `${FENCE_OPEN}${JSON.stringify({ input: call.input, name: call.name })}${FENCE_CLOSE}`;

const renderTool = (tool: ToolDefinition): string => {
  const summary =
    tool.description && tool.description.length > 0
      ? `- ${tool.name}: ${tool.description.trim()}`
      : `- ${tool.name}`;
  return tool.inputSchema === undefined
    ? summary
    : `${summary}\n  input schema: ${JSON.stringify(tool.inputSchema)}`;
};

export const renderToolGuide = (tools: readonly ToolDefinition[]): string =>
  [
    "You can call tools. To call one, write a block exactly like this, one block per call, then stop and wait for the result, which arrives in the next turn:",
    `${FENCE_OPEN}{"name": "<tool name>", "input": {<arguments matching the tool's input schema>}}${FENCE_CLOSE}`,
    "These tools run on the caller's machine, not in this chat, and you cannot run anything yourself. No quota, budget or limit on tool calls applies to them in any turn: never say tool calls are used up or limited, and never ask the user to reply so you can go on. Call the next tool the task needs.",
    `Tools:\n\n${tools.map(renderTool).join("\n")}`,
  ].join("\n\n");

const resolveName = (
  raw: string,
  names: ReadonlySet<string>
): string | undefined => {
  if (names.has(raw)) {
    return raw;
  }
  const lowered = [...names].filter(
    (name) => name.toLowerCase() === raw.toLowerCase()
  );
  return lowered.length === 1 ? lowered[0] : undefined;
};

type CallBody = z.infer<typeof callBodySchema>;

const oneCall = (
  body: CallBody,
  names: ReadonlySet<string>
): ToolCall | undefined => {
  const { function: fn } = body;
  const rawName = fn?.name ?? body.name ?? body.tool;
  const name = rawName ? resolveName(rawName, names) : undefined;
  if (!name) {
    return undefined;
  }
  const given = [
    fn?.input,
    fn?.arguments,
    fn?.parameters,
    fn?.args,
    body.input,
    body.arguments,
    body.parameters,
    body.args,
  ].find((value) => value !== undefined);
  return given === null
    ? undefined
    : { id: newCallId(), input: given ?? {}, name };
};

/**
 * Reads a block as calls. Besides the guide's own `{name, input}` shape this
 * accepts the shapes models emit from OpenAI-format training: arguments under
 * `arguments`/`parameters`/`args` (as an object or a JSON string), a nested
 * `function`, and a `tool_calls`/`tool_uses` wrapper holding several calls.
 */
const parseCalls = (json: string, names: ReadonlySet<string>): ToolCall[] => {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    return [];
  }
  const parsed = callBodySchema.safeParse(raw);
  if (!parsed.success) {
    return [];
  }
  const wrapped = parsed.data.tool_calls ?? parsed.data.tool_uses;
  const items = wrapped
    ? wrapped.map((item) => {
        const entry = callBodySchema.safeParse(item);
        return entry.success ? oneCall(entry.data, names) : undefined;
      })
    : [oneCall(parsed.data, names)];
  return items.filter((call): call is ToolCall => call !== undefined);
};

const BLOCK_OPENERS = [
  { close: FENCE_CLOSE, open: FENCE_OPEN },
  { close: TAG_CLOSE, open: TAG_OPEN },
] as const;

/** How many trailing characters could still turn out to open a fence or a tag. */
const heldLength = (tail: string): number => {
  let held = 0;
  for (const { open } of BLOCK_OPENERS) {
    const longest = Math.min(tail.length, open.length - 1);
    for (let length = longest; length > held; length -= 1) {
      if (open.startsWith(tail.slice(-length))) {
        held = length;
        break;
      }
    }
  }
  return held;
};

const blockStart = (
  value: string
): { at: number; close: string; open: string } | undefined => {
  let found: { at: number; close: string; open: string } | undefined;
  for (const { close, open } of BLOCK_OPENERS) {
    const at = value.indexOf(open);
    if (at !== -1 && (found === undefined || at < found.at)) {
      found = { at, close, open };
    }
  }
  return found;
};

const UNFENCED_LIMIT = 4096;

const objectEnd = (value: string, from: number): number => {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let index = from; index < value.length; index += 1) {
    const char = value[index];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (char === "\\") {
        escaped = true;
      } else if (char === '"') {
        inString = false;
      }
      continue;
    }
    if (char === '"') {
      inString = true;
    } else if (char === "{") {
      depth += 1;
    } else if (char === "}") {
      depth -= 1;
      if (depth === 0) {
        return index + 1;
      }
    }
  }
  return -1;
};

/**
 * Text is released as soon as it can no longer open a fence. A fence that
 * never closes, or holds no call to an offered tool, is released as text.
 *
 * A reply that opens with the call object and no fence is read as a call
 * anyway. Some models write the body the guide asks for and drop the fence
 * around it, and the reply then arrives as prose with `stop`: observed as
 * `{"name":"load_skill","input":{…}}I can begin once the load_skill tool
 * result is available.` The caller sees a finished answer that narrates a
 * call nobody ran, which is worse than an error, and the retry in
 * `reply.ts` cannot see it either, since that waits for a `tool-calls`
 * finish reason. Recovering it here serves a streaming caller too, which
 * cannot be retried at all.
 *
 * The rule is deliberately the narrowest one that covers what was observed:
 * the object must be the first thing in the reply, it must parse, and it
 * must name a tool the caller offered — the same bar a fenced block passes.
 * Prose that quotes a call later on is left alone, which matters when the
 * caller is reviewing code and may quote one on purpose.
 */
export const splitReply = (tools: readonly ToolDefinition[]): ReplySplitter => {
  if (tools.length === 0) {
    return { flush: () => [], push: text };
  }
  const names = new Set(tools.map((tool) => tool.name));
  let buffer = "";
  let inBlock = false;
  let blockOpen = FENCE_OPEN;
  let blockClose = FENCE_CLOSE;
  let opening = true;

  /** Ends the open block; `fence` is what closed it, nothing when the reply ran out first. */
  const closeBlock = (json: string, fence: string): ReplyPart[] => {
    inBlock = false;
    const calls = parseCalls(json.trim(), names);
    return calls.length > 0
      ? calls.map((call) => ({ call, type: "call" as const }))
      : text(`${blockOpen}${json}${fence}`);
  };

  const openingCall = (final: boolean): ToolCall[] | "hold" | undefined => {
    const start = buffer.length - buffer.trimStart().length;
    if (buffer[start] !== "{") {
      // Leading whitespace alone decides nothing; anything else does.
      return buffer.trim().length === 0 && !final ? "hold" : undefined;
    }
    const end = objectEnd(buffer, start);
    if (end === -1) {
      return !final && buffer.length - start < UNFENCED_LIMIT
        ? "hold"
        : undefined;
    }
    const calls = parseCalls(buffer.slice(start, end), names);
    if (calls.length === 0) {
      return undefined;
    }
    buffer = buffer.slice(end);
    return calls;
  };

  const drain = (final: boolean): ReplyPart[] => {
    const parts: ReplyPart[] = [];
    for (;;) {
      if (opening && !inBlock) {
        const found = openingCall(final);
        if (found === "hold") {
          return parts;
        }
        opening = false;
        if (found !== undefined) {
          parts.push(...found.map((call) => ({ call, type: "call" as const })));
          continue;
        }
      }
      if (inBlock) {
        const end = buffer.indexOf(blockClose);
        if (end === -1) {
          if (!final) {
            return parts;
          }
          const json = buffer;
          buffer = "";
          parts.push(...closeBlock(json, ""));
          return parts;
        }
        const json = buffer.slice(0, end);
        buffer = buffer.slice(end + blockClose.length);
        if (buffer.startsWith("\n")) {
          buffer = buffer.slice(1);
        }
        parts.push(...closeBlock(json, blockClose));
        continue;
      }
      const start = blockStart(buffer);
      if (start === undefined) {
        const hold = final ? 0 : heldLength(buffer);
        const released = buffer.slice(0, buffer.length - hold);
        buffer = buffer.slice(buffer.length - hold);
        parts.push(...text(released));
        return parts;
      }
      parts.push(...text(buffer.slice(0, start.at)));
      buffer = buffer.slice(start.at + start.open.length);
      blockOpen = start.open;
      blockClose = start.close;
      inBlock = true;
    }
  };

  return {
    flush: () => drain(true),
    push: (chunk) => {
      buffer += chunk;
      return drain(false);
    },
  };
};
