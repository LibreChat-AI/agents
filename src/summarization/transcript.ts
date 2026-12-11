import { HumanMessage } from '@langchain/core/messages';
import type { BaseMessage, MessageContent } from '@langchain/core/messages';
import { isReasoningContentBlock } from '@/messages/reasoningTypes';
import { serializeStructuredValue } from '@/utils/toolContent';
import { extractErrorMessage } from '@/utils/errors';
import { TRANSCRIPT_PREFIX } from './traceMarker';

const MAX_ERROR_DEPTH = 4;
const TRANSCRIPT_SUFFIX = TRANSCRIPT_PREFIX.replace('<', '</');

/**
 * Provider texts for a request whose messages carry tool calls or results but
 * no tool definitions: Bedrock Converse (also reached through OpenAI-compatible
 * gateways, which drop `tools` because Converse cannot express
 * `tool_choice: none`) and Anthropic.
 */
const TOOL_DEFINITIONS_REQUIRED =
  /toolConfig field must be defined|blocks must define tools/i;

const ROLE_LABELS: Readonly<Record<string, string>> = {
  ai: 'Assistant',
  system: 'System',
};

type Part = Record<string, unknown>;
type ToolCall = { name?: string; id?: string; args?: unknown };

function isPart(value: unknown): value is Part {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function readString(part: Part, ...keys: string[]): string | undefined {
  for (const key of keys) {
    const value = part[key];
    if (typeof value === 'string' && value !== '') return value;
  }
  return undefined;
}

/** Tool content blocks across providers: `tool_use`, `tool_result`,
 *  `server_tool_use`, `web_search_tool_result`, `function_call`,
 *  `function_call_output`, `toolUse`, `toolResult`, `tool_call`, … */
function isToolPart(part: Part): boolean {
  const type = part.type;
  return (
    typeof type === 'string' &&
    (/tool/i.test(type) || type.startsWith('function_call'))
  );
}

function isToolResultPart(part: Part): boolean {
  return /(?:result|output)$/i.test(String(part.type));
}

/** Whether a provider rejected tool blocks because the request defined no tools. */
export function isToolDefinitionsRequiredError(
  error: unknown,
  depth = 0
): boolean {
  if (error == null || depth > MAX_ERROR_DEPTH) return false;
  if (TOOL_DEFINITIONS_REQUIRED.test(extractErrorMessage(error))) return true;
  if (typeof error !== 'object') return false;
  const record = error as Record<string, unknown>;
  return [
    record.cause,
    record.error,
    record.body,
    record.data,
    record.response,
  ].some((nested) => isToolDefinitionsRequiredError(nested, depth + 1));
}

function label(name: string | undefined, id: string | undefined): string {
  return `${name ?? 'unknown'}${id != null && id !== '' ? ` (id: ${id})` : ''}`;
}

function stringify(value: unknown): string {
  return typeof value === 'string' ? value : serializeStructuredValue(value);
}

/** Readable text of one content part; reasoning is left out, images become markers. */
function renderPart(part: unknown): string {
  if (typeof part === 'string') return part;
  if (!isPart(part) || isReasoningContentBlock(part)) return '';
  if (typeof part.text === 'string') return part.text;
  if (part.type === 'image_url' || part.type === 'image') return '[image]';
  return typeof part.type === 'string' && part.type !== ''
    ? `[${part.type}]`
    : '';
}

function renderOutput(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return stringify(content);
  /** Structured result blocks (search hits, tool parts) keep their fields. */
  return content
    .map((part) =>
      isPart(part) &&
      typeof part.text !== 'string' &&
      part.type !== 'image_url' &&
      part.type !== 'image' &&
      !isReasoningContentBlock(part)
        ? stringify(part)
        : renderPart(part)
    )
    .filter((text) => text !== '')
    .join('\n');
}

function readToolCalls(message: BaseMessage): ToolCall[] {
  if (message.getType() !== 'ai') return [];
  const {
    tool_calls: parsed = [],
    invalid_tool_calls: invalid = [],
    additional_kwargs: kwargs,
  } = message as {
    tool_calls?: ToolCall[];
    invalid_tool_calls?: ToolCall[];
    additional_kwargs?: { tool_calls?: unknown };
  };
  const calls = [...parsed, ...invalid];
  if (calls.length > 0 || !Array.isArray(kwargs?.tool_calls)) return calls;
  /** OpenAI keeps raw calls here when the parsed list is empty. */
  return kwargs.tool_calls.filter(isPart).map((raw) => {
    const fn = isPart(raw.function) ? raw.function : {};
    return {
      id: readString(raw, 'id'),
      name: readString(fn, 'name'),
      args: fn.arguments,
    };
  });
}

class TranscriptWriter {
  private readonly lines: string[] = [];
  private readonly names = new Map<string, string>();

  line(text: string): void {
    if (text.trim() !== '') this.lines.push(text);
  }

  gap(): void {
    this.lines.push('');
  }

  call({ name, id, args }: ToolCall): void {
    if (id != null && name != null) this.names.set(id, name);
    this.line(`[Tool call] ${label(name, id)}\n${stringify(args ?? {})}`);
  }

  output(name: string | undefined, id: string | undefined, text: string): void {
    const tool = name ?? (id != null ? this.names.get(id) : undefined);
    this.line(`[Tool result] ${label(tool, id)}\n${text}`);
  }

  toString(): string {
    return this.lines.join('\n');
  }
}

function writeToolPart(
  writer: TranscriptWriter,
  part: Part,
  rendered: ReadonlySet<string>
): void {
  const id = readString(part, 'id', 'tool_use_id', 'toolUseId', 'call_id');
  const name = readString(part, 'name', 'tool_name', 'toolName');
  if (isToolResultPart(part)) {
    const body = part.content ?? part.output ?? part.result;
    writer.output(
      name,
      id,
      body == null ? stringify(part) : renderOutput(body)
    );
    return;
  }
  if (id != null && rendered.has(id)) return;
  writer.call({
    id,
    name: name ?? String(part.type),
    args: part.input ?? part.arguments ?? part.args,
  });
}

function writeMessage(writer: TranscriptWriter, message: BaseMessage): void {
  const type = message.getType();
  if (type === 'tool') {
    const { name, tool_call_id: id } = message as {
      name?: string;
      tool_call_id?: string;
    };
    writer.output(name, id, renderOutput(message.content));
    return;
  }
  writer.line(`[${ROLE_LABELS[type] ?? 'User'}]`);
  const calls = readToolCalls(message);
  const rendered = new Set(
    calls.map((call) => call.id).filter((id): id is string => id != null)
  );
  const content: MessageContent = message.content;
  for (const part of typeof content === 'string' ? [content] : content) {
    if (isPart(part) && isToolPart(part)) writeToolPart(writer, part, rendered);
    else writer.line(renderPart(part));
  }
  for (const call of calls) writer.call(call);
}

/**
 * Renders a summarization window as one plain-text user message that ends
 * with the instruction. Tool calls keep their name, id and arguments, and tool
 * results (from tool messages or tool content blocks) keep their already
 * bounded output, so the summary still records what the tools did while the
 * request carries no tool blocks. The text opens with `TRANSCRIPT_PREFIX`,
 * which trace export withholds whenever tool output redaction applies.
 */
export function buildTranscriptMessage(
  messages: readonly BaseMessage[],
  instruction: string
): HumanMessage {
  const writer = new TranscriptWriter();
  writer.line(TRANSCRIPT_PREFIX);
  for (const message of messages) {
    writeMessage(writer, message);
    writer.gap();
  }
  writer.line(TRANSCRIPT_SUFFIX);
  writer.gap();
  writer.line(instruction);
  return new HumanMessage(writer.toString());
}
