import { HumanMessage } from '@langchain/core/messages';
import type { BaseMessage, MessageContent } from '@langchain/core/messages';
import { isReasoningContentBlock } from '@/messages/reasoningTypes';
import { serializeStructuredValue } from '@/utils/toolContent';
import { extractErrorMessage } from '@/utils/errors';

const MAX_ERROR_DEPTH = 4;

/** Content parts that only make sense next to the provider's tool definitions. */
const TOOL_BLOCK_TYPES: ReadonlySet<string> = new Set([
  'tool_use',
  'tool_result',
  'server_tool_use',
  'function_call',
  'function_call_output',
  'toolUse',
  'toolResult',
]);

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

type ToolCallLike = { name?: string; id?: string; args?: unknown };
type ContentPart = { type?: unknown; text?: unknown };

function isContentPart(value: unknown): value is ContentPart {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function readToolCalls(message: BaseMessage): ToolCallLike[] {
  if (message.getType() !== 'ai') return [];
  const { tool_calls: calls, invalid_tool_calls: invalid } = message as {
    tool_calls?: ToolCallLike[];
    invalid_tool_calls?: ToolCallLike[];
  };
  return [
    ...(Array.isArray(calls) ? calls : []),
    ...(Array.isArray(invalid) ? invalid : []),
  ];
}

function isToolBlock(part: unknown): boolean {
  return (
    isContentPart(part) &&
    typeof part.type === 'string' &&
    TOOL_BLOCK_TYPES.has(part.type)
  );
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

/** Readable text of a message's content, without reasoning or tool blocks. */
function renderContent(content: MessageContent): string {
  if (typeof content === 'string') return content;
  const parts: string[] = [];
  for (const part of content as unknown[]) {
    if (typeof part === 'string') {
      parts.push(part);
      continue;
    }
    if (
      !isContentPart(part) ||
      isReasoningContentBlock(part) ||
      isToolBlock(part)
    )
      continue;
    if (typeof part.text === 'string') {
      parts.push(part.text);
    } else if (part.type === 'image_url' || part.type === 'image') {
      parts.push('[image]');
    } else if (typeof part.type === 'string' && part.type !== '') {
      parts.push(`[${part.type}]`);
    }
  }
  return parts.join('\n');
}

function label(name: string | undefined, id: string | undefined): string {
  return `${name ?? 'unknown'}${id != null && id !== '' ? ` (id: ${id})` : ''}`;
}

function renderMessage(message: BaseMessage): string {
  const type = message.getType();
  const text = renderContent(message.content);
  if (type === 'tool') {
    const { name, tool_call_id: id } = message as {
      name?: string;
      tool_call_id?: string;
    };
    return `[Tool result] ${label(name, id)}\n${text}`;
  }
  const calls = readToolCalls(message).map(
    (call) =>
      `[Tool call] ${label(call.name, call.id)}\n${
        typeof call.args === 'string'
          ? call.args
          : serializeStructuredValue(call.args ?? {})
      }`
  );
  const role = ROLE_LABELS[type] ?? 'User';
  const body = [text, ...calls].filter((part) => part.trim() !== '');
  return `[${role}]\n${body.join('\n')}`;
}

/**
 * Renders a summarization window as one plain-text user message that ends
 * with the instruction. Tool calls keep their name, id and arguments, and tool
 * results keep their (already bounded) output, so the summary still records
 * what the tools did while the request needs no tool definitions.
 */
export function buildTranscriptMessage(
  messages: readonly BaseMessage[],
  instruction: string
): HumanMessage {
  const transcript = messages.map(renderMessage).join('\n\n');
  return new HumanMessage(
    `<conversation>\n${transcript}\n</conversation>\n\n${instruction}`
  );
}
