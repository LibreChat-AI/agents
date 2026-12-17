import { ToolMessage, type BaseMessage } from '@langchain/core/messages';
import type { CompactToolContentResult } from '@/utils/toolContent';
import type { ProviderName } from '@/types';
import {
  compactToolContent,
  getToolContentImageUrl,
  compactToolResultContent,
  getToolResultCharLength,
  shrinkToolResultContent,
  toSharedBlocks,
  cloneToolMessageWithContent,
  serializeStructuredValueBounded,
} from '@/utils/toolContent';
import {
  readToolFile,
  hasInputFile,
  readToolFiles,
  describeOmittedFile,
  MAX_REQUEST_FILE_CHARS,
} from '@/utils/toolFile';
import { HARD_MAX_TOOL_RESULT_CHARS } from '@/utils/truncation';
import { getProviderFamily } from '@/llm/providerRegistry';
import { Providers } from '@/common';

type ToolContent = ToolMessage['content'];
type ToolBlock = Exclude<ToolContent, string>[number];

/**
 * What a provider does with a file in a tool result: OpenAI Responses reads
 * every file, Anthropic reads the shared PDF block, and everyone else gets the
 * result under the ordinary text limit.
 */
export type ToolFileDestination = 'responses' | 'documents' | 'text';

export function resolveToolFileDestination(
  provider: ProviderName,
  nativeResponses: boolean
): ToolFileDestination {
  if (nativeResponses) {
    return 'responses';
  }
  return provider === Providers.ANTHROPIC ||
    getProviderFamily(provider) === 'anthropic'
    ? 'documents'
    : 'text';
}

export function carriesToolFiles(message: BaseMessage): boolean {
  return (
    message instanceof ToolMessage && readToolFiles(message.content) != null
  );
}

/** Whether this destination reads every file the content carries. */
export function readsToolFiles(
  content: unknown,
  destination: ToolFileDestination
): boolean {
  const files = destination === 'text' ? undefined : readToolFiles(content);
  return (
    files != null &&
    (destination === 'responses' ||
      [...files.values()].every((file) => file.kind === 'file'))
  );
}

/** Bounds one tool result the way its destination reads it. */
export function boundToolResultContent(
  content: unknown,
  maxChars: number,
  destination: ToolFileDestination
): CompactToolContentResult {
  if (readsToolFiles(content, destination)) {
    /** Only Responses knows `input_text` and `input_image`; Anthropic refuses them. */
    const readable =
      destination === 'documents' ? toSharedBlocks(content) : content;
    const bounded = compactToolResultContent(readable, maxChars);
    return readable === content ? bounded : { ...bounded, changed: true };
  }
  if (
    !hasInputFile(content) ||
    getToolResultCharLength(content) <= maxChars
  ) {
    return compactToolContent(content, maxChars);
  }
  /** Here an `input_file` becomes text, which must never hold half a file. */
  const shrunk = shrinkToolResultContent(content, maxChars, {
    chars: maxChars,
  });
  return { ...compactToolContent(shrunk.content, maxChars), changed: true };
}

/**
 * Keeps the newest tool-result files of a request up to the request limit and
 * leaves a note for every older one.
 */
function limitRequestFiles(messages: BaseMessage[]): BaseMessage[] {
  let room = MAX_REQUEST_FILE_CHARS;
  let limited: BaseMessage[] | undefined;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (!(message instanceof ToolMessage) || !Array.isArray(message.content)) {
      continue;
    }
    const files = readToolFiles(message.content);
    if (files == null) {
      continue;
    }
    let content: typeof message.content | undefined;
    for (const [index, file] of [...files].reverse()) {
      if (file.chars <= room) {
        room -= file.chars;
        continue;
      }
      room = 0;
      content ??= [...message.content];
      content[index] = {
        type: 'text',
        text: describeOmittedFile(file, 'request'),
      };
    }
    if (content != null) {
      limited ??= [...messages];
      limited[i] = cloneToolMessageWithContent(message, content);
    }
  }
  return limited ?? messages;
}

/**
 * Settles the files of every tool result for the provider that is about to
 * read them. Results without a file keep their identity.
 */
export function projectToolFiles(
  messages: BaseMessage[],
  destination: ToolFileDestination,
  maxChars = HARD_MAX_TOOL_RESULT_CHARS
): BaseMessage[] {
  let projected: BaseMessage[] | undefined;
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    if (
      !(message instanceof ToolMessage) ||
      readToolFiles(message.content) == null
    ) {
      continue;
    }
    const bounded = boundToolResultContent(
      message.content,
      maxChars,
      destination
    );
    if (bounded.changed) {
      projected ??= [...messages];
      projected[i] = cloneToolMessageWithContent(message, bounded.content);
    }
  }
  const settled = projected ?? messages;
  return destination === 'text' ? settled : limitRequestFiles(settled);
}

/** A tool-result file as the OpenAI Responses part, or `undefined` for any other block. */
export function toResponsesFile(block: unknown): ToolBlock | undefined {
  const file = readToolFile(block);
  return file == null
    ? undefined
    : {
      type: 'input_file',
      filename: file.name,
      file_data: file.dataUrl(),
    };
}

function toResponsesPart(block: ToolBlock, maxChars: number): ToolBlock {
  const file = toResponsesFile(block);
  if (file != null) {
    return file;
  }
  if (
    (block.type === 'text' || block.type === 'input_text') &&
    typeof block.text === 'string'
  ) {
    return { type: 'input_text', text: block.text };
  }
  /** A request is projected again by its client. */
  if (block.type === 'input_image' && typeof block.image_url === 'string') {
    return block;
  }
  const image = getToolContentImageUrl(block);
  if (image != null) {
    return { type: 'input_image', image_url: image, detail: 'auto' };
  }
  return {
    type: 'input_text',
    text: serializeStructuredValueBounded(block, maxChars).content,
  };
}

/** The OpenAI Responses output parts of a tool result that carries a file. */
export function toResponsesToolOutput(
  content: ToolContent,
  maxChars: number
): ToolContent | undefined {
  if (!Array.isArray(content) || readToolFiles(content) == null) {
    return undefined;
  }
  return content.map((block) => toResponsesPart(block, maxChars));
}
