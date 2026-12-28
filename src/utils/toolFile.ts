import { isProxy } from 'node:util/types';

/** Base64 characters of all files in one tool result: 3.75 MB of real file. */
export const MAX_TOOL_RESULT_FILE_CHARS = 5_000_000;
/** Base64 characters of all tool-result files in one request: 15 MB of real file. */
export const MAX_REQUEST_FILE_CHARS = 20_000_000;

const MAX_NAME_SOURCE_CHARS = 1_000;
const MAX_NAME_CHARS = 80;
const UNNAMED_PDF = 'document.pdf';
const PDF_MIME_TYPE = 'application/pdf';
const DATA_URL_HEADER = /^data:[\w.+-]+\/[\w.+-]+;base64,/i;
const MAX_DATA_URL_HEADER_CHARS = 256;
const BASE64_BODY = /^[A-Za-z0-9+/]+={0,2}$/;
const UNSAFE_NAME_CHARS = /[\p{C}\p{Z}]+/gu;

/** A file inside a tool result, in one of the two forms that can carry its bytes. */
export interface ToolFile {
  /** `input_file` is the OpenAI Responses part, `file` the shared PDF block. */
  kind: 'input_file' | 'file';
  name: string;
  /** Base64 characters, which is what every limit counts. */
  chars: number;
  /** The file as a base64 data URL; built on demand for the shared block. */
  dataUrl: () => string;
}

/** Blocks travel through several stages per request; their bytes are checked once. */
const validBodies = new WeakMap<object, { body: string; valid: boolean }>();

function readString(block: object, key: string): string | undefined {
  const property = Object.getOwnPropertyDescriptor(block, key);
  return property?.enumerable === true && typeof property.value === 'string'
    ? property.value
    : undefined;
}

function isPlainObject(value: unknown): value is object {
  if (typeof value !== 'object' || value == null || isProxy(value)) {
    return false;
  }
  const prototype: unknown = Object.getPrototypeOf(value);
  return (
    (prototype === Object.prototype || prototype === null) &&
    !Object.hasOwn(value, 'toJSON')
  );
}

function isBase64(block: object, source: string, start: number): boolean {
  const known = validBodies.get(block);
  if (known?.body === source) {
    return known.valid;
  }
  const body = source.slice(start);
  const valid =
    BASE64_BODY.test(body) &&
    (body.endsWith('=') ? body.length % 4 === 0 : body.length % 4 !== 1);
  validBodies.set(block, { body: source, valid });
  return valid;
}

function readInputFile(block: object): ToolFile | undefined {
  const name = readString(block, 'filename');
  const url = readString(block, 'file_data');
  if (name == null || name.trim() === '' || url == null) {
    return undefined;
  }
  const header = DATA_URL_HEADER.exec(url.slice(0, MAX_DATA_URL_HEADER_CHARS));
  if (header == null || !isBase64(block, url, header[0].length)) {
    return undefined;
  }
  return {
    kind: 'input_file',
    name,
    chars: url.length - header[0].length,
    dataUrl: () => url,
  };
}

function readSharedName(block: object): string {
  const metadata: unknown = Object.getOwnPropertyDescriptor(
    block,
    'metadata'
  )?.value;
  if (!isPlainObject(metadata)) {
    return UNNAMED_PDF;
  }
  const name = ['filename', 'name', 'title']
    .map((key) => readString(metadata, key))
    .find((value) => value != null && value.trim() !== '');
  return name ?? UNNAMED_PDF;
}

function readSharedFile(block: object): ToolFile | undefined {
  const mimeType = readString(block, 'mime_type')?.split(';', 1)[0];
  const data = readString(block, 'data');
  if (
    readString(block, 'source_type') !== 'base64' ||
    mimeType?.trim().toLowerCase() !== PDF_MIME_TYPE ||
    data == null ||
    !isBase64(block, data, 0)
  ) {
    return undefined;
  }
  return {
    kind: 'file',
    name: readSharedName(block),
    chars: data.length,
    dataUrl: () => `data:${PDF_MIME_TYPE};base64,${data}`,
  };
}

/**
 * Reads a tool-result block that really is a file. Data that only looks like
 * one, such as a directory entry `{ type: 'file', path }`, is not a file and
 * stays ordinary tool data.
 */
export function readToolFile(block: unknown): ToolFile | undefined {
  try {
    if (!isPlainObject(block)) {
      return undefined;
    }
    const type = readString(block, 'type');
    if (type === 'input_file') {
      return readInputFile(block);
    }
    return type === 'file' ? readSharedFile(block) : undefined;
  } catch {
    return undefined;
  }
}

/** The files of a tool result by block position, or `undefined` without any. */
export function readToolFiles(
  content: unknown
): ReadonlyMap<number, ToolFile> | undefined {
  if (!Array.isArray(content) || isProxy(content)) {
    return undefined;
  }
  let files: Map<number, ToolFile> | undefined;
  for (let i = 0; i < content.length; i++) {
    const block: unknown = Object.getOwnPropertyDescriptor(content, i)?.value;
    const file = readToolFile(block);
    if (file != null) {
      (files ??= new Map()).set(i, file);
    }
  }
  return files;
}

/** Whether a tool result carries a file only OpenAI Responses reads as one. */
export function hasInputFile(content: unknown): boolean {
  for (const file of readToolFiles(content)?.values() ?? []) {
    if (file.kind === 'input_file') {
      return true;
    }
  }
  return false;
}

function formatMegabytes(chars: number): string {
  const hundredths = Math.ceil((chars * 0.75) / 10_000);
  return `${Math.max(1, hundredths) / 100} MB`;
}

/** A tool chose this name: one line, no control characters, bounded. */
function toDisplayName(name: string): string {
  const characters = [
    ...name
      .slice(0, MAX_NAME_SOURCE_CHARS)
      .replace(UNSAFE_NAME_CHARS, ' ')
      .replaceAll('"', '\'')
      .trim(),
  ];
  return characters.length > MAX_NAME_CHARS
    ? `${characters.slice(0, MAX_NAME_CHARS).join('')}…`
    : characters.join('');
}

export type FileLimit =
  | 'result'
  | 'request'
  | 'context'
  | { readonly chars: number };

function describeLimit(limit: FileLimit): string {
  if (limit === 'result') {
    return `the limit is ${formatMegabytes(MAX_TOOL_RESULT_FILE_CHARS)} for the files in one tool result`;
  }
  if (limit === 'request') {
    return `the limit is ${formatMegabytes(MAX_REQUEST_FILE_CHARS)} for all tool files in one request`;
  }
  if (limit === 'context') {
    return 'no room left in the context';
  }
  return `the limit here is ${formatMegabytes(limit.chars)}`;
}

/** The text left in place of a file, so that the model can say what is missing. */
export function describeOmittedFile(file: ToolFile, limit: FileLimit): string {
  return `[File "${toDisplayName(file.name)}" left out: ${formatMegabytes(file.chars)}, ${describeLimit(limit)}]`;
}
