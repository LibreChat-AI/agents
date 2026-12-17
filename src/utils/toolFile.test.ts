import {
  readToolFile,
  describeOmittedFile,
  MAX_REQUEST_FILE_CHARS,
  MAX_TOOL_RESULT_FILE_CHARS,
} from './toolFile';
import {
  compactToolContent,
  shrinkToolResultContent,
  serializeToolResultBlocks,
  compactToolResultContent,
} from './toolContent';

const text = (value: string): { type: 'text'; text: string } => ({
  type: 'text',
  text: value,
});
const inputFile = (
  filename: string,
  chars = 24
): { type: 'input_file'; filename: string; file_data: string } => ({
  type: 'input_file',
  filename,
  file_data: `data:application/pdf;base64,${'A'.repeat(chars)}`,
});
const pdf = (
  chars = 24,
  metadata?: Record<string, string>
): Record<string, unknown> & { type: 'file' } => ({
  type: 'file',
  source_type: 'base64',
  mime_type: 'application/pdf',
  data: 'A'.repeat(chars),
  ...(metadata != null && { metadata }),
});

describe('readToolFile', () => {
  it('reads a Responses file and a shared PDF', () => {
    expect(readToolFile(inputFile('a.pdf'))).toMatchObject({
      kind: 'input_file',
      name: 'a.pdf',
      chars: 24,
    });
    const shared = readToolFile(pdf(24, { title: 'Report' }));
    expect(shared).toMatchObject({ kind: 'file', name: 'Report', chars: 24 });
    expect(shared?.dataUrl()).toBe(
      `data:application/pdf;base64,${'A'.repeat(24)}`
    );
    expect(readToolFile(pdf())?.name).toBe('document.pdf');
  });

  it.each([
    ['a directory entry', { type: 'file', path: 'src/a.ts', size: 12 }],
    ['a file id', { type: 'input_file', file_id: 'file_1' }],
    ['a file URL', { type: 'input_file', file_url: 'https://example.com/a' }],
    ['no filename', { ...inputFile(' ') }],
    ['plain base64', { ...inputFile('a.pdf'), file_data: 'AAAA' }],
    ['broken base64', { ...inputFile('a.pdf'), file_data: 'data:a/b;base64,A*' }],
    ['a shared file that is no PDF', { ...pdf(), mime_type: 'text/plain' }],
    ['a toJSON hook', { ...inputFile('a.pdf'), toJSON: (): string => 'x' }],
    ['a proxy', new Proxy(inputFile('a.pdf'), {})],
    ['text', text('a')],
    ['nothing', null],
  ])('treats %s as ordinary data', (_, block) => {
    expect(readToolFile(block)).toBeUndefined();
  });

  it('never runs a getter', () => {
    const getter = jest.fn(() => 'data:application/pdf;base64,AAAA');
    const block = Object.defineProperty(
      { type: 'input_file', filename: 'a.pdf' },
      'file_data',
      { enumerable: true, get: getter }
    );
    expect(readToolFile(block)).toBeUndefined();
    expect(getter).not.toHaveBeenCalled();
  });
});

describe('describeOmittedFile', () => {
  const note = (name: string): string => {
    const file = readToolFile(inputFile(name, 8_266_668));
    return file == null ? '' : describeOmittedFile(file, 'result');
  };

  it('names the file, its size and the limit in MB of real file', () => {
    expect(note('report.pdf')).toBe(
      '[File "report.pdf" left out: 6.21 MB, the limit is 3.75 MB for the files in one tool result]'
    );
  });

  it('shortens a name and takes control characters out of it', () => {
    expect(note('a\u0000b\n\u202e"c".pdf')).toContain('[File "a b \'c\'.pdf"');
    const long = note(`${'😀'.repeat(400)}.pdf`);
    expect(long).toContain(`"${'😀'.repeat(80)}…"`);
  });
});

describe('compactToolResultContent', () => {
  it('counts files apart from text and leaves a fitting result untouched', () => {
    const content = [
      text('before'),
      inputFile('a.pdf', MAX_TOOL_RESULT_FILE_CHARS),
      text('after'),
    ];
    const result = compactToolResultContent(content, 100);
    expect(result.changed).toBe(false);
    expect(result.content).toBe(content);
  });

  it('leaves a note exactly where a file over the limit was', () => {
    const small = pdf(400, { filename: 'small.pdf' });
    const result = compactToolResultContent(
      [
        text('before'),
        pdf(MAX_TOOL_RESULT_FILE_CHARS + 4, { filename: 'big.pdf' }),
        text('between'),
        small,
      ],
      100
    );
    expect(result.content).toEqual([
      text('before'),
      text(
        '[File "big.pdf" left out: 3.76 MB, the limit is 3.75 MB for the files in one tool result]'
      ),
      text('between'),
      small,
    ]);
  });

  it('still bounds the text around a file', () => {
    const file = inputFile('a.pdf', 4_000);
    const { content } = compactToolResultContent(
      [text('x'.repeat(5_000)), file, text('y'.repeat(5_000))],
      1_000
    );
    expect(content).toContain(file);
    const rest = (Array.isArray(content) ? content : []).filter(
      (block) => block !== file
    );
    expect(JSON.stringify(rest).length).toBeLessThan(1_200);
  });

  it('is compactToolContent for a result without a file', () => {
    const listing = [
      { type: 'file', path: 'src/a.ts', size: 12 },
      { type: 'file', path: 'src/b.ts', size: 3 },
    ];
    for (const limit of [20, 10_000]) {
      expect(compactToolResultContent(listing, limit)).toEqual(
        compactToolContent(listing, limit)
      );
      expect(shrinkToolResultContent(listing, limit)).toEqual(
        compactToolContent(listing, limit)
      );
    }
  });
});

describe('serializeToolResultBlocks', () => {
  it('stores a result that fits, and a note instead of half a file', () => {
    const content = [text('before'), inputFile('a.pdf', 900)];
    expect(JSON.parse(serializeToolResultBlocks(content, 2_000))).toEqual(
      content
    );
    expect(JSON.parse(serializeToolResultBlocks(content, 950))).toEqual([
      text('before'),
      text('[File "a.pdf" left out: 0.01 MB, the limit here is 0.01 MB]'),
    ]);
  });
});

describe('shrinkToolResultContent', () => {
  it('drops a file that takes too much room by name, never as base64', () => {
    const { content } = shrinkToolResultContent(
      [text('before'), inputFile('a.pdf', 2_000_000), text('after')],
      4_000
    );
    expect(content).toEqual([
      text('before'),
      text('[File "a.pdf" left out: 1.5 MB, no room left in the context]'),
      text('after'),
    ]);
  });
});

it('allows four full results in one request', () => {
  expect(MAX_REQUEST_FILE_CHARS).toBe(4 * MAX_TOOL_RESULT_FILE_CHARS);
});
