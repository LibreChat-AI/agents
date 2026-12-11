import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { MessageContent } from '@langchain/core/messages';
import {
  ensureThinkingBlockInMessages,
  foldToolBlocksForToollessAgent,
} from './format';
import { HARD_MAX_TOOL_RESULT_CHARS } from '@/utils/truncation';
import { Providers } from '@/common';

const data = Buffer.from('%PDF-1.7 example').toString('base64');
const pdf = {
  type: 'document',
  source: { type: 'base64', media_type: 'application/pdf', data },
  context: 'report.pdf',
  citations: { enabled: true },
};
const text = {
  type: 'document',
  source: { type: 'text', media_type: 'text/plain', data: 'report' },
};
const shared = {
  type: 'file',
  source_type: 'base64',
  data,
  mime_type: 'application/pdf',
  metadata: { filename: 'report.pdf' },
};
const responsesFile = {
  type: 'input_file',
  filename: 'report.pdf',
  file_data: 'data:application/pdf;base64,' + data,
};
const call = { name: 'read', args: {}, id: 'call', type: 'tool_call' as const };
const user = new HumanMessage('Read the report');

function history(file: object, signed = false) {
  return [
    user,
    new AIMessage({
      content: signed
        ? [{ type: 'thinking', thinking: 'read', signature: 'signature' }]
        : '',
      tool_calls: [call],
    }),
    new ToolMessage({
      tool_call_id: 'call',
      content: [
        { type: 'text', text: 'before' },
        file,
        { type: 'text', text: 'after' },
      ] as MessageContent,
    }),
  ];
}

describe('files in folded historical tool results', () => {
  it.each([pdf, text, shared])(
    'preserves the order and metadata of a %j block',
    (file) => {
      const messages = history(file);
      const result = ensureThinkingBlockInMessages(
        messages,
        Providers.ANTHROPIC,
        undefined,
        messages.length
      );
      expect(result.map((m) => m.getType())).toEqual(['human', 'human']);
      expect(result[1].content).toEqual([
        { type: 'text', text: expect.stringContaining('before') },
        file,
        { type: 'text', text: expect.stringContaining('after') },
      ]);
      expect(result[1].content[0]).not.toEqual(
        expect.objectContaining({ text: expect.stringContaining(data) })
      );
    }
  );

  it('retains signed history and current-run unsigned calls verbatim', () => {
    for (const signed of [true, false]) {
      const messages = history(pdf, signed);
      const result = ensureThinkingBlockInMessages(
        messages,
        Providers.ANTHROPIC,
        undefined,
        signed ? messages.length : 1
      );
      expect(result[1]).toBe(messages[1]);
      expect(result[2]).toBe(messages[2]);
    }
  });

  it.each(['tool_result', 'tool_call'])(
    'folds files nested in %s blocks for a tool-less destination',
    (type) => {
      const output = [
        { type: 'text', text: 'first' },
        pdf,
        { type: 'text', text: 'last' },
      ];
      const nested =
        type === 'tool_call'
          ? { type, tool_call: { ...call, output } }
          : { type, tool_use_id: 'call', content: output };
      const result = foldToolBlocksForToollessAgent(
        [user, new AIMessage({ content: [nested] })],
        undefined,
        false,
        undefined,
        Providers.ANTHROPIC
      );
      expect(result[1].content).toEqual([
        { type: 'text', text: expect.stringContaining('first') },
        pdf,
        { type: 'text', text: expect.stringContaining('last') },
      ]);
    }
  );

  it.each([shared, responsesFile])(
    'uses Responses user-file vocabulary for %j',
    (file) => {
      const result = foldToolBlocksForToollessAgent(
        history(file),
        undefined,
        true,
        undefined,
        Providers.OPENAI
      );
      expect(result[1].content[1]).toEqual(responsesFile);
    }
  );

  it.each([
    { ...pdf, source: { ...pdf.source, media_type: 'image/png' } },
    { ...pdf, source: { ...pdf.source, data: 'ab==' } },
    { ...pdf, source: { ...pdf.source, url: 'https://example.org' } },
    { ...pdf, citations: { enabled: 'yes' } },
    {
      ...pdf,
      source: { ...pdf.source, data: 'A'.repeat(HARD_MAX_TOOL_RESULT_CHARS) },
    },
    responsesFile,
  ])(
    'rejects invalid, incompatible and oversized files before serialization',
    (file) => {
      expect(() =>
        ensureThinkingBlockInMessages(history(file), Providers.ANTHROPIC)
      ).toThrow(/document/i);
    }
  );

  it('rejects a foreign provider document and never invokes a file accessor', () => {
    expect(() =>
      ensureThinkingBlockInMessages(history(pdf), Providers.BEDROCK)
    ).toThrow(/document/i);
    const getter = jest.fn(() => data);
    const source = Object.defineProperty({ ...pdf.source }, 'data', {
      get: getter,
      enumerable: true,
    });
    expect(() =>
      ensureThinkingBlockInMessages(
        history({ ...pdf, source }),
        Providers.ANTHROPIC
      )
    ).toThrow(/document/i);
    expect(getter).not.toHaveBeenCalled();
  });
});
