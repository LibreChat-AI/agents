import { AIMessage, HumanMessage } from '@langchain/core/messages';
import { describe, expect, it } from '@jest/globals';
import {
  dropOrphanDocumentCitations,
  _convertMessagesToAnthropicPayload,
} from './message_inputs';
import type { AnthropicContentBlockParam } from '../types';
import { CustomAnthropic } from '../index';

/** An answer that cites the first document of the request, as Anthropic returns it. */
const citedAnswer = (): AIMessage =>
  new AIMessage({
    content: [
      {
        type: 'text',
        text: 'The report says revenue grew 12%.',
        citations: [
          {
            type: 'char_location',
            cited_text: 'revenue grew 12%',
            document_index: 0,
            document_title: 'report.txt',
            start_char_index: 10,
            end_char_index: 26,
          },
          {
            type: 'web_search_result_location',
            cited_text: 'growth',
            url: 'https://example.com',
            title: 'Example',
            encrypted_index: 'abc',
          },
        ],
      },
    ],
  });

const citedAnswerContent = (): AnthropicContentBlockParam[] =>
  citedAnswer().content as unknown as AnthropicContentBlockParam[];

const documentTurn = (): HumanMessage =>
  new HumanMessage({
    content: [
      {
        type: 'document',
        source: { type: 'text', media_type: 'text/plain', data: 'Q3: revenue grew 12%.' },
        title: 'report.txt',
        citations: { enabled: true },
      },
      { type: 'text', text: 'What does the report say?' },
    ],
  });

type TextBlock = { type: string; text?: string; citations?: Array<{ type: string }> };

function assistantText(payload: ReturnType<typeof _convertMessagesToAnthropicPayload>): TextBlock {
  const assistant = payload.messages.find((message) => message.role === 'assistant');
  return (assistant?.content as TextBlock[])[0];
}

describe('document citations without their documents', () => {
  it('drops document citations when the request carries no documents, keeping the text', () => {
    const payload = _convertMessagesToAnthropicPayload([
      citedAnswer(),
      new HumanMessage('Summarize the conversation so far.'),
    ]);

    const block = assistantText(payload);
    expect(block.text).toBe('The report says revenue grew 12%.');
    expect(block.citations?.map((citation) => citation.type)).toEqual([
      'web_search_result_location',
    ]);
  });

  it('keeps document citations when the cited document is in the request', () => {
    const payload = _convertMessagesToAnthropicPayload([
      documentTurn(),
      citedAnswer(),
      new HumanMessage('And the outlook?'),
    ]);

    expect(assistantText(payload).citations?.map((citation) => citation.type)).toEqual([
      'char_location',
      'web_search_result_location',
    ]);
  });

  it('removes the citations field entirely when only document citations dangled', () => {
    const answer = new AIMessage({
      content: [
        {
          type: 'text',
          text: 'Page 3 covers it.',
          citations: [
            {
              type: 'page_location',
              cited_text: 'it',
              document_index: 2,
              document_title: 'deck.pdf',
              start_page_number: 3,
              end_page_number: 4,
            },
          ],
        },
      ],
    });
    const payload = _convertMessagesToAnthropicPayload([
      documentTurn(),
      answer,
      new HumanMessage('Thanks.'),
    ]);

    expect(assistantText(payload)).not.toHaveProperty('citations');
    expect(assistantText(payload).text).toBe('Page 3 covers it.');
  });
});

describe('copying', () => {
  const longHistory = (): Array<HumanMessage | AIMessage> => [
    documentTurn(),
    ...Array.from({ length: 20 }, (_, index) => [
      citedAnswer(),
      new HumanMessage(`Follow-up ${index}`),
    ]).flat(),
  ];

  it('returns the same array when every cited document is present', () => {
    const { messages } = _convertMessagesToAnthropicPayload(longHistory());
    expect(dropOrphanDocumentCitations(messages)).toBe(messages);
  });

  it('copies only the messages that held a dangling citation', () => {
    // The converter already drops dangling citations, so put one back to exercise the pass.
    const raw = _convertMessagesToAnthropicPayload([
      new HumanMessage('Start'),
      new AIMessage('No citations here.'),
      new HumanMessage('Then'),
      citedAnswer(),
      new HumanMessage('Summarize.'),
    ]).messages;
    const dangling = raw.map((message, index) =>
      index === 3
        ? { ...message, content: citedAnswerContent() }
        : message
    );
    const result = dropOrphanDocumentCitations(dangling);
    expect(result).not.toBe(dangling);
    expect(result.filter((message, index) => message !== dangling[index])).toEqual([result[3]]);
    expect(assistantText({ messages: [result[3]] } as never).citations?.map((c) => c.type)).toEqual([
      'web_search_result_location',
    ]);
  });
});

describe('documents that server tools returned', () => {
  it('keeps citations into the page a web fetch returned', () => {
    const fetched = new AIMessage({
      content: [
        {
          type: 'server_tool_use',
          id: 'srvtoolu_1',
          name: 'web_fetch',
          input: { url: 'https://example.com/report' },
        },
        {
          type: 'web_fetch_tool_result',
          tool_use_id: 'srvtoolu_1',
          content: {
            type: 'web_fetch_result',
            url: 'https://example.com/report',
            content: {
              type: 'document',
              source: { type: 'text', media_type: 'text/plain', data: 'Revenue grew 12%.' },
              title: 'Report',
              citations: { enabled: true },
            },
          },
        },
        {
          type: 'text',
          text: 'Revenue grew 12%.',
          citations: [
            {
              type: 'char_location',
              cited_text: 'Revenue grew 12%.',
              document_index: 0,
              document_title: 'Report',
              start_char_index: 0,
              end_char_index: 17,
            },
          ],
        },
      ],
    });
    const payload = _convertMessagesToAnthropicPayload([
      new HumanMessage('Fetch the report.'),
      fetched,
      new HumanMessage('Thanks.'),
    ]);

    const assistant = payload.messages.find((message) => message.role === 'assistant');
    const text = (assistant?.content as TextBlock[]).find((block) => block.type === 'text');
    expect(text?.citations?.map((citation) => citation.type)).toEqual(['char_location']);
  });
});

describe('a non-streaming request', () => {
  it('keeps the citations of a single cited text block in the reply', async () => {
    const cited = {
      type: 'text',
      text: 'Revenue grew 12%.',
      citations: [
        {
          type: 'char_location',
          cited_text: 'Revenue grew 12%.',
          document_index: 0,
          document_title: 'report.txt',
          start_char_index: 0,
          end_char_index: 17,
        },
      ],
    };
    const fetch = async (): Promise<Response> =>
      new Response(
        JSON.stringify({
          id: 'msg_2',
          type: 'message',
          role: 'assistant',
          model: 'claude-haiku-4-5',
          content: [cited],
          stop_reason: 'end_turn',
          stop_sequence: null,
          usage: { input_tokens: 10, output_tokens: 3 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    const model = new CustomAnthropic({
      model: 'claude-haiku-4-5',
      anthropicApiKey: 'test-key',
      streaming: false,
      maxRetries: 0,
      clientOptions: { fetch },
    });

    const reply = await model.invoke([documentTurn()]);

    expect(reply.content).toEqual([cited]);
  });

  it('sends the reply without the citations that point at a missing document', async () => {
    const bodies: Array<{ messages: Array<{ role: string; content: unknown }> }> = [];
    const fetch = async (_url: unknown, init?: { body?: unknown }): Promise<Response> => {
      bodies.push(JSON.parse(String(init?.body)));
      return new Response(
        JSON.stringify({
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          model: 'claude-haiku-4-5',
          content: [{ type: 'text', text: 'Revenue grew.' }],
          stop_reason: 'end_turn',
          stop_sequence: null,
          usage: { input_tokens: 10, output_tokens: 3 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    };
    const model = new CustomAnthropic({
      model: 'claude-haiku-4-5',
      anthropicApiKey: 'test-key',
      streaming: false,
      maxRetries: 0,
      clientOptions: { fetch },
    });

    const reply = await model.invoke([
      citedAnswer(),
      new HumanMessage('Summarize the conversation so far.'),
    ]);

    expect(reply.content).toBe('Revenue grew.');
    const assistant = bodies[0].messages.find((message) => message.role === 'assistant');
    expect((assistant?.content as TextBlock[])[0].citations?.map((citation) => citation.type)).toEqual([
      'web_search_result_location',
    ]);
  });
});
