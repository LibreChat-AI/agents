import { FakeListChatModel } from '@langchain/core/utils/testing';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type { TPayload } from '@/types';
import {
  TokenEncoderManager,
  createTokenCounter,
} from '@/utils/tokens';
import { prepareProviderRequest } from '@/llm/prepareProviderRequest';
import { MAX_TOOL_RESULT_FILE_CHARS } from '@/utils/toolFile';
import { applyContextPruning } from './contextPruning';
import { formatAgentMessages } from './format';
import { projectToolFiles } from './toolFiles';
import { createPruneMessages } from './prune';
import { initializeModel } from '@/llm/init';
import { Providers } from '@/common';

type Block = Exclude<ToolMessage['content'], string>[number];
type Body = { input?: unknown[]; messages?: unknown[] };

const pdfData = (chars: number): string => 'A'.repeat(chars);
const part = (value: string): Block => ({ type: 'input_text', text: value });
const text = (value: string): Block => ({ type: 'text', text: value });
const inputFile = (name: string, chars = 24): Block => ({
  type: 'input_file',
  filename: name,
  file_data: `data:application/pdf;base64,${pdfData(chars)}`,
});
const sharedFile = (name: string, chars = 24): Block => ({
  type: 'file',
  source_type: 'base64',
  mime_type: 'application/pdf',
  data: pdfData(chars),
  metadata: { filename: name },
});

const call = (id: string): AIMessage =>
  new AIMessage({
    content: '',
    tool_calls: [{ id, name: 'lookup', args: {}, type: 'tool_call' }],
  });
const result = (id: string, content: Block[]): ToolMessage =>
  new ToolMessage({ content, tool_call_id: id, name: 'lookup' });
const history = (...results: Block[][]): BaseMessage[] => [
  new HumanMessage('Look'),
  ...results.flatMap((content, i) => [
    call(`call_${i}`),
    result(`call_${i}`, content),
  ]),
];
const reload = (...results: Block[][]): BaseMessage[] => {
  const payload: TPayload = [
    { role: 'user', content: 'Look' },
    {
      role: 'assistant',
      content: results.map((content, i) => ({
        type: 'tool_call' as const,
        tool_call: {
          id: `call_${i}`,
          name: 'lookup',
          args: '{}',
          output: JSON.stringify(content),
          outputFormat: 'blocks' as const,
        },
      })),
    },
  ];
  return formatAgentMessages(payload).messages;
};

/** Preparing a request never calls the model. */
const unused = new FakeListChatModel({ responses: [] });

/** What really leaves for the provider, through its own client. */
async function send(
  provider: Providers.OPENAI | Providers.ANTHROPIC,
  messages: BaseMessage[],
  useResponsesApi = false,
  prepared = true
): Promise<Body> {
  const bodies: Body[] = [];
  const fetch = async (_: unknown, init?: RequestInit): Promise<Response> => {
    bodies.push(JSON.parse(String(init?.body)));
    return new Response('{}', {
      status: 400,
      headers: { 'Content-Type': 'application/json' },
    });
  };
  const options = { apiKey: 'test', streaming: false, maxRetries: 0 };
  const model =
    provider === Providers.ANTHROPIC
      ? initializeModel({
        provider,
        clientOptions: {
          ...options,
          model: 'claude-sonnet-4-5',
          clientOptions: { fetch },
        },
      })
      : initializeModel({
        provider,
        clientOptions: {
          ...options,
          model: 'gpt-4.1',
          useResponsesApi,
          configuration: { fetch },
        },
      });
  const sent = prepared
    ? prepareProviderRequest({ model, messages, provider }).messages
    : messages;
  await model.invoke(sent).catch(() => undefined);
  expect(bodies).toHaveLength(1);
  return bodies[0];
}

describe('OpenAI Responses', () => {
  it.each([
    ['sent directly', history],
    ['read back from storage', reload],
  ])('gets text, file, text as three parts when %s', async (_, build) => {
    for (const file of [inputFile('a.pdf', 800_000), sharedFile('a.pdf', 800_000)]) {
      const { input } = await send(
        Providers.OPENAI,
        build([part('before'), file, part('after')]),
        true
      );
      expect(input).toContainEqual({
        type: 'function_call_output',
        call_id: 'call_0',
        output: [part('before'), inputFile('a.pdf', 800_000), part('after')],
      });
    }
  });

  it('keeps two calls and their results in order', async () => {
    const { input } = await send(
      Providers.OPENAI,
      reload([inputFile('one.pdf')], [inputFile('two.pdf')]),
      true
    );
    expect(input?.slice(1)).toEqual([
      expect.objectContaining({ type: 'function_call', call_id: 'call_0' }),
      expect.objectContaining({ type: 'function_call', call_id: 'call_1' }),
      expect.objectContaining({
        call_id: 'call_0',
        output: [inputFile('one.pdf')],
      }),
      expect.objectContaining({
        call_id: 'call_1',
        output: [inputFile('two.pdf')],
      }),
    ]);
  });

  it('gets an image beside a file as an image', async () => {
    const url = 'data:image/png;base64,iVBORw0KGgo=';
    const { input } = await send(
      Providers.OPENAI,
      reload([{ type: 'image_url', image_url: { url } }, inputFile('a.pdf')]),
      true
    );
    expect(input).toContainEqual(
      expect.objectContaining({
        output: [
          { type: 'input_image', image_url: url, detail: 'auto' },
          inputFile('a.pdf'),
        ],
      })
    );
  });

  it('gets bounded results when the client is called directly', async () => {
    const body = JSON.stringify(
      await send(
        Providers.OPENAI,
        history(
          [part('x'.repeat(1_000_000)), inputFile('small.pdf')],
          [inputFile('big.pdf', MAX_TOOL_RESULT_FILE_CHARS + 4)]
        ),
        true,
        false
      )
    );
    expect(body.length).toBeLessThan(450_000);
    expect(body).toContain(JSON.stringify(inputFile('small.pdf')));
    expect(body).toContain('[File \\"big.pdf\\" left out: 3.76 MB');
  });

  it('gets a note, and no base64, for a file over the limit', async () => {
    const big = inputFile('big.pdf', MAX_TOOL_RESULT_FILE_CHARS + 4);
    const body = await send(Providers.OPENAI, history([big]), true);
    expect(JSON.stringify(body)).toContain('[File \\"big.pdf\\" left out: 3.76 MB');
    expect(JSON.stringify(body)).not.toContain('AAAA');
  });

  it('gets a directory listing as the same text as before', async () => {
    const listing = [{ type: 'file', path: 'src/a.ts', size: 12 }];
    const { input } = await send(Providers.OPENAI, history(listing), true);
    expect(input).toContainEqual(
      expect.objectContaining({ output: JSON.stringify(listing) })
    );
  });
});

describe('other providers', () => {
  it('sends Anthropic a large shared PDF after a reload', async () => {
    const { messages } = await send(
      Providers.ANTHROPIC,
      reload([text('before'), sharedFile('a.pdf', 800_000), text('after')])
    );
    expect(JSON.stringify(messages)).toContain(pdfData(800_000));
    expect(JSON.stringify(messages)).toContain('"type":"document"');
  });

  it('sends Anthropic Responses text beside a shared PDF as text', async () => {
    const { messages } = await send(
      Providers.ANTHROPIC,
      reload([part('before'), sharedFile('a.pdf'), part('after')])
    );
    expect(messages).toContainEqual(
      expect.objectContaining({
        content: [
          expect.objectContaining({
            type: 'tool_result',
            content: [
              expect.objectContaining(text('before')),
              expect.objectContaining({ type: 'document' }),
              expect.objectContaining(text('after')),
            ],
          }),
        ],
      })
    );
  });

  it('leaves only the note of a result that was one large input_file', async () => {
    const build = (): BaseMessage[] => reload([inputFile('a.pdf', 800_000)]);
    for (const provider of [Providers.ANTHROPIC, Providers.OPENAI] as const) {
      const body = JSON.stringify(await send(provider, build()));
      expect(body).toContain('[File \\"a.pdf\\" left out: 0.6 MB');
      expect(body).not.toContain('AAAA');
    }
  });

  it('sends Anthropic the text around a file over the limit', async () => {
    const body = JSON.stringify(
      await send(
        Providers.ANTHROPIC,
        reload([
          part('before'),
          inputFile('big.pdf', MAX_TOOL_RESULT_FILE_CHARS + 4),
        ])
      )
    );
    expect(body).toContain('before');
    expect(body).toContain('[File \\"big.pdf\\" left out: 3.76 MB');
    expect(body).not.toContain('AAAA');
  });

  it('sends Anthropic an input_file as JSON text, also after a reload', async () => {
    const content = [part('before'), inputFile('a.pdf'), part('after')];
    const { messages } = await send(Providers.ANTHROPIC, reload(content));
    expect(JSON.stringify(messages)).toContain(
      JSON.stringify(JSON.stringify(content)).slice(1, -1)
    );
  });

  it('keeps today\'s limit for Chat Completions', async () => {
    const body = await send(
      Providers.OPENAI,
      reload([text('before'), sharedFile('a.pdf', 800_000)])
    );
    expect(JSON.stringify(body)).toContain('[File \\"a.pdf\\" left out: 0.6 MB');
    expect(JSON.stringify(body)).not.toContain('AAAA');
  });

  it.each([Providers.BEDROCK, Providers.GOOGLE, Providers.ANTHROPIC])(
    'never cuts an input_file into half a file for %s',
    (provider) => {
      const [message] = prepareProviderRequest({
        model: unused,
        messages: reload([part('before'), inputFile('a.pdf', 800_000)]),
        provider,
      }).messages.slice(-1);
      const sent = JSON.stringify(message.content);
      expect(sent).toContain('before');
      expect(sent).toContain(
        '[File \\"a.pdf\\" left out: 0.6 MB, the limit here is 0.3 MB]'
      );
      expect(sent).not.toContain('AAAA');
    }
  );

  it.each([Providers.BEDROCK, Providers.GOOGLE, Providers.VERTEXAI])(
    'keeps today\'s limit for %s',
    (provider) => {
      const prepared = (chars: number): string =>
        JSON.stringify(
          prepareProviderRequest({
            model: unused,
            messages: reload([text('before'), sharedFile('a.pdf', chars)]),
            provider,
          }).messages.map((message) => message.content)
        );
      expect(prepared(800_000)).toContain('[File \\"a.pdf\\" left out: 0.6 MB');
      expect(prepared(800_000)).not.toContain('AAAA');
      expect(prepared(4_000)).toContain(pdfData(4_000));
    }
  );
});

describe('the request limit', () => {
  const names = ['a', 'b', 'c', 'd', 'e'];
  const full = names.map((name) => [
    sharedFile(`${name}.pdf`, MAX_TOOL_RESULT_FILE_CHARS),
  ]);

  it.each(['responses', 'documents'] as const)(
    'keeps the newest files for %s and notes the oldest',
    (destination) => {
      const messages = history(...full);
      const projected = projectToolFiles(messages, destination);
      const contents = projected
        .filter((message) => message instanceof ToolMessage)
        .map((message) => message.content);
      expect(contents[0]).toEqual([
        text(
          '[File "a.pdf" left out: 3.75 MB, the limit is 15 MB for all tool files in one request]'
        ),
      ]);
      expect(contents.slice(1)).toEqual(full.slice(1));
      expect(messages[2].content).toEqual(full[0]);
    }
  );
});

describe('context', () => {
  afterAll(() => TokenEncoderManager.reset());

  const prune = async (
    maxTokens: number,
    toolFiles?: 'responses'
  ): Promise<{ count: number; kept: BaseMessage[]; messages: BaseMessage[] }> => {
    const tokenCounter = await createTokenCounter();
    const messages = history([part('before'), inputFile('a.pdf', 4_000_000)]);
    const indexTokenCountMap = Object.fromEntries(
      messages.map((message, i) => [String(i), tokenCounter(message)])
    );
    const count = indexTokenCountMap['2'];
    const { context } = createPruneMessages({
      maxTokens,
      startIndex: 0,
      tokenCounter,
      indexTokenCountMap,
      provider: Providers.OPENAI,
    })({ messages, toolFiles });
    return { count, kept: context, messages };
  };

  it('counts a large file and keeps it whole while it fits', async () => {
    const { count, kept } = await prune(1_000_000, 'responses');
    expect(count).toBeGreaterThan(50_000);
    expect(kept[2].content).toEqual([
      part('before'),
      inputFile('a.pdf', 4_000_000),
    ]);
  });

  it('takes the file out with a note once it overflows the context', async () => {
    const { kept } = await prune(20_000, 'responses');
    const sent = JSON.stringify(kept.map(({ content }) => content));
    expect(sent).toContain('[File \\"a.pdf\\" left out: 3 MB');
    expect(sent).not.toContain('AAAA');
  });

  it('weighs the file in before summarizing and stores no base64 for it', async () => {
    const tokenCounter = await createTokenCounter();
    const pruneTo = (
      maxTokens: number
    ): ReturnType<ReturnType<typeof createPruneMessages>> => {
      const messages = [
        ...history([part('before'), inputFile('a.pdf', 4_000_000)]),
        new AIMessage('It is a report.'),
        new HumanMessage('Thanks. And now?'),
      ];
      return createPruneMessages({
        maxTokens,
        startIndex: 0,
        tokenCounter,
        indexTokenCountMap: Object.fromEntries(
          messages.map((message, i) => [String(i), tokenCounter(message)])
        ),
        provider: Providers.OPENAI,
        summarizationEnabled: true,
      })({ messages, toolFiles: 'responses' });
    };
    expect(pruneTo(200_000).prePruneContextTokens).toBeGreaterThan(50_000);
    const pruned = pruneTo(40_000);
    expect(pruned.contextPressure).toBeGreaterThan(1);
    const original = pruned.originalToolContent?.get(2);
    expect(original).toContain('a.pdf');
    expect(original).not.toContain('AAAA');
  });

  it('takes an old file out when it trims old results', () => {
    const messages = [
      ...history([part('before'), inputFile('a.pdf', 4_000_000)]),
      ...Array.from({ length: 12 }, (_, i) => [
        new AIMessage(`answer ${i}`),
        new HumanMessage(`question ${i}`),
      ]).flat(),
    ];
    applyContextPruning({
      messages,
      indexTokenCountMap: {},
      tokenCounter: () => 1,
      config: { enabled: true },
    });
    expect(messages[2].content).toEqual([
      text('before'),
      text('[File "a.pdf" left out: 3 MB, no room left in the context]'),
    ]);
  });
});
