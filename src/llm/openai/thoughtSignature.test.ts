/**
 * Gemini 3+/4 served through OpenAI-compatible Chat Completions proxies returns
 * `tool_calls[].thought_signature` and rejects the follow-up request with 400
 * ("Function call is missing a thought_signature in functionCall parts") unless
 * the signature is echoed back on the assistant tool call. Replay must stay
 * scoped to the model and proxy endpoint that signed the call so handoffs or
 * fallbacks to official OpenAI or other models never forward foreign fields.
 */
import { concat } from '@langchain/core/utils/stream';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { AIMessageChunk, BaseMessage } from '@langchain/core/messages';
import type { ProviderTextProtection } from '@/protection/providerText';
import {
  isToolCallSignatureOrigin,
  OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY,
} from '@/llm/openai/streamMetadata';
import { withProviderTextBoundary } from '@/llm/providerTextBoundary';
import { _convertMessagesToOpenAIParams } from '@/llm/openai/utils';
import { projectToolMessagesForProvider } from '@/messages/prune';
import { ChatOpenAI } from '@/llm/openai';
import { Providers } from '@/common';

type SignatureFields = {
  thought_signature?: string;
  extra_content?: { google?: { thought_signature?: string } };
  provider_specific_fields?: { thought_signature?: string };
};

type CapturedToolCall = {
  id: string;
  type: string;
  function: { name: string; arguments: string };
} & SignatureFields;

type CapturedMessage = { role: string; tool_calls?: CapturedToolCall[] };
type CapturedRequest = { messages: CapturedMessage[] };

const SIGNATURE = 'CsIBAb4+9vsignature==';
const SECOND_SIGNATURE = 'CsIBAb4+9vsecond==';
const PROXY_BASE_URL = 'http://proxy.test/v1';

const tool = {
  type: 'function' as const,
  function: {
    name: 'web_search',
    description: 'Search the web',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string' } },
      required: ['query'],
    },
  },
};

function sse(chunks: readonly object[]): Response {
  const body =
    chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') +
    'data: [DONE]\n\n';
  return new Response(body, {
    headers: { 'content-type': 'text/event-stream' },
  });
}

function jsonResponse(body: object): Response {
  return new Response(JSON.stringify(body), {
    headers: { 'content-type': 'application/json' },
  });
}

function chunk(
  delta: object,
  finishReason: string | null = null,
  model = 'gemini-4-pro'
): object {
  return {
    id: 'chatcmpl-1',
    object: 'chat.completion.chunk',
    created: 1,
    model,
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  };
}

type SignatureShape =
  | 'top-level'
  | 'extra_content'
  | 'provider_specific_fields';

const signatureFields: Record<SignatureShape, SignatureFields> = {
  'top-level': { thought_signature: SIGNATURE },
  extra_content: {
    extra_content: { google: { thought_signature: SIGNATURE } },
  },
  provider_specific_fields: {
    provider_specific_fields: { thought_signature: SIGNATURE },
  },
};

function makeSignatureFields(
  shape: SignatureShape,
  signature: string
): SignatureFields {
  switch (shape) {
  case 'top-level':
    return { thought_signature: signature };
  case 'extra_content':
    return { extra_content: { google: { thought_signature: signature } } };
  case 'provider_specific_fields':
    return { provider_specific_fields: { thought_signature: signature } };
  }
}

/** Mirrors an observed proxy stream: only the first parallel call is signed. */
function toolCallStream(
  shape: SignatureShape,
  options?: { idPrefix?: string; model?: string; signature?: string }
): object[] {
  const idPrefix = options?.idPrefix ?? 'call_web_search';
  const model = options?.model ?? 'gemini-4-pro';
  const sigPayload = makeSignatureFields(
    shape,
    options?.signature ?? SIGNATURE
  );
  return [
    chunk(
      {
        role: 'assistant',
        tool_calls: [
          {
            index: 0,
            id: `${idPrefix}_a`,
            type: 'function',
            function: { name: 'web_search', arguments: '{"query":"a"}' },
            ...sigPayload,
          },
        ],
      },
      null,
      model
    ),
    chunk(
      {
        role: 'assistant',
        tool_calls: [
          {
            index: 1,
            id: `${idPrefix}_b`,
            type: 'function',
            function: { name: 'web_search', arguments: '{"query":"b"}' },
          },
        ],
      },
      null,
      model
    ),
    chunk({}, 'tool_calls', model),
  ];
}

const textStream = [
  chunk({ role: 'assistant', content: 'done' }),
  chunk({}, 'stop'),
];

const textCompletion = {
  id: 'chatcmpl-text',
  object: 'chat.completion',
  created: 1,
  model: 'gemini-4-pro',
  choices: [
    {
      index: 0,
      message: { role: 'assistant', content: 'done' },
      finish_reason: 'stop',
    },
  ],
};

type ModelFactoryOptions = {
  model?: string;
  baseURL?: string | null;
  streaming?: boolean;
  firstPartyEndpoint?: boolean;
  includeReasoningContent?: boolean;
  includeReasoningDetails?: boolean;
  shape?: SignatureShape;
  toolChunks?: readonly object[];
  toolCompletion?: object;
};

function createModel(
  requests: CapturedRequest[],
  options: ModelFactoryOptions = {}
): ChatOpenAI {
  const modelName = options.model ?? 'gemini-4-pro';
  const shape = options.shape ?? 'top-level';
  const streaming = options.streaming ?? true;
  const fetch = async (_url: RequestInfo | URL, init?: RequestInit) => {
    const request = JSON.parse(String(init?.body)) as CapturedRequest;
    requests.push(request);
    const hasToolResult = request.messages.some(
      (message) => message.role === 'tool'
    );
    if (!streaming) {
      return jsonResponse(
        hasToolResult
          ? textCompletion
          : (options.toolCompletion ?? {
            id: 'chatcmpl-tool',
            object: 'chat.completion',
            created: 1,
            model: modelName,
            choices: [
              {
                index: 0,
                message: {
                  role: 'assistant',
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_web_search_a',
                      type: 'function',
                      function: {
                        name: 'web_search',
                        arguments: '{"query":"a"}',
                      },
                      ...signatureFields[shape],
                    },
                    {
                      id: 'call_web_search_b',
                      type: 'function',
                      function: {
                        name: 'web_search',
                        arguments: '{"query":"b"}',
                      },
                    },
                  ],
                },
                finish_reason: 'tool_calls',
              },
            ],
          })
      );
    }
    return sse(
      hasToolResult
        ? textStream
        : (options.toolChunks ?? toolCallStream(shape, { model: modelName }))
    );
  };
  const configuration =
    options.baseURL === null
      ? { fetch }
      : { baseURL: options.baseURL ?? PROXY_BASE_URL, fetch };
  return new ChatOpenAI({
    model: modelName,
    apiKey: 'test-key',
    streaming,
    firstPartyEndpoint: options.firstPartyEndpoint,
    includeReasoningContent: options.includeReasoningContent,
    includeReasoningDetails: options.includeReasoningDetails,
    _lc_stream_delay: 0,
    configuration,
  });
}

async function streamToolCallTurn(model: ChatOpenAI): Promise<AIMessageChunk> {
  let message: AIMessageChunk | undefined;
  for await (const next of await model
    .bindTools([tool])
    .stream([new HumanMessage('weather in a and b')])) {
    message = message == null ? next : concat(message, next);
  }
  if (message == null) throw new Error('empty stream');
  return message;
}

function followUp(assistant: AIMessage | AIMessageChunk): BaseMessage[] {
  return [
    new HumanMessage('weather in a and b'),
    assistant,
    ...(assistant.tool_calls ?? []).map(
      (call) =>
        new ToolMessage({ tool_call_id: call.id ?? '', content: 'sunny' })
    ),
  ];
}

function sentToolCalls(request: CapturedRequest): CapturedToolCall[] {
  return request.messages
    .filter((message) => message.role === 'assistant')
    .flatMap((message) => message.tool_calls ?? []);
}

function expectNoSignatureFields(call: CapturedToolCall): void {
  expect(call).not.toHaveProperty('thought_signature');
  expect(call).not.toHaveProperty('extra_content');
  expect(call).not.toHaveProperty('provider_specific_fields');
}

describe('OpenAI-compatible Gemini thought_signature replay', () => {
  it.each<SignatureShape>([
    'top-level',
    'extra_content',
    'provider_specific_fields',
  ])(
    'echoes a %s thought_signature on the follow-up request',
    async (shape) => {
      const requests: CapturedRequest[] = [];
      const model = createModel(requests, { shape });
      const turn = await streamToolCallTurn(model);
      expect(turn.tool_calls?.map((call) => call.id)).toEqual([
        'call_web_search_a',
        'call_web_search_b',
      ]);
      expect(
        isToolCallSignatureOrigin(
          turn.response_metadata[OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY]
        )
      ).toBe(true);

      const projected = projectToolMessagesForProvider(
        followUp(turn),
        10_000,
        Providers.OPENAI
      );
      await model.bindTools([tool]).invoke(projected);

      const [signed, unsigned] = sentToolCalls(requests[1]);
      expect(signed).toEqual({
        id: 'call_web_search_a',
        type: 'function',
        function: { name: 'web_search', arguments: '{"query":"a"}' },
        ...signatureFields[shape],
      });
      expect(unsigned).toEqual({
        id: 'call_web_search_b',
        type: 'function',
        function: { name: 'web_search', arguments: '{"query":"b"}' },
      });
    }
  );

  it('stamps split signature deltas and deduplicates origin across multiple signed chunks', async () => {
    const requests: CapturedRequest[] = [];
    const model = createModel(requests, {
      toolChunks: [
        chunk({
          role: 'assistant',
          tool_calls: [
            {
              index: 0,
              id: 'call_split_a',
              type: 'function',
              function: { name: 'web_search', arguments: '' },
            },
          ],
        }),
        chunk({
          tool_calls: [
            {
              index: 0,
              function: { arguments: '{"query":"a"}' },
              thought_signature: SIGNATURE,
            },
          ],
        }),
        chunk({
          tool_calls: [
            {
              index: 1,
              id: 'call_split_b',
              type: 'function',
              function: { name: 'web_search', arguments: '{"query":"b"}' },
              thought_signature: SECOND_SIGNATURE,
            },
          ],
        }),
        chunk({}, 'tool_calls'),
      ],
    });

    const turn = await streamToolCallTurn(model);
    const origin =
      turn.response_metadata[OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY];
    expect(isToolCallSignatureOrigin(origin)).toBe(true);

    await model.bindTools([tool]).invoke(followUp(turn));
    expect(sentToolCalls(requests[1])).toEqual([
      {
        id: 'call_split_a',
        type: 'function',
        function: { name: 'web_search', arguments: '{"query":"a"}' },
        thought_signature: SIGNATURE,
      },
      {
        id: 'call_split_b',
        type: 'function',
        function: { name: 'web_search', arguments: '{"query":"b"}' },
        thought_signature: SECOND_SIGNATURE,
      },
    ]);
  });

  it('replays a signed tool call on non-streaming Completions round trips', async () => {
    const requests: CapturedRequest[] = [];
    const model = createModel(requests, { streaming: false });

    const turn = await model
      .bindTools([tool])
      .invoke([new HumanMessage('weather in a and b')]);
    expect(
      isToolCallSignatureOrigin(
        turn.response_metadata[OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY]
      )
    ).toBe(true);

    await model.bindTools([tool]).invoke(followUp(turn));
    const [signed, unsigned] = sentToolCalls(requests[1]);
    expect(signed.thought_signature).toBe(SIGNATURE);
    expectNoSignatureFields(unsigned);
  });

  it('does not forward Gemini signatures on handoff/fallback to official OpenAI', async () => {
    const envBaseURL = process.env.OPENAI_BASE_URL;
    delete process.env.OPENAI_BASE_URL;
    try {
      const geminiRequests: CapturedRequest[] = [];
      const gemini = createModel(geminiRequests);
      const turn = await streamToolCallTurn(gemini);
      const history = projectToolMessagesForProvider(
        followUp(turn),
        10_000,
        Providers.OPENAI
      );

      for (const streaming of [true, false]) {
        for (const baseURL of [null, 'https://api.openai.com/v1'] as const) {
          const gptRequests: CapturedRequest[] = [];
          const gpt = createModel(gptRequests, {
            model: 'gpt-4o',
            baseURL,
            streaming,
          });
          await gpt.bindTools([tool]).invoke(history);
          const calls = sentToolCalls(gptRequests[0]);
          expect(calls).toHaveLength(2);
          for (const call of calls) {
            expectNoSignatureFields(call);
          }
        }
      }
    } finally {
      if (envBaseURL == null) {
        delete process.env.OPENAI_BASE_URL;
      } else {
        process.env.OPENAI_BASE_URL = envBaseURL;
      }
    }
  });

  it.each([
    [
      'different model on the same proxy',
      { model: 'gpt-4o', baseURL: PROXY_BASE_URL },
    ],
    [
      'another Gemini model on the same proxy',
      { model: 'gemini-4-flash', baseURL: PROXY_BASE_URL },
    ],
    [
      'same model on a different proxy',
      { model: 'gemini-4-pro', baseURL: 'http://other-proxy.test/v1' },
    ],
    [
      'first-party endpoint declared on a proxy URL',
      {
        model: 'gemini-4-pro',
        baseURL: PROXY_BASE_URL,
        firstPartyEndpoint: true,
      },
    ],
    [
      'different model with custom message params enabled',
      {
        model: 'gpt-4o',
        baseURL: PROXY_BASE_URL,
        includeReasoningContent: true,
        includeReasoningDetails: true,
      },
    ],
  ])(
    'does not forward Gemini signatures to a %s',
    async (_label, destinationOptions) => {
      const geminiRequests: CapturedRequest[] = [];
      const gemini = createModel(geminiRequests);
      const turn = await streamToolCallTurn(gemini);
      const history = projectToolMessagesForProvider(
        followUp(turn),
        10_000,
        Providers.OPENAI
      );

      const destinationRequests: CapturedRequest[] = [];
      const destination = createModel(destinationRequests, destinationOptions);
      await destination.bindTools([tool]).invoke(history);

      const calls = sentToolCalls(destinationRequests[0]);
      expect(calls).toHaveLength(2);
      for (const call of calls) {
        expectNoSignatureFields(call);
      }
    }
  );

  it('replays only same-origin signatures in mixed multi-model history', async () => {
    const proRequests: CapturedRequest[] = [];
    const pro = createModel(proRequests, {
      model: 'gemini-4-pro',
      toolChunks: toolCallStream('top-level', {
        idPrefix: 'call_pro',
        model: 'gemini-4-pro',
        signature: SIGNATURE,
      }),
    });
    const proTurn = await streamToolCallTurn(pro);

    const flashRequests: CapturedRequest[] = [];
    const flash = createModel(flashRequests, {
      model: 'gemini-4-flash',
      toolChunks: toolCallStream('top-level', {
        idPrefix: 'call_flash',
        model: 'gemini-4-flash',
        signature: SECOND_SIGNATURE,
      }),
    });
    const flashTurn = await streamToolCallTurn(flash);

    const mixedHistory: BaseMessage[] = [
      ...followUp(proTurn),
      new HumanMessage('follow up on flash'),
      flashTurn,
      ...(flashTurn.tool_calls ?? []).map(
        (call) =>
          new ToolMessage({ tool_call_id: call.id ?? '', content: 'cloudy' })
      ),
    ];

    await flash.bindTools([tool]).invoke(mixedHistory);
    const calls = sentToolCalls(flashRequests[1]);
    expect(calls).toHaveLength(4);
    expect(calls[0].id).toBe('call_pro_a');
    expectNoSignatureFields(calls[0]);
    expect(calls[1].id).toBe('call_pro_b');
    expectNoSignatureFields(calls[1]);
    expect(calls[2]).toEqual({
      id: 'call_flash_a',
      type: 'function',
      function: { name: 'web_search', arguments: '{"query":"a"}' },
      thought_signature: SECOND_SIGNATURE,
    });
    expect(calls[3].id).toBe('call_flash_b');
    expectNoSignatureFields(calls[3]);
  });

  it('does not replay signatures without a matching origin in _convertMessagesToOpenAIParams', async () => {
    const geminiRequests: CapturedRequest[] = [];
    const gemini = createModel(geminiRequests);
    const turn = await streamToolCallTurn(gemini);

    const converted = _convertMessagesToOpenAIParams(
      followUp(turn),
      'deepseek-v4-pro',
      { includeReasoningContent: true }
    );
    const assistantParam = converted[1] as CapturedMessage;
    expect(assistantParam.tool_calls).toHaveLength(2);
    for (const call of assistantParam.tool_calls ?? []) {
      expectNoSignatureFields(call);
    }

    const unstamped = new AIMessage({
      content: '',
      tool_calls: turn.tool_calls,
      additional_kwargs: turn.additional_kwargs,
    });
    const requests: CapturedRequest[] = [];
    const sameModel = createModel(requests);
    await sameModel.bindTools([tool]).invoke(followUp(unstamped));
    for (const call of sentToolCalls(requests[0])) {
      expectNoSignatureFields(call);
    }
  });

  it('admits the stamped origin key through provider text protection', async () => {
    const requests: CapturedRequest[] = [];
    const model = createModel(requests);
    const policy: ProviderTextProtection = {
      version: 1,
      timeoutMs: 10_000,
      maxAttemptBytes: 64 * 1024,
      maxBufferedBytes: 256 * 1024,
      classify: () => 'prose',
      inspect: ({ content }) => ({
        version: 1,
        ok: true,
        value: { content, replacements: 0, categories: [] },
      }),
    };
    const protectedModel = withProviderTextBoundary(
      model.bindTools([tool]),
      policy,
      Providers.OPENAI
    );
    if (protectedModel.stream == null) {
      throw new Error('expected protected model to support stream');
    }

    let combined: AIMessageChunk | undefined;
    for await (const next of await protectedModel.stream([
      new HumanMessage('weather in a and b'),
    ])) {
      const chunkMessage = next as AIMessageChunk;
      combined =
        combined == null ? chunkMessage : concat(combined, chunkMessage);
    }
    expect(combined).toBeDefined();
    expect(
      isToolCallSignatureOrigin(
        combined?.response_metadata[OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY]
      )
    ).toBe(true);
    expect(isToolCallSignatureOrigin('not-a-hex-digest')).toBe(false);
  });

  it('leaves tool calls without a signature unchanged', async () => {
    const requests: CapturedRequest[] = [];
    const model = createModel(requests);
    const assistant = new AIMessage({
      content: '',
      tool_calls: [
        { id: 'call_plain', name: 'web_search', args: { query: 'a' } },
      ],
    });
    await model.bindTools([tool]).invoke(followUp(assistant));

    const [call] = sentToolCalls(requests[0]);
    expect(call.id).toBe('call_plain');
    expectNoSignatureFields(call);
  });
});
