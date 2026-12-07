/**
 * Gemini 3+/4 served through OpenAI-compatible Chat Completions proxies returns
 * `tool_calls[].thought_signature` and rejects the follow-up request with 400
 * ("Function call is missing a thought_signature in functionCall parts") unless
 * the signature is echoed back on the assistant tool call.
 */
import { concat } from '@langchain/core/utils/stream';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { AIMessageChunk, BaseMessage } from '@langchain/core/messages';
import { ChatOpenAI } from '@/llm/openai';

type CapturedToolCall = { id: string } & Record<string, unknown>;
type CapturedMessage = { role: string; tool_calls?: CapturedToolCall[] };
type CapturedRequest = { messages: CapturedMessage[] };

const SIGNATURE = 'CsIBAb4+9vsignature==';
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

function chunk(delta: object, finishReason: string | null = null): object {
  return {
    id: 'chatcmpl-1',
    object: 'chat.completion.chunk',
    created: 1,
    model: 'gemini-4-pro',
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  };
}

type SignatureShape =
  | 'top-level'
  | 'extra_content'
  | 'provider_specific_fields';

const signatureFields: Record<SignatureShape, object> = {
  'top-level': { thought_signature: SIGNATURE },
  extra_content: {
    extra_content: { google: { thought_signature: SIGNATURE } },
  },
  provider_specific_fields: {
    provider_specific_fields: { thought_signature: SIGNATURE },
  },
};

/** Mirrors an observed proxy stream: only the first parallel call is signed. */
function toolCallStream(shape: SignatureShape): object[] {
  return [
    chunk({
      role: 'assistant',
      tool_calls: [
        {
          index: 0,
          id: 'call_web_search_a',
          type: 'function',
          function: { name: 'web_search', arguments: '{"query":"a"}' },
          ...signatureFields[shape],
        },
      ],
    }),
    chunk({
      role: 'assistant',
      tool_calls: [
        {
          index: 1,
          id: 'call_web_search_b',
          type: 'function',
          function: { name: 'web_search', arguments: '{"query":"b"}' },
        },
      ],
    }),
    chunk({}, 'tool_calls'),
  ];
}

const textStream = [
  chunk({ role: 'assistant', content: 'done' }),
  chunk({}, 'stop'),
];

function createModel(
  requests: CapturedRequest[],
  shape: SignatureShape = 'top-level'
): ChatOpenAI {
  const fetch = async (_url: RequestInfo | URL, init?: RequestInit) => {
    const request = JSON.parse(String(init?.body)) as CapturedRequest;
    requests.push(request);
    return sse(
      request.messages.some((message) => message.role === 'tool')
        ? textStream
        : toolCallStream(shape)
    );
  };
  return new ChatOpenAI({
    model: 'gemini-4-pro',
    apiKey: 'test-key',
    streaming: true,
    configuration: { baseURL: 'http://proxy.test/v1', fetch },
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

function followUp(assistant: AIMessage): BaseMessage[] {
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

describe('OpenAI-compatible Gemini thought_signature replay', () => {
  it.each<SignatureShape>([
    'top-level',
    'extra_content',
    'provider_specific_fields',
  ])(
    'echoes a %s thought_signature on the follow-up request',
    async (shape) => {
      const requests: CapturedRequest[] = [];
      const model = createModel(requests, shape);
      const turn = await streamToolCallTurn(model);
      expect(turn.tool_calls?.map((call) => call.id)).toEqual([
        'call_web_search_a',
        'call_web_search_b',
      ]);

      const assistant = new AIMessage({
        content: '',
        tool_calls: turn.tool_calls,
        additional_kwargs: turn.additional_kwargs,
      });
      await model.bindTools([tool]).invoke(followUp(assistant));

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
    expect(call).not.toHaveProperty('thought_signature');
  });
});
