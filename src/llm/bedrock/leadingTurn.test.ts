import {
  AIMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type {
  BedrockRuntimeClient,
  Message,
} from '@aws-sdk/client-bedrock-runtime';
import type { BaseMessage } from '@langchain/core/messages';
import { CustomChatBedrockConverse } from './index';

/** The messages of the one Converse request the model sends for `messages`. */
async function sent(
  model: string,
  streaming: boolean,
  messages: BaseMessage[]
): Promise<Message[] | undefined> {
  const converse = new CustomChatBedrockConverse({
    model,
    region: 'us-east-1',
    streaming,
    maxRetries: 0,
    credentials: { accessKeyId: 'test', secretAccessKey: 'test' },
  });
  const client = (converse as unknown as { client: BedrockRuntimeClient })
    .client;
  const send = jest
    .spyOn(client, 'send')
    .mockImplementation(async (): Promise<never> => {
      throw new Error('captured');
    });
  await expect(converse.invoke(messages)).rejects.toThrow('captured');
  return (send.mock.calls[0][0].input as { messages?: Message[] }).messages;
}

/** Old history trimmed away: the oldest message left is the assistant's. */
function trimmed(): BaseMessage[] {
  return [
    new SystemMessage('Answer briefly.'),
    new AIMessage({
      content: '',
      tool_calls: [{ id: 'call-1', name: 'search', args: {} }],
    }),
    new ToolMessage({ tool_call_id: 'call-1', content: 'found' }),
    new HumanMessage('What next?'),
  ];
}

describe.each([
  'anthropic.claude-sonnet-4-5-20250929-v1:0',
  'global.anthropic.claude-sonnet-5',
  'amazon.nova-pro-v1:0',
])('a Converse history that opens on an assistant turn, %s', (model) => {
  it.each([true, false])(
    'is sent after a user turn with streaming=%s',
    async (streaming) => {
      const messages = await sent(model, streaming, trimmed());

      /** LangChain's converter keeps the tool result and the question apart; ours joins them. */
      expect(messages?.slice(0, 3).map((message) => message.role)).toEqual([
        'user',
        'assistant',
        'user',
      ]);
      expect(messages?.[1].content?.[0].toolUse?.toolUseId).toBe('call-1');
    }
  );

  it('leaves a history that opens on a user turn as it is', async () => {
    const messages = await sent(model, true, [new HumanMessage('Hello')]);

    expect(messages).toEqual([{ role: 'user', content: [{ text: 'Hello' }] }]);
  });
});
