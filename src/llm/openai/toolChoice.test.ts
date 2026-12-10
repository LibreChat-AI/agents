import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import { AzureChatOpenAI, ChatOpenAI } from './index';

const tools = [
  {
    type: 'function' as const,
    function: {
      name: 'lookup',
      parameters: { type: 'object', properties: {} },
    },
  },
];
const history = [
  new HumanMessage('Find the widget count.'),
  new AIMessage({
    content: '',
    tool_calls: [{ id: 'call_lookup', name: 'lookup', args: {} }],
  }),
  new ToolMessage({
    tool_call_id: 'call_lookup',
    content: 'The widget count is 7.',
  }),
  new HumanMessage('Summarize the result.'),
];

describe.each([ChatOpenAI, AzureChatOpenAI])(
  'Responses tool selection (%p)',
  (Model) => {
    it.each([
      ['none', 'none'],
      ['auto', 'auto'],
      ['required', 'required'],
      ['any', 'required'],
      [undefined, undefined],
      ['lookup', { type: 'function', name: 'lookup' }],
      [
        { type: 'function', name: 'lookup' },
        { type: 'function', name: 'lookup' },
      ],
      [
        { type: 'function', function: { name: 'lookup' } },
        { type: 'function', name: 'lookup' },
      ],
    ] as const)(
      'sends %j without changing the tool schema or history',
      async (choice, expected) => {
        const fetch = jest.fn<
          ReturnType<typeof globalThis.fetch>,
          Parameters<typeof globalThis.fetch>
        >(async () =>
          Response.json(
            { error: { message: 'Wire capture complete' } },
            { status: 400 }
          )
        );
        const model = new Model({
          apiKey: 'offline-test',
          azureOpenAIApiKey: 'offline-test',
          azureOpenAIApiInstanceName: 'offline-instance',
          azureOpenAIApiDeploymentName: 'offline-deployment',
          azureOpenAIApiVersion: '2025-04-01-preview',
          model: 'gpt-4.1',
          useResponsesApi: true,
          maxRetries: 0,
          configuration: { fetch, maxRetries: 0 },
        });
        await expect(
          model
            .bindTools(tools, { tool_choice: choice })
            .stream(history)
            .then(async (chunks) => {
              for await (const chunk of chunks) void chunk;
            })
        ).rejects.toThrow('Wire capture complete');
        expect(fetch).toHaveBeenCalledTimes(1);
        const [url, init] = fetch.mock.calls[0];
        expect(new URL(String(url)).pathname).toMatch(/\/responses$/);
        const body: object = JSON.parse(String(init?.body));
        if (expected == null) expect(body).not.toHaveProperty('tool_choice');
        else expect(body).toHaveProperty('tool_choice', expected);
        expect(body).toMatchObject({
          stream: true,
          tools: [{ type: 'function', name: 'lookup' }],
          input: expect.arrayContaining([
            expect.objectContaining({
              type: 'function_call',
              call_id: 'call_lookup',
              name: 'lookup',
            }),
            expect.objectContaining({
              type: 'function_call_output',
              call_id: 'call_lookup',
              output: 'The widget count is 7.',
            }),
          ]),
        });
      }
    );
  }
);
