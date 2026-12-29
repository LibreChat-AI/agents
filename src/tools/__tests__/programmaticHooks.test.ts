import { z } from 'zod';
import { createServer } from 'node:http';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import { describe, it, expect, afterEach } from '@jest/globals';
import type { BaseMessage } from '@langchain/core/messages';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import type {
  PostToolUseHookInput,
  PostToolUseFailureHookInput,
} from '@/hooks';
import { createBashProgrammaticToolCallingTool } from '../BashProgrammaticToolCalling';
import { createLocalBashProgrammaticToolCallingTool } from '../local';
import { createProgrammaticToolCallingTool } from '../ProgrammaticToolCalling';
import { HookRegistry } from '@/hooks';
import { ToolNode } from '../ToolNode';
import { Constants } from '@/common';

let api: Server | undefined;
afterEach(async () => {
  await new Promise((resolve) =>
    api == null ? resolve(null) : api.close(resolve)
  );
  api = undefined;
});

/** Stands in for the Code API: the program makes these calls at once, then ends. */
async function serve(ids: string[]) {
  const answers: Array<Record<string, unknown>> = [];
  api = createServer((request, response) => {
    let body = '';
    request.on('data', (chunk) => (body += chunk));
    request.on('end', () => {
      const { tool_results } = JSON.parse(body);
      answers.push(...(tool_results ?? []));
      response.setHeader('content-type', 'application/json');
      response.end(
        JSON.stringify(
          tool_results != null
            ? { status: 'completed', session_id: 's', stdout: 'done' }
            : {
              status: 'tool_call_required',
              continuation_token: 'next',
              session_id: 's',
              tool_calls: ids.map((id, index) => ({
                id: `inner-${index}`,
                name: 'read_note',
                input: { id },
              })),
            }
        )
      );
    });
  });
  await new Promise<void>((resolve) => api!.listen(0, '127.0.0.1', resolve));
  const baseUrl = `http://127.0.0.1:${(api.address() as AddressInfo).port}`;
  return { answers, baseUrl };
}

const readNote = tool(
  async ({ id }: { id: string }) => {
    if (id === 'missing') throw new Error('No such note');
    return `note ${id}`;
  },
  {
    name: 'read_note',
    description: 'Reads a note',
    schema: z.object({ id: z.string() }),
  }
);

async function run(program: ToolNodeTool, hooks: HookRegistry, code = 'x') {
  const node = new ToolNode({
    tools: [program, readNote],
    hookRegistry: hooks,
    agentId: 'agent',
    toolRegistry: new Map([
      [
        'read_note',
        {
          name: 'read_note',
          allowed_callers: ['code_execution' as const],
          parameters: {
            type: 'object' as const,
            properties: { id: { type: 'string' as const } },
          },
        },
      ],
    ]),
  });
  const { messages } = (await node.invoke(
    {
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [{ id: 'outer', name: program.name, args: { code } }],
        }),
      ],
    },
    { configurable: { run_id: 'run', thread_id: 'thread' } }
  )) as { messages: BaseMessage[] };
  return messages;
}
type ToolNodeTool = ReturnType<typeof createProgrammaticToolCallingTool>;

type Seen = PostToolUseHookInput | PostToolUseFailureHookInput;
function watch(
  output: { updatedOutput?: unknown; additionalContext?: string } = {}
) {
  const seen: Seen[] = [];
  const hooks = new HookRegistry();
  hooks.register('PostToolUse', {
    pattern: '^read_note$',
    hooks: [
      async (input) => {
        seen.push(input);
        return output;
      },
    ],
  });
  hooks.register('PostToolUseFailure', {
    pattern: '^read_note$',
    hooks: [
      async (input) => {
        seen.push(input);
        return {};
      },
    ],
  });
  return { hooks, seen };
}

const create = {
  [Constants.PROGRAMMATIC_TOOL_CALLING]: createProgrammaticToolCallingTool,
  [Constants.BASH_PROGRAMMATIC_TOOL_CALLING]:
    createBashProgrammaticToolCallingTool,
};

describe('hooks after a call made by code', () => {
  it.each(Object.entries(create))(
    'tells them the result, and the program gets what they replace it with (%s)',
    async (_name, createTool) => {
      const { answers, baseUrl } = await serve(['a']);
      const { hooks, seen } = watch({ updatedOutput: 'hidden' });
      await run(createTool({ baseUrl }), hooks);
      expect(seen).toEqual([
        expect.objectContaining({
          hook_event_name: 'PostToolUse',
          runId: 'run',
          threadId: 'thread',
          agentId: 'agent',
          toolName: 'read_note',
          toolInput: { id: 'a' },
          toolOutput: 'note a',
          toolUseId: 'inner-0',
        }),
      ]);
      expect(answers).toEqual([
        expect.objectContaining({ is_error: false, result: 'hidden' }),
      ]);
    }
  );

  it('tells them about an error, which stays as it is', async () => {
    const { answers, baseUrl } = await serve(['missing']);
    const { hooks, seen } = watch({ updatedOutput: 'hidden' });
    await run(createProgrammaticToolCallingTool({ baseUrl }), hooks);
    expect(seen).toEqual([
      expect.objectContaining({
        hook_event_name: 'PostToolUseFailure',
        error: 'No such note',
      }),
    ]);
    expect(answers).toEqual([
      expect.objectContaining({
        is_error: true,
        error_message: 'No such note',
      }),
    ]);
  });

  it('tells other hooks about a call that a rule refused', async () => {
    const { answers, baseUrl } = await serve(['a']);
    const { hooks, seen } = watch();
    const refused: string[] = [];
    hooks.register('PermissionDenied', {
      hooks: [
        async ({ toolUseId, reason }) => {
          refused.push(`${toolUseId}: ${reason}`);
          return {};
        },
      ],
    });
    hooks.register('PreToolUse', {
      pattern: '^read_note$',
      hooks: [async () => ({ decision: 'deny', reason: 'No' })],
    });
    await run(createProgrammaticToolCallingTool({ baseUrl }), hooks);
    expect(seen).toEqual([]);
    expect(answers).toEqual([
      expect.objectContaining({ is_error: true, error_message: 'No' }),
    ]);
    expect(refused).toEqual(['inner-0: No']);
  });

  it('keeps the result when a hook fails', async () => {
    const { answers, baseUrl } = await serve(['a']);
    const hooks = new HookRegistry();
    hooks.register('PostToolUse', {
      pattern: '^read_note$',
      internal: true,
      hooks: [
        async () => {
          throw new Error('broken');
        },
      ],
    });
    await run(createProgrammaticToolCallingTool({ baseUrl }), hooks);
    expect(answers).toEqual([expect.objectContaining({ result: 'note a' })]);
  });

  it('gives the model each context they add once', async () => {
    const { baseUrl } = await serve(['a', 'b']);
    const { hooks } = watch({ additionalContext: 'Notes are private.' });
    const messages = await run(
      createProgrammaticToolCallingTool({ baseUrl }),
      hooks
    );
    expect(
      messages.filter(({ content }) => content === 'Notes are private.')
    ).toHaveLength(1);
  });

  it('runs them for the local bridge too', async () => {
    const { hooks, seen } = watch({ updatedOutput: 'hidden' });
    const messages = await run(
      createLocalBashProgrammaticToolCallingTool({
        cwd: process.cwd(),
      }) as ToolNodeTool,
      hooks,
      'read_note \'{"id":"a"}\''
    );
    expect(seen).toEqual([expect.objectContaining({ toolOutput: 'note a' })]);
    expect(String(messages[0].content)).toContain('hidden');
  });
});
