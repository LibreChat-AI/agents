import { z } from 'zod';
import { existsSync } from 'fs';
import { execFileSync, spawnSync } from 'child_process';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import type { ToolMessage } from '@langchain/core/messages';
import type { ToolCall } from '@langchain/core/messages/tool';
import type * as t from '@/types';
import { Constants } from '@/common';
import { executeCloudflareBash } from '@/tools/cloudflare/CloudflareSandboxExecutionEngine';
import { createLocalBashExecutionTool } from '@/tools/local';
import { isolateReferenceFiles } from '@/tools/shellReferences';
import { ToolNode } from '@/tools/ToolNode';
import { ToolOutputReferenceRegistry } from '@/tools/toolOutputReferences';

const OUTPUT = 'it\'s "quoted" $(echo expanded) `date`\nEOF\necho extra\n{{tool9turn9}} ü';

const resolveFor = <T>(toolName: string, args: T): T => {
  const registry = new ToolOutputReferenceRegistry();
  registry.set('run', 'tool0turn0', OUTPUT);
  const { resolved, unresolved } = registry.resolve('run', args, {
    call: { name: toolName, id: 'call_1' },
  });
  expect(unresolved).toEqual([]);
  return resolved;
};

describe('tool output references in shell tools', () => {
  it.each([
    { toolName: Constants.BASH_TOOL, key: 'command', extra: {} },
    {
      toolName: Constants.BASH_PROGRAMMATIC_TOOL_CALLING,
      key: 'code',
      extra: {},
    },
    {
      toolName: Constants.EXECUTE_CODE,
      key: 'code',
      extra: { lang: 'bash' },
    },
  ])('reads the exact output from a file ($toolName)', async (variant) => {
    const { toolName, key, extra } = variant;
    const lookup = tool(async () => OUTPUT, {
      name: 'lookup',
      schema: z.object({}),
    });
    const shell = tool(
      async (input) =>
        execFileSync('bash', [
          '-c',
          (input as Record<string, string>)[key],
        ]).toString(),
      { name: toolName, schema: z.object({ [key]: z.string(), lang: z.string().optional() }) }
    );
    const node = new ToolNode({
      tools: [lookup, shell],
      toolOutputReferences: { enabled: true },
    });
    const run = async (name: string, args: ToolCall['args']): Promise<string> => {
      const { messages } = (await node.invoke(
        {
          messages: [
            new AIMessage({ content: '', tool_calls: [{ id: name, name, args }] }),
          ],
        },
        { configurable: { run_id: 'run' } }
      )) as { messages: ToolMessage[] };
      return String(messages[0].content);
    };

    await run('lookup', {});

    expect(
      await run(toolName, { ...extra, [key]: 'cat \'{{tool0turn0}}\' "{{tool0turn0}}"' })
    ).toContain(OUTPUT + OUTPUT);
  });

  it('keeps identical local calls that overlap apart and removes their files', async () => {
    const resolved = resolveFor(Constants.BASH_TOOL, {
      command: 'sleep "$2"; cat "$1" && echo "|$1"',
      args: ['{{tool0turn0}}'],
    });
    /** A hook repeats the reference in the command it was given. */
    const input = resolveFor(Constants.BASH_TOOL, {
      ...resolved,
      command: `${resolved.command}; cat {{tool0turn0}}`,
    });
    const bash = createLocalBashExecutionTool({ config: { readOnly: true } });

    const texts = await Promise.all(
      ['0', '0.3'].map(async (delay) =>
        String(await bash.invoke({ ...input, args: [...input.args, delay] }))
      )
    );

    for (const text of texts) {
      expect(text).toContain(OUTPUT);
      expect(existsSync(/\|(\/tmp\/\S+)/.exec(text)?.[1] ?? '/')).toBe(false);
    }
  });

  it('leaves paths of other files inside an output unchanged', () => {
    const registry = new ToolOutputReferenceRegistry();
    registry.set('run', 'tool0turn0', 'first');
    const resolve = (command: string): { command: string } =>
      registry.resolve('run', { command }, {
        call: { name: Constants.BASH_TOOL, id: 'call_1' },
      }).resolved;
    const path = resolve('{{tool0turn0}}').command.split('\n').at(-1) ?? '';
    registry.set('run', 'tool1turn0', path);

    const { script } = isolateReferenceFiles(
      resolve('cat {{tool0turn0}} {{tool1turn0}}').command,
      []
    );

    expect(script.split('\n')).toContain(path);
  });

  it('removes the files from a remote sandbox after a failed command', async () => {
    const { command } = resolveFor(Constants.BASH_TOOL, {
      command: 'cat {{tool0turn0}}; echo "|{{tool0turn0}}"; exit 3',
    });
    const sandbox = {
      exec: async (line: string) => {
        const { status, stdout, stderr } = spawnSync('bash', ['-c', line], {
          encoding: 'utf8',
        });
        return { exitCode: status ?? 1, stdout, stderr };
      },
    } as unknown as t.CloudflareSandboxRuntime;

    const result = await executeCloudflareBash(command, {
      sandbox,
      workspaceRoot: '/',
    });

    expect(result.exitCode).toBe(3);
    expect(result.stdout).toContain(OUTPUT);
    expect(existsSync(/\|(\/tmp\/\S+)/.exec(result.stdout)?.[1] ?? '/')).toBe(
      false
    );
  });

  it.each([
    { toolName: 'search', extra: {} },
    { toolName: Constants.EXECUTE_CODE, extra: { lang: 'py' } },
  ])('still inserts the output itself in $toolName', ({ toolName, extra }) => {
    expect(resolveFor(toolName, { ...extra, code: 'a {{tool0turn0}}' })).toEqual(
      { ...extra, code: `a ${OUTPUT}` }
    );
  });
});
