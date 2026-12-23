import { z } from 'zod';
import { existsSync } from 'fs';
import { execFileSync, spawn, spawnSync } from 'child_process';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import type { ToolMessage } from '@langchain/core/messages';
import type { ToolCall } from '@langchain/core/messages/tool';
import type * as t from '@/types';
import { Constants } from '@/common';
import { createCloudflareBashProgrammaticToolCallingTool } from '@/tools/cloudflare/CloudflareProgrammaticToolCalling';
import { executeCloudflareBash } from '@/tools/cloudflare/CloudflareSandboxExecutionEngine';
import { createCloudflareProgrammaticToolCallingTool } from '@/tools/cloudflare';
import {
  createLocalBashExecutionTool,
  createLocalProgrammaticToolCallingTool,
} from '@/tools/local';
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

const createSandbox = (): t.CloudflareSandboxRuntime =>
  ({
    exec: async (line: string) => {
      const { status, stdout, stderr } = spawnSync('bash', ['-c', line], {
        encoding: 'utf8',
      });
      return { exitCode: status ?? 1, stdout, stderr };
    },
  }) as unknown as t.CloudflareSandboxRuntime;

/** The path a command printed after a `|`. */
const readPath = (text: string): string =>
  /\|(\/tmp\/\S+)/.exec(text)?.[1] ?? '/';

/** Calls a tool, or `lookup` (which returns OUTPUT), through one ToolNode. */
const createRun = (
  shell: t.GenericTool
): ((name: string, args: ToolCall['args']) => Promise<string>) => {
  const lookup = tool(async () => OUTPUT, {
    name: 'lookup',
    schema: z.object({}),
  });
  const node = new ToolNode({
    tools: [lookup, shell],
    toolOutputReferences: { enabled: true },
  });
  return async (name, args) => {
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
    const shell = tool(
      async (input) =>
        execFileSync('bash', [
          '-c',
          (input as Record<string, string>)[key],
        ]).toString(),
      { name: toolName, schema: z.object({ [key]: z.string(), lang: z.string().optional() }) }
    );
    const run = createRun(shell as unknown as t.GenericTool);

    await run('lookup', {});

    expect(
      await run(toolName, { ...extra, [key]: 'cat \'{{tool0turn0}}\' "{{tool0turn0}}"' })
    ).toContain(OUTPUT + OUTPUT);
  });

  it.each([
    { engine: 'local', create: () => createLocalProgrammaticToolCallingTool() },
    {
      engine: 'Cloudflare',
      create: () =>
        createCloudflareProgrammaticToolCallingTool({
          sandbox: createSandbox(),
          workspaceRoot: '/',
        }),
    },
  ])('uses a file in run_tools_with_code with bash ($engine)', async ({ create }) => {
    const run = createRun(create());
    const name = Constants.PROGRAMMATIC_TOOL_CALLING;
    await run('lookup', {});

    expect(
      await run(name, { code: 'cat {{tool0turn0}}', tool_manifest: [] })
    ).toContain(OUTPUT);
  });

  it('inserts the output itself in run_tools_with_code with Python', async () => {
    const run = createRun(createLocalProgrammaticToolCallingTool());
    await run('lookup', {});

    const text = await run(Constants.PROGRAMMATIC_TOOL_CALLING, {
      lang: 'py',
      code: 'print(r\'\'\'{{tool0turn0}}\'\'\')',
      tool_manifest: [],
    });
    expect(text).toContain('"quoted" $(echo expanded)');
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
      expect(existsSync(readPath(text))).toBe(false);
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
    const result = await executeCloudflareBash(command, {
      sandbox: createSandbox(),
      workspaceRoot: '/',
    });

    expect(result.exitCode).toBe(3);
    expect(result.stdout).toContain(OUTPUT);
    expect(existsSync(readPath(result.stdout))).toBe(false);
  });

  it('removes the files after run_tools_with_bash in a remote sandbox', async () => {
    const bash = createCloudflareBashProgrammaticToolCallingTool({
      sandbox: createSandbox(),
      workspaceRoot: '/',
    });

    const text = String(
      await bash.invoke(
        resolveFor(Constants.BASH_PROGRAMMATIC_TOOL_CALLING, {
          code: 'cat {{tool0turn0}}; echo "|{{tool0turn0}}"',
        })
      )
    );

    expect(text).toContain(OUTPUT);
    expect(existsSync(readPath(text))).toBe(false);
  });

  it('writes the files where a configured launcher runs the command', async () => {
    const present: boolean[] = [];
    const launch = ((command, args, options) => {
      const path = /\/tmp\/\S+-[0-9a-f-]{36}\/tool0turn0/.exec(args.join(' '))?.[0];
      if (path != null) {
        present.push(existsSync(path));
      }
      return spawn(command, args, options);
    }) as t.LocalSpawn;
    const bash = createLocalBashExecutionTool({
      config: { readOnly: true, exec: { spawn: launch } },
    });

    const text = String(
      await bash.invoke(
        resolveFor(Constants.BASH_TOOL, {
          command: 'cat {{tool0turn0}}; echo "|{{tool0turn0}}"',
        })
      )
    );

    expect(text).toContain(OUTPUT);
    /** Nothing is on this machine before the launcher starts the command. */
    expect(present).not.toContain(true);
    expect(existsSync(readPath(text))).toBe(false);
  });

  it.each([
    { toolName: 'search', extra: {} },
    { toolName: Constants.EXECUTE_CODE, extra: { lang: 'py' } },
    /** Without a tool that defaults to bash, this is the Python engine. */
    { toolName: Constants.PROGRAMMATIC_TOOL_CALLING, extra: {} },
  ])('still inserts the output itself in $toolName', ({ toolName, extra }) => {
    expect(resolveFor(toolName, { ...extra, code: 'a {{tool0turn0}}' })).toEqual(
      { ...extra, code: `a ${OUTPUT}` }
    );
  });
});
