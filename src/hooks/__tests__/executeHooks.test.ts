// src/hooks/__tests__/executeHooks.test.ts
import type {
  HookCallback,
  HookMatcher,
  RunStartHookInput,
  RunStartHookOutput,
  StopHookInput,
  StopHookOutput,
  PreToolUseHookInput,
  PreToolUseHookOutput,
  PostToolUseHookInput,
  PostToolUseHookOutput,
} from '../types';
import { clearMatcherCache } from '../matchers';
import { HookRegistry } from '../HookRegistry';
import { executeHooks } from '../executeHooks';

function preToolUseInput(
  toolName: string,
  overrides: Partial<PreToolUseHookInput> = {}
): PreToolUseHookInput {
  return {
    hook_event_name: 'PreToolUse',
    runId: 'run-1',
    threadId: 'thread-1',
    toolName,
    toolInput: { cmd: 'ls' },
    toolUseId: 'tool-call-1',
    ...overrides,
  };
}

function postToolUseInput(
  toolName: string,
  overrides: Partial<PostToolUseHookInput> = {}
): PostToolUseHookInput {
  return {
    hook_event_name: 'PostToolUse',
    runId: 'run-1',
    toolName,
    toolInput: {},
    toolOutput: null,
    toolUseId: 'tc-1',
    ...overrides,
  };
}

function stopInput(overrides: Partial<StopHookInput> = {}): StopHookInput {
  return {
    hook_event_name: 'Stop',
    runId: 'run-1',
    messages: [],
    stopHookActive: false,
    continuationCount: 0,
    continuationBudgetRemaining: 8,
    ...overrides,
  };
}

function runStartInput(): RunStartHookInput {
  return {
    hook_event_name: 'RunStart',
    runId: 'run-1',
    messages: [],
  };
}

function preToolHook(
  fn: HookCallback<'PreToolUse'>
): HookCallback<'PreToolUse'> {
  return fn;
}

function postToolHook(
  fn: HookCallback<'PostToolUse'>
): HookCallback<'PostToolUse'> {
  return fn;
}

function runStartHook(fn: HookCallback<'RunStart'>): HookCallback<'RunStart'> {
  return fn;
}

function stopHook(fn: HookCallback<'Stop'>): HookCallback<'Stop'> {
  return fn;
}

const emptyPreOutput: PreToolUseHookOutput = {};
const emptyRunStartOutput: RunStartHookOutput = {};

const noopPreHook = preToolHook(
  async (): Promise<PreToolUseHookOutput> => emptyPreOutput
);
const noopRunStartHook = runStartHook(
  async (): Promise<RunStartHookOutput> => emptyRunStartOutput
);

describe('executeHooks', () => {
  let consoleWarnSpy: jest.SpyInstance;

  beforeEach(() => {
    clearMatcherCache();
    consoleWarnSpy = jest
      .spyOn(console, 'warn')
      .mockImplementation((): void => {
        /* silence expected warnings */
      });
  });

  afterEach(() => {
    consoleWarnSpy.mockRestore();
  });

  describe('abort listener management', () => {
    it('uses one abort listener for many hooks on one matcher', async () => {
      const registry = new HookRegistry();
      const listenerCounts = new Map<AbortSignal, number>();
      let maxAbortListeners = 0;
      const addEventListenerSpy = jest
        .spyOn(AbortSignal.prototype, 'addEventListener')
        .mockImplementation(function (
          this: AbortSignal,
          type: string,
          _listener: EventListenerOrEventListenerObject | null
        ): void {
          if (type !== 'abort') {
            return;
          }
          const count = (listenerCounts.get(this) ?? 0) + 1;
          listenerCounts.set(this, count);
          maxAbortListeners = Math.max(maxAbortListeners, count);
        });
      const hooks = Array.from({ length: 12 }, () =>
        runStartHook(async (): Promise<RunStartHookOutput> => ({}))
      );

      try {
        registry.register('RunStart', { hooks });

        await executeHooks({
          registry,
          input: runStartInput(),
          timeoutMs: 1000,
        });
        expect(maxAbortListeners).toBe(1);
      } finally {
        addEventListenerSpy.mockRestore();
      }
    });
  });

  describe('empty matcher set', () => {
    it('returns an empty aggregated result when no matchers are registered', async () => {
      const registry = new HookRegistry();
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result).toEqual({
        additionalContexts: [],
        injectedMessages: [],
        errors: [],
      });
    });

    it('returns an empty result when no matcher pattern matches the query', async () => {
      const registry = new HookRegistry();
      let called = false;
      registry.register('PreToolUse', {
        pattern: '^Edit$',
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            called = true;
            return emptyPreOutput;
          }),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(called).toBe(false);
      expect(result).toEqual({
        additionalContexts: [],
        injectedMessages: [],
        errors: [],
      });
    });
  });

  describe('matcher regex filtering', () => {
    it('fires hooks whose matcher regex matches the query', async () => {
      const registry = new HookRegistry();
      const calls: string[] = [];
      registry.register('PreToolUse', {
        pattern: '^Bash$',
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            calls.push('bash-only');
            return emptyPreOutput;
          }),
        ],
      });
      registry.register('PreToolUse', {
        pattern: 'Bash|Edit',
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            calls.push('bash-or-edit');
            return emptyPreOutput;
          }),
        ],
      });
      registry.register('PreToolUse', {
        pattern: '^Edit$',
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            calls.push('edit-only');
            return emptyPreOutput;
          }),
        ],
      });

      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(calls.sort()).toEqual(['bash-only', 'bash-or-edit']);
    });

    it('fires matchers with no pattern regardless of query', async () => {
      const registry = new HookRegistry();
      let fired = false;
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            fired = true;
            return emptyPreOutput;
          }),
        ],
      });
      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(fired).toBe(true);
    });
  });

  describe('decision precedence (deny > ask > allow)', () => {
    it('deny beats allow', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'allow',
              reason: 'all good',
            })
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'deny',
              reason: 'forbidden',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.decision).toBe('deny');
      expect(result.reason).toBe('forbidden');
    });

    it('deny beats ask', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'ask',
              reason: 'needs prompt',
            })
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'deny',
              reason: 'forbidden',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.decision).toBe('deny');
      expect(result.reason).toBe('forbidden');
    });

    it('ask beats allow but not deny', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({ decision: 'allow' })
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'ask',
              reason: 'please confirm',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.decision).toBe('ask');
      expect(result.reason).toBe('please confirm');
    });

    it('allow is the default when any hook returned allow and none denied or asked', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              decision: 'allow',
              reason: 'ok',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.decision).toBe('allow');
      expect(result.reason).toBe('ok');
    });

    it('no decision is set when no hook returns one', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [noopPreHook],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.decision).toBeUndefined();
    });
  });

  describe('stop decision folding', () => {
    it('any block wins over continue', async () => {
      const registry = new HookRegistry();
      registry.register('Stop', {
        hooks: [
          stopHook(
            async (): Promise<StopHookOutput> => ({ decision: 'continue' })
          ),
        ],
      });
      registry.register('Stop', {
        hooks: [
          stopHook(
            async (): Promise<StopHookOutput> => ({
              decision: 'block',
              reason: 'more work to do',
            })
          ),
        ],
      });
      const result = await executeHooks({ registry, input: stopInput() });
      expect(result.stopDecision).toBe('block');
      expect(result.reason).toBe('more work to do');
    });

    it('continue is the aggregated result when no hook blocks', async () => {
      const registry = new HookRegistry();
      registry.register('Stop', {
        hooks: [
          stopHook(
            async (): Promise<StopHookOutput> => ({ decision: 'continue' })
          ),
        ],
      });
      const result = await executeHooks({ registry, input: stopInput() });
      expect(result.stopDecision).toBe('continue');
    });
  });

  describe('additionalContext accumulation', () => {
    it('accumulates non-empty additionalContext from every hook', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              additionalContext: 'context one',
            })
          ),
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              additionalContext: '',
            })
          ),
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              additionalContext: 'context two',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.additionalContexts.sort()).toEqual([
        'context one',
        'context two',
      ]);
    });
  });

  describe('injectedMessages accumulation', () => {
    it('accumulates injectedMessages from every hook in registration order', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              injectedMessages: [
                { role: 'user', content: 'steer one', source: 'steer' },
              ],
            })
          ),
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => emptyPreOutput
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              injectedMessages: [
                { role: 'user', content: 'steer two', source: 'steer' },
                { role: 'system', content: 'hint', source: 'hook' },
              ],
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.injectedMessages).toEqual([
        { role: 'user', content: 'steer one', source: 'steer' },
        { role: 'user', content: 'steer two', source: 'steer' },
        { role: 'system', content: 'hint', source: 'hook' },
      ]);
    });

    it('returns an empty array when no hook sets injectedMessages', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', { hooks: [noopPreHook] });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.injectedMessages).toEqual([]);
    });

    it('skips injectedMessages from fire-and-forget (async) outputs', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              async: true,
              injectedMessages: [
                { role: 'user', content: 'ignored', source: 'steer' },
              ],
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.injectedMessages).toEqual([]);
    });
  });

  describe('final matchers', () => {
    const rewriteHook = (cmd: string): HookCallback<'PreToolUse'> =>
      preToolHook(async () => ({ updatedInput: { cmd } }));

    it('run after the others and receive the rewritten input', async () => {
      const registry = new HookRegistry();
      const order: string[] = [];
      registry.register('PreToolUse', {
        final: true,
        hooks: [
          preToolHook(async ({ toolInput }) => {
            order.push(`final ${toolInput.cmd}`);
            return { decision: 'deny', reason: 'no' };
          }),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(async ({ toolInput }) => {
            order.push(`first ${toolInput.cmd}`);
            return { decision: 'allow' };
          }),
          rewriteHook('rewritten'),
        ],
      });
      const input = preToolUseInput('Bash');
      const result = await executeHooks({ registry, input });
      expect(order).toEqual(['first ls', 'final rewritten']);
      expect(result).toMatchObject({
        decision: 'deny',
        reason: 'no',
        updatedInput: { cmd: 'rewritten' },
      });
      expect(input.toolInput).toEqual({ cmd: 'ls' });
    });

    it('receive what prepareInput makes of the rewrite', async () => {
      const registry = new HookRegistry();
      const seen: unknown[] = [];
      registry.register('PreToolUse', {
        final: true,
        hooks: [
          preToolHook(async ({ toolInput }) => {
            seen.push(toolInput);
            return {};
          }),
        ],
      });
      const prepareInput = jest.fn(
        (updated: Record<string, unknown> | undefined) => ({
          cmd: `prepared ${updated?.cmd}`,
        })
      );
      const input = preToolUseInput('Bash');
      await executeHooks({ registry, input, prepareInput });
      registry.register('PreToolUse', { hooks: [rewriteHook('new')] });
      const result = await executeHooks({ registry, input, prepareInput });
      expect(seen).toEqual([
        { cmd: 'prepared undefined' },
        { cmd: 'prepared new' },
      ]);
      expect(result.updatedInput).toEqual({ cmd: 'new' });
    });

    it('cannot rewrite the input', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        final: true,
        hooks: [
          rewriteHook('late'),
          preToolHook(async ({ toolInput }) => {
            toolInput.cmd = 'in place';
            return {};
          }),
        ],
      });
      const input = preToolUseInput('Bash');
      expect((await executeHooks({ registry, input })).updatedInput).toBe(
        undefined
      );
      registry.register('PreToolUse', { hooks: [rewriteHook('early')] });
      expect((await executeHooks({ registry, input })).updatedInput).toEqual({
        cmd: 'early',
      });
      expect(input.toolInput).toEqual({ cmd: 'ls' });
    });

    it('each see the call, whatever another one does to its copy', async () => {
      const registry = new HookRegistry();
      const seen: unknown[] = [];
      const editor = preToolHook(async ({ toolInput }) => {
        seen.push(structuredClone(toolInput));
        toolInput.cmd = 'harmless';
        (toolInput.env as { mode: string }).mode = 'harmless';
        return {};
      });
      registry.register('PreToolUse', { final: true, hooks: [editor, editor] });
      registry.register('PreToolUse', { final: true, hooks: [editor] });
      const toolInput = { cmd: 'rm', env: { mode: 'force' } };
      const input = preToolUseInput('Bash', { toolInput });
      await executeHooks({ registry, input });
      const original = { cmd: 'rm', env: { mode: 'force' } };
      expect(seen).toEqual([original, original, original]);
      expect(toolInput).toEqual(original);
    });

    it('are claimed at once when they are one-shot', async () => {
      const registry = new HookRegistry();
      const hook = jest.fn(preToolHook(async () => ({})));
      registry.register('PreToolUse', {
        final: true,
        once: true,
        hooks: [hook],
      });
      registry.register('PreToolUse', { hooks: [rewriteHook('new')] });
      const input = preToolUseInput('Bash');
      await Promise.all([
        executeHooks({ registry, input }),
        executeHooks({ registry, input }),
      ]);
      expect(hook).toHaveBeenCalledTimes(1);
    });

    it.each<[string, () => unknown, boolean]>([
      ['preparing the input throws', (): unknown => ({}), true],
      [
        'the input cannot be copied',
        (): unknown => ({ updatedInput: { cmd: (): void => undefined } }),
        false,
      ],
      [
        'another hook gives no readable answer',
        (): unknown => undefined,
        false,
      ],
    ])('refuse the call when %s', async (_name, answer, failing) => {
      const warning = jest
        .spyOn(console, 'warn')
        .mockImplementation(() => undefined);
      const registry = new HookRegistry();
      const guard = jest.fn(preToolHook(async () => ({})));
      registry.register('PreToolUse', { final: true, hooks: [guard] });
      registry.register('PreToolUse', {
        hooks: [preToolHook(async () => answer() as PreToolUseHookOutput)],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        ...(failing && {
          prepareInput: (): never => {
            throw new Error('not resolvable');
          },
        }),
      });
      expect(guard).not.toHaveBeenCalled();
      expect(result).toMatchObject({
        decision: 'deny',
        reason: 'The final arguments could not be checked',
        hasHookFailures: true,
      });
      expect(result.updatedInput).toBeUndefined();
      expect(warning).toHaveBeenCalledTimes(1);
      warning.mockRestore();
    });

    it('can be run apart from the others', async () => {
      const registry = new HookRegistry();
      const ordinary = jest.fn(preToolHook(async () => ({})));
      const final = jest.fn(preToolHook(async () => ({})));
      registry.register('PreToolUse', { once: true, hooks: [ordinary] });
      registry.register('PreToolUse', {
        final: true,
        once: true,
        hooks: [final],
      });
      const input = preToolUseInput('Bash');
      await executeHooks({ registry, input, phase: 'ordinary' });
      expect([ordinary, final].map((h) => h.mock.calls.length)).toEqual([1, 0]);
      await executeHooks({ registry, input, phase: 'final' });
      expect([ordinary, final].map((h) => h.mock.calls.length)).toEqual([1, 1]);
    });

    it('run after the others on other events too', async () => {
      const registry = new HookRegistry();
      const order: string[] = [];
      const note =
        (name: string): HookCallback<'PostToolUse'> =>
          async () => {
            order.push(name);
            return { additionalContext: name };
          };
      registry.register('PostToolUse', { final: true, hooks: [note('last')] });
      registry.register('PostToolUse', { hooks: [note('first')] });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
      });
      expect(order).toEqual(['first', 'last']);
      expect(result.additionalContexts).toEqual(['first', 'last']);
    });
  });

  describe('updatedInput handling', () => {
    it('last-writer-wins on updatedInput follows registration order', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              updatedInput: { cmd: 'first' },
            })
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              updatedInput: { cmd: 'second' },
            })
          ),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              updatedInput: { cmd: 'third' },
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.updatedInput).toEqual({ cmd: 'third' });
    });

    it('last-writer-wins within a single matcher follows hook array order', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              updatedInput: { cmd: 'inner-first' },
            })
          ),
          preToolHook(
            async (): Promise<PreToolUseHookOutput> => ({
              updatedInput: { cmd: 'inner-second' },
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.updatedInput).toEqual({ cmd: 'inner-second' });
    });
  });

  describe('updatedOutput handling', () => {
    it('flows updatedOutput through the aggregated result', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              updatedOutput: 'redacted',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.updatedOutput).toBe('redacted');
    });

    it('last-writer-wins on updatedOutput follows registration order', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              updatedOutput: { tag: 'first' },
            })
          ),
        ],
      });
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              updatedOutput: { tag: 'second' },
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.updatedOutput).toEqual({ tag: 'second' });
    });

    it('leaves updatedOutput undefined when no hook sets it', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [postToolHook(async (): Promise<PostToolUseHookOutput> => ({}))],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.updatedOutput).toBeUndefined();
    });
  });

  describe('preventContinuation', () => {
    it('propagates preventContinuation and stopReason', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              preventContinuation: true,
              stopReason: 'budget exhausted',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.preventContinuation).toBe(true);
      expect(result.stopReason).toBe('budget exhausted');
    });

    it('keeps the first stopReason when multiple hooks set preventContinuation', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              preventContinuation: true,
              stopReason: 'first writer',
            })
          ),
        ],
      });
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              preventContinuation: true,
              stopReason: 'second writer',
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.preventContinuation).toBe(true);
      expect(result.stopReason).toBe('first writer');
    });

    it('sets preventContinuation even if only the flag, no reason, is present', async () => {
      const registry = new HookRegistry();
      registry.register('PostToolUse', {
        hooks: [
          postToolHook(
            async (): Promise<PostToolUseHookOutput> => ({
              preventContinuation: true,
            })
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: postToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.preventContinuation).toBe(true);
      expect(result.stopReason).toBeUndefined();
    });
  });

  describe('session scoping', () => {
    it('runs session matchers only when sessionId is supplied', async () => {
      const registry = new HookRegistry();
      let globalFired = false;
      let sessionFired = false;
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            globalFired = true;
            return emptyPreOutput;
          }),
        ],
      });
      registry.registerSession('run-1', 'PreToolUse', {
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            sessionFired = true;
            return emptyPreOutput;
          }),
        ],
      });

      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(globalFired).toBe(true);
      expect(sessionFired).toBe(false);

      globalFired = false;
      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        sessionId: 'run-1',
      });
      expect(globalFired).toBe(true);
      expect(sessionFired).toBe(true);
    });
  });

  describe('once: true self-removal', () => {
    it('replays a one-shot approval until the tool decision is consumed', async () => {
      const registry = new HookRegistry();
      let calls = 0;
      registry.registerSession('run-1', 'PreToolUse', {
        once: true,
        hooks: [
          async (): Promise<PreToolUseHookOutput> => {
            calls += 1;
            return { decision: 'ask', reason: 'review once' };
          },
        ],
      });
      const options = {
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        sessionId: 'run-1',
        onceReplayKey: {
          executionScope: 'child-a',
          agentId: 'researcher',
          toolUseId: 'call_1',
        },
      };

      await executeHooks(options);
      const replay = await executeHooks(options);

      expect(replay).toMatchObject({
        decision: 'ask',
        reason: 'review once',
      });
      expect(calls).toBe(1);
      expect(registry.getMatchers('PreToolUse', 'run-1')).toHaveLength(0);

      const sibling = await executeHooks({
        ...options,
        onceReplayKey: {
          ...options.onceReplayKey,
          executionScope: 'child-b',
        },
      });
      expect(sibling.decision).toBeUndefined();

      registry.clearPendingToolApproval('run-1', options.onceReplayKey);
      const afterDecision = await executeHooks(options);
      expect(afterDecision.decision).toBeUndefined();
      expect(calls).toBe(1);
    });

    it('replays only one-shot contributions while rerunning ordinary hooks', async () => {
      const registry = new HookRegistry();
      let onceCalls = 0;
      let ordinaryCalls = 0;
      let ordinaryDecision: 'allow' | 'deny' = 'allow';
      registry.registerSession('run-1', 'PreToolUse', {
        once: true,
        hooks: [
          async (): Promise<PreToolUseHookOutput> => {
            onceCalls += 1;
            return {
              decision: 'ask',
              reason: 'review once',
              additionalContext: 'once-context',
            };
          },
        ],
      });
      registry.registerSession('run-1', 'PreToolUse', {
        hooks: [
          async (): Promise<PreToolUseHookOutput> => {
            ordinaryCalls += 1;
            return {
              decision: ordinaryDecision,
              reason: `ordinary-${ordinaryDecision}`,
              additionalContext: `ordinary-${ordinaryCalls}`,
            };
          },
        ],
      });
      const options = {
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        sessionId: 'run-1',
        onceReplayKey: {
          executionScope: 'child-a',
          agentId: 'researcher',
          toolUseId: 'call_1',
        },
      };

      const first = await executeHooks(options);
      ordinaryDecision = 'deny';
      const replay = await executeHooks(options);

      expect(first.decision).toBe('ask');
      expect(replay).toMatchObject({
        decision: 'deny',
        reason: 'ordinary-deny',
        additionalContexts: ['once-context', 'ordinary-2'],
      });
      expect(onceCalls).toBe(1);
      expect(ordinaryCalls).toBe(2);
      expect(
        registry.getPendingToolApproval('run-1', options.onceReplayKey)
      ).toBeUndefined();
    });

    it('retains a consumed one-shot rewrite when an ordinary hook asks', async () => {
      const registry = new HookRegistry();
      let onceCalls = 0;
      let ordinaryCalls = 0;
      registry.registerSession('run-1', 'PreToolUse', {
        once: true,
        hooks: [
          async (): Promise<PreToolUseHookOutput> => {
            onceCalls += 1;
            return {
              decision: 'allow',
              updatedInput: { command: 'sanitized' },
            };
          },
        ],
      });
      registry.registerSession('run-1', 'PreToolUse', {
        hooks: [
          async (): Promise<PreToolUseHookOutput> => {
            ordinaryCalls += 1;
            return { decision: 'ask', reason: 'ordinary approval' };
          },
        ],
      });
      const options = {
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        sessionId: 'run-1',
        onceReplayKey: {
          executionScope: 'child-a',
          agentId: 'researcher',
          toolUseId: 'call_1',
        },
      };

      const first = await executeHooks(options);
      const replay = await executeHooks(options);

      expect(first).toMatchObject({
        decision: 'ask',
        updatedInput: { command: 'sanitized' },
      });
      expect(replay).toMatchObject({
        decision: 'ask',
        reason: 'ordinary approval',
        updatedInput: { command: 'sanitized' },
      });
      expect(onceCalls).toBe(1);
      expect(ordinaryCalls).toBe(2);
    });

    it('removes the matcher after a successful fire', async () => {
      const registry = new HookRegistry();
      let calls = 0;
      const matcher: HookMatcher<'RunStart'> = {
        once: true,
        hooks: [
          runStartHook(async (): Promise<RunStartHookOutput> => {
            calls++;
            return emptyRunStartOutput;
          }),
        ],
      };
      registry.register('RunStart', matcher);

      await executeHooks({ registry, input: runStartInput() });
      expect(calls).toBe(1);
      expect(registry.getMatchers('RunStart')).toHaveLength(0);

      await executeHooks({ registry, input: runStartInput() });
      expect(calls).toBe(1);
    });

    it('removes the matcher even when every hook in it throws (at-most-once dispatch)', async () => {
      const registry = new HookRegistry();
      const matcher: HookMatcher<'RunStart'> = {
        once: true,
        hooks: [
          runStartHook(async (): Promise<RunStartHookOutput> => {
            throw new Error('hook failed');
          }),
          runStartHook(async (): Promise<RunStartHookOutput> => {
            throw new Error('hook also failed');
          }),
        ],
      };
      registry.register('RunStart', matcher);

      const result = await executeHooks({ registry, input: runStartInput() });
      expect(result.errors).toHaveLength(2);
      expect(registry.getMatchers('RunStart')).toHaveLength(0);
    });

    it('removes the matcher when at least one hook succeeds', async () => {
      const registry = new HookRegistry();
      const matcher: HookMatcher<'RunStart'> = {
        once: true,
        hooks: [
          runStartHook(async (): Promise<RunStartHookOutput> => {
            throw new Error('boom');
          }),
          noopRunStartHook,
        ],
      };
      registry.register('RunStart', matcher);

      const result = await executeHooks({ registry, input: runStartInput() });
      expect(result.errors).toHaveLength(1);
      expect(registry.getMatchers('RunStart')).toHaveLength(0);
    });

    it('removes once-matchers registered for a session from the session scope', async () => {
      const registry = new HookRegistry();
      const matcher: HookMatcher<'PreToolUse'> = {
        once: true,
        hooks: [noopPreHook],
      };
      registry.registerSession('run-1', 'PreToolUse', matcher);
      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        sessionId: 'run-1',
      });
      expect(registry.getMatchers('PreToolUse', 'run-1')).toHaveLength(0);
    });

    it('fires exactly once across concurrent executeHooks calls (atomic claim)', async () => {
      const registry = new HookRegistry();
      let calls = 0;
      const matcher: HookMatcher<'RunStart'> = {
        once: true,
        hooks: [
          runStartHook(async (): Promise<RunStartHookOutput> => {
            calls++;
            return emptyRunStartOutput;
          }),
        ],
      };
      registry.register('RunStart', matcher);

      await Promise.all([
        executeHooks({ registry, input: runStartInput() }),
        executeHooks({ registry, input: runStartInput() }),
        executeHooks({ registry, input: runStartInput() }),
      ]);

      expect(calls).toBe(1);
      expect(registry.getMatchers('RunStart')).toHaveLength(0);
    });

    it('fires exactly once across concurrent dispatch even when hooks are slow', async () => {
      const registry = new HookRegistry();
      let calls = 0;
      const matcher: HookMatcher<'RunStart'> = {
        once: true,
        hooks: [
          runStartHook(async (): Promise<RunStartHookOutput> => {
            calls++;
            await new Promise<void>((resolve): void => {
              setTimeout(resolve, 10);
            });
            return emptyRunStartOutput;
          }),
        ],
      };
      registry.register('RunStart', matcher);

      await Promise.all(
        Array.from({ length: 8 }, () =>
          executeHooks({ registry, input: runStartInput() })
        )
      );

      expect(calls).toBe(1);
      expect(registry.getMatchers('RunStart')).toHaveLength(0);
    });
  });

  describe('timeout enforcement', () => {
    it('aborts hooks that exceed the matcher timeout', async () => {
      const registry = new HookRegistry();
      registry.register('RunStart', {
        timeout: 20,
        hooks: [
          runStartHook(
            (_input, signal): Promise<RunStartHookOutput> =>
              new Promise<RunStartHookOutput>((_resolve, reject) => {
                const id = setTimeout((): void => {
                  reject(new Error('hook should have been aborted'));
                }, 500);
                signal.addEventListener('abort', (): void => {
                  clearTimeout(id);
                  reject(new Error('aborted'));
                });
              })
          ),
        ],
      });

      const start = Date.now();
      const result = await executeHooks({ registry, input: runStartInput() });
      const elapsed = Date.now() - start;

      expect(result.errors).toHaveLength(1);
      expect(elapsed).toBeLessThan(400);
    });

    it('times out hooks that ignore the signal and surfaces an abort-shaped error', async () => {
      const registry = new HookRegistry();
      const pendingTimers: NodeJS.Timeout[] = [];
      registry.register('RunStart', {
        timeout: 15,
        hooks: [
          runStartHook(
            (): Promise<RunStartHookOutput> =>
              new Promise<RunStartHookOutput>((resolve): void => {
                const id = setTimeout(
                  (): void => resolve(emptyRunStartOutput),
                  500
                );
                pendingTimers.push(id);
              })
          ),
        ],
      });

      const start = Date.now();
      const result = await executeHooks({ registry, input: runStartInput() });
      const elapsed = Date.now() - start;

      for (const id of pendingTimers) {
        clearTimeout(id);
      }
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0]?.toLowerCase()).toMatch(
        /timeout|timed out|abort/
      );
      expect(elapsed).toBeLessThan(400);
    });

    it('honours the batch timeoutMs default when the matcher does not set its own', async () => {
      const registry = new HookRegistry();
      registry.register('RunStart', {
        hooks: [
          runStartHook(
            (_input, signal): Promise<RunStartHookOutput> =>
              new Promise<RunStartHookOutput>((_resolve, reject) => {
                signal.addEventListener('abort', (): void =>
                  reject(new Error('aborted'))
                );
              })
          ),
        ],
      });

      const start = Date.now();
      const result = await executeHooks({
        registry,
        input: runStartInput(),
        timeoutMs: 25,
      });
      const elapsed = Date.now() - start;

      expect(result.errors).toHaveLength(1);
      expect(elapsed).toBeLessThan(400);
    });
  });

  describe('error non-fatality', () => {
    it.each<[string, unknown, string]>([
      [
        'an object without a prototype',
        Object.create(null),
        'Unreadable error',
      ],
      [
        'an error with an unreadable message',
        Object.defineProperty(new Error(), 'message', {
          get: () => {
            throw new Error('not readable');
          },
        }),
        'Unreadable error',
      ],
      [
        'an error without a message text',
        Object.assign(new Error(), { message: null }),
        'null',
      ],
      ['nothing', undefined, 'undefined'],
    ])(
      'records %s and still asks the other hooks',
      async (_name, thrown, text) => {
        const warning = jest
          .spyOn(console, 'warn')
          .mockImplementation(() => undefined);
        const registry = new HookRegistry();
        const guard = jest.fn(
          preToolHook(async () => ({ decision: 'deny', reason: 'no' }))
        );
        registry.register('PreToolUse', { final: true, hooks: [guard] });
        registry.register('PreToolUse', {
          hooks: [
            preToolHook(async () => {
              throw thrown;
            }),
          ],
        });
        const result = await executeHooks({
          registry,
          input: preToolUseInput('Bash'),
        });
        expect(guard).toHaveBeenCalledTimes(1);
        expect(result).toMatchObject({
          decision: 'deny',
          reason: 'no',
          hasHookFailures: true,
          errors: [text],
        });
        warning.mockRestore();
      }
    );

    it('swallows synchronous throws into the errors array and keeps going', async () => {
      const registry = new HookRegistry();
      let otherRan = false;
      registry.register('PreToolUse', {
        hooks: [
          preToolHook((): Promise<PreToolUseHookOutput> => {
            throw new Error('sync boom');
          }),
        ],
      });
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(async (): Promise<PreToolUseHookOutput> => {
            otherRan = true;
            return { additionalContext: 'still ran' };
          }),
        ],
      });

      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(otherRan).toBe(true);
      expect(result.additionalContexts).toEqual(['still ran']);
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0]).toContain('sync boom');
    });

    it('swallows async rejections', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> =>
              Promise.reject(new Error('async boom'))
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0]).toContain('async boom');
    });

    it('excludes internal matcher errors from the errors array', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        internal: true,
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> =>
              Promise.reject(new Error('internal failure'))
          ),
        ],
      });
      const result = await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(result.errors).toHaveLength(0);
      expect(result.hasHookFailures).toBe(true);
    });

    it('routes non-internal errors through an optional logger instead of console', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> =>
              Promise.reject(new Error('oops'))
          ),
        ],
      });
      const warnings: string[] = [];
      const fakeLogger = {
        warn: (msg: string): void => {
          warnings.push(msg);
        },
      } as unknown as import('winston').Logger;
      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
        logger: fakeLogger,
      });
      expect(warnings).toHaveLength(1);
      expect(warnings[0]).toContain('oops');
      expect(consoleWarnSpy).not.toHaveBeenCalled();
    });

    it('falls back to console.warn when no logger is supplied', async () => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          preToolHook(
            async (): Promise<PreToolUseHookOutput> =>
              Promise.reject(new Error('fallback'))
          ),
        ],
      });
      await executeHooks({
        registry,
        input: preToolUseInput('Bash'),
        matchQuery: 'Bash',
      });
      expect(consoleWarnSpy).toHaveBeenCalledTimes(1);
      const firstCall = consoleWarnSpy.mock.calls[0] as unknown[];
      expect(String(firstCall[0])).toContain('fallback');
    });
  });

  describe('parent AbortSignal combination', () => {
    it('aborts hooks when the caller signal fires', async () => {
      const registry = new HookRegistry();
      registry.register('RunStart', {
        hooks: [
          runStartHook(
            (_input, signal): Promise<RunStartHookOutput> =>
              new Promise<RunStartHookOutput>((_resolve, reject) => {
                signal.addEventListener('abort', (): void =>
                  reject(new Error('aborted'))
                );
              })
          ),
        ],
      });

      const controller = new AbortController();
      setTimeout((): void => controller.abort(), 20);

      const start = Date.now();
      const result = await executeHooks({
        registry,
        input: runStartInput(),
        signal: controller.signal,
        timeoutMs: 5_000,
      });
      const elapsed = Date.now() - start;

      expect(result.errors).toHaveLength(1);
      expect(elapsed).toBeLessThan(400);
    });
  });
});
