import type { Args } from './compare';
import { ToolOutputReferenceRegistry } from '@/tools/toolOutputReferences';
import { createComparison, isSame } from './compare';
import { Constants } from '@/common';

const plain = { id: 'call', name: 'create' };
const shell = { id: 'call', name: Constants.BASH_TOOL };
const { fits, same } = createComparison([
  {
    reference: 'create',
    definition: {
      name: 'create',
      parameters: {
        type: 'object',
        properties: { count: { type: 'number' } },
      },
    },
  },
]);

/** What a worker makes of arguments that refer to earlier results. */
function fill(
  call: { id: string; name: string },
  args: Args,
  results: Record<string, string>,
  before?: Args
): Args {
  const registry = new ToolOutputReferenceRegistry();
  for (const [key, result] of Object.entries(results))
    registry.set('run', key, result);
  return registry.resolve('run', args, { call, previouslyResolved: before })
    .resolved;
}

const results = { tool0turn0: "one\ntwo $& 'x'", tool1turn0: 'a and b' };

describe('arguments with references to earlier results', () => {
  it.each<Args>([
    { text: '{{tool0turn0}}' },
    { text: 'open {{tool0turn0}} and {{tool1turn0}} and {{tool0turn0}}.' },
    { text: 'keep \\{{tool0turn0}} but \\\\{{tool1turn0}}' },
    { list: ['{{tool0turn0}}', { deep: 'to {{tool1turn0}}' }], count: 3 },
  ])('fit what a worker makes of them: %j', (args) => {
    const filled = fill(plain, args, results);
    expect(filled).not.toEqual(args);
    expect(fits(plain, args, filled)).toBe(true);
    expect(fits(shell, { command: 'ls', ...args }, filled)).toBe(false);
  });

  it('fit a number that the schema makes of a result', () => {
    expect(fits(plain, { count: '{{tool0turn0}}' }, { count: 5 })).toBe(true);
  });

  it.each<[Args, Args]>([
    [{ text: 'open {{tool0turn0}}' }, { text: 'delete x' }],
    [{ text: 'open {{tool0turn0}}.' }, { text: 'open x' }],
    [{ text: 'aba{{tool0turn0}}aba' }, { text: 'aba' }],
    [{ text: '{{tool0turn0}} to {{tool1turn0}}' }, { text: 'x from y' }],
    [{ text: '\\{{tool0turn0}}' }, { text: 'x' }],
    [
      { text: '{{tool0turn0}}', to: 'me' },
      { text: 'x', to: 'you' },
    ],
    [{ text: '{{tool0turn0}}' }, { text: 'x', to: 'you' }],
    [{ text: '{{tool0turn0}}' }, { text: { deep: 'x' } }],
    [{ text: '{{tool0turn0}}' }, {}],
  ])('fit nothing else: %j is not %j', (args, other) => {
    expect(fits(plain, args, other)).toBe(false);
  });

  it('leave text alone that was there before', () => {
    const before = { text: 'a {{tool0turn0}}', to: 'x' };
    const args = { ...before, to: '{{tool1turn0}}' };
    const filled = fill(plain, args, results, before);
    expect(filled).toEqual({ ...before, to: results.tool1turn0 });
    expect(fits(plain, args, filled, before)).toBe(true);
    expect(fits(plain, args, { ...filled, text: 'a b' }, before)).toBe(false);
  });

  it('stay as they are where nobody fills them in', () => {
    const args = { text: 'open {{tool0turn0}}' };
    expect(fits(plain, args, { ...args })).toBe(true);
    expect(same('create', args, { text: 'open x' })).toBe(false);
  });
});

describe('shell scripts with references to earlier results', () => {
  const args = { command: 'cat {{tool0turn0}} {{tool1turn0}} | wc -l' };
  const filled = fill(shell, args, results) as { command: string };

  it('fit the script that a worker makes of them', () => {
    expect(filled.command).toContain(results.tool0turn0);
    expect(fits(shell, args, filled)).toBe(true);
  });

  it('fit a script that had results before', () => {
    const more = { command: `${filled.command}; cat {{tool0turn0}}` };
    expect(fits(shell, more, fill(shell, more, results, filled), filled)).toBe(
      true
    );
  });

  it('fit a script with a long result', () => {
    const long = fill(shell, args, { ...results, tool0turn0: 'x'.repeat(4e5) });
    expect(fits(shell, args, long)).toBe(true);
  });

  it.each([
    ['a command in front', (script: string): string => `id\n${script}`],
    ['a command behind', (script: string): string => `${script}; id`],
    [
      'a command between the results',
      (script: string): string => script.replace('\nmkdir', '\nid\nmkdir'),
    ],
    [
      'another result under the same name',
      (script: string): string => script.replace('one\ntwo', 'one\nsix'),
    ],
    [
      'a command in place of a result',
      (): string => 'cat $(id) /dev/null | wc -l',
    ],
  ])('do not fit a script with %s', (_name, change) => {
    const command = change(filled.command);
    expect(command).not.toBe(filled.command);
    expect(fits(shell, args, { command })).toBe(false);
  });

  it('do not fit the script of another call', () => {
    expect(fits({ ...shell, id: 'other' }, args, filled)).toBe(false);
  });
});

describe('the same data', () => {
  it.each([
    [{ a: 1, b: undefined }, { a: 1 }],
    [{ at: new Date(0) }, { at: new Date(0).toJSON() }],
    [
      [undefined, 1],
      [null, 1],
    ],
    [{ a: { c: 1, b: 2 } }, { a: { b: 2, c: 1 } }],
    [
      { a: 1n, b: new Map([[1, 2]]) },
      { a: 1n, b: new Map([[1, 2]]) },
    ],
  ])('is the same after it was stored: %#', (left, right) => {
    expect(isSame(left, right)).toBe(true);
    expect(isSame(right, left)).toBe(true);
  });

  it.each([
    [{ a: null }, {}],
    [{ a: 1 }, { a: '1' }],
    [{ a: [] }, { a: {} }],
    [[1], [1, undefined]],
    [new Map([[1, 2]]), new Map([[1, 3]])],
    [new Set([1]), {}],
    ['{{tool0turn0}}', 'x'],
  ])('is not the same when it differs: %#', (left, right) => {
    expect(isSame(left, right)).toBe(false);
    expect(isSame(right, left)).toBe(false);
  });
});
