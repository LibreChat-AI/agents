import isPlainObject from 'lodash/isPlainObject.js';
import type { HostToolDescriptor, JsonSchemaType } from '@/index';
import {
  hasReferencePlaceholder,
  TOOL_OUTPUT_REF_PATTERN,
  ToolOutputReferenceRegistry,
} from '@/tools/toolOutputReferences';
import { getShellScriptKey, readReferenceFiles } from '@/tools/shellReferences';
import { coerceArgsForSchema } from '@/tools/eagerEventExecution';
import { encodeSdkValue } from './wire';

export type Args = Record<string, unknown>;

function isRecord(value: unknown): value is Args {
  return isPlainObject(value);
}

const REFERENCES = new RegExp(TOOL_OUTPUT_REF_PATTERN, 'g');

/** Whether `text` is `template` with any text in place of its references. */
function fillsIn(template: string, text: string): boolean {
  const parts = [''];
  let cursor = 0;
  for (const { 0: reference, index } of template.matchAll(REFERENCES)) {
    let start = index;
    while (start > cursor && template[start - 1] === '\\') start--;
    /** Backslashes escape each other, and an odd one keeps the reference as text. */
    const escapes = index - start;
    parts[parts.length - 1] +=
      template.slice(cursor, start) + '\\'.repeat(escapes >> 1);
    if (escapes % 2 === 1) parts[parts.length - 1] += reference;
    else parts.push('');
    cursor = index + reference.length;
  }
  parts[parts.length - 1] += template.slice(cursor);
  if (parts.length === 1) return text === parts[0];

  const first = parts[0];
  const last = parts[parts.length - 1];
  const end = text.length - last.length;
  let position = first.length;
  if (position > end || !text.startsWith(first) || !text.endsWith(last))
    return false;
  for (const part of parts.slice(1, -1)) {
    const found = text.indexOf(part, position);
    if (found < 0 || found + part.length > end) return false;
    position = found + part.length;
  }
  return true;
}

/**
 * Whether two values are the same data. A stored pause was JSON for a while, so a field without a
 * value is the same as no field, and a date the same as its text.
 *
 * With `before`, the arguments that `left` was made from, references in the changed strings of
 * `left` stand for any text.
 */
export function isSame(left: unknown, right: unknown, before?: Args): boolean {
  const compare = (a: unknown, b: unknown, old: unknown): boolean => {
    if (a instanceof Date) return compare(a.toJSON(), b, old);
    if (b instanceof Date) return compare(a, b.toJSON(), old);
    if (Array.isArray(a) && Array.isArray(b))
      return (
        a.length === b.length &&
        a.every((item, index) =>
          compare(
            item ?? null,
            b[index] ?? null,
            Array.isArray(old) ? old[index] : undefined
          )
        )
      );
    if (isRecord(a) && isRecord(b))
      return [...new Set([...Object.keys(a), ...Object.keys(b)])].every((key) =>
        compare(a[key], b[key], isRecord(old) ? old[key] : undefined)
      );
    if (typeof a === 'string' && before != null && a !== old) {
      if (typeof b === 'number' || typeof b === 'boolean')
        return fillsIn(a, String(b));
      return typeof b === 'string' && fillsIn(a, b);
    }
    return (
      a === b ||
      JSON.stringify(encodeSdkValue(a)) === JSON.stringify(encodeSdkValue(b))
    );
  };
  return compare(left, right, before);
}

export interface Comparison {
  /** Whether both are the same arguments for this tool. */
  same(name: string, left: Args, right: Args): boolean;
  /**
   * Whether `actual` is what a worker makes of `expected`, which a hook or a person wrote in place
   * of `before`. Only the worker has every earlier result that `expected` may refer to. A shell
   * script brings the results along, so there the host fills them in itself.
   */
  fits(
    call: { id: string; name: string },
    expected: Args,
    actual: Args,
    before?: Args
  ): boolean;
}

export function createComparison(
  tools: readonly HostToolDescriptor[]
): Comparison {
  const schemas = new Map<string, JsonSchemaType | undefined>(
    tools.map(({ definition }) => [definition.name, definition.parameters])
  );
  const same = (
    name: string,
    left: Args,
    right: Args,
    before?: Args
  ): boolean => {
    const schema = schemas.get(name);
    return isSame(
      coerceArgsForSchema(left, schema),
      coerceArgsForSchema(right, schema),
      before
    );
  };
  return {
    same: (name, left, right) => same(name, left, right),
    fits: ({ id, name }, expected, actual, before = {}): boolean => {
      if (same(name, expected, actual)) return true;
      if (!hasReferencePlaceholder(expected)) return false;
      const key = getShellScriptKey(name, expected);
      if (key == null) return same(name, expected, actual, before);
      const script = actual[key];
      if (typeof script !== 'string') return false;
      /** The worker has cut the results already, to limits of its own. */
      const registry = new ToolOutputReferenceRegistry({
        maxOutputSize: Infinity,
        maxTotalSize: Infinity,
      });
      for (const [reference, output] of readReferenceFiles(script))
        registry.set(id, reference, output);
      const { resolved } = registry.resolve(id, expected, {
        call: { id, name },
        previouslyResolved: before,
      });
      return same(name, resolved, actual);
    },
  };
}
