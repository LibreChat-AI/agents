import { join } from 'path';
import { createHash, randomUUID } from 'crypto';
import { mkdir, rm, writeFile } from 'fs/promises';
import { resolveProgrammaticRuntime } from '@/tools/ProgrammaticCallerPolicy';
import { Constants } from '@/common';

/** Argument that holds the script, for each tool that only runs shell scripts. */
const SCRIPT_KEYS: Readonly<Record<string, string | undefined>> = {
  [Constants.BASH_TOOL]: 'command',
  [Constants.BASH_PROGRAMMATIC_TOOL_CALLING]: 'code',
};

const FILE_BLOCK =
  /^mkdir -p -m 700 (\/tmp\/lc-ref-([0-9a-f]{32})(?:-[0-9a-f-]{36})?)\nhead -c \d+ > \1\/(tool\d+turn\d+) << 'LC_REF_\2'\n([\s\S]*?)\nLC_REF_\2\n/gm;

/**
 * The argument that holds the call's shell script, if the call runs one.
 * `defaultLang` is the default the tool declares for its `lang` parameter.
 */
export function getShellScriptKey(
  toolName: string,
  args: unknown,
  defaultLang?: string
): string | undefined {
  if (toolName === Constants.PROGRAMMATIC_TOOL_CALLING) {
    /** Only the engines that default to bash can run it here. */
    return defaultLang === 'bash' &&
      resolveProgrammaticRuntime(args ?? {}) === 'bash'
      ? 'code'
      : undefined;
  }
  if (toolName === Constants.EXECUTE_CODE) {
    return (args as { lang?: unknown } | null)?.lang === 'bash'
      ? 'code'
      : undefined;
  }
  return Object.hasOwn(SCRIPT_KEYS, toolName)
    ? SCRIPT_KEYS[toolName]
    : undefined;
}

/**
 * Hands stored outputs to a shell script as files: a reference becomes the
 * path of a file, and `header` holds the commands that write those files.
 *
 * The heredoc end marker is derived from the output itself (a hash that covers
 * it), so the output cannot contain the marker. A random marker would not do: a
 * call that resumes after an approval has to build the same script again.
 */
export function createShellReferences(
  entries: ReadonlyMap<string, string>,
  callId: string
): { lookup: (key: string) => string | undefined; header: () => string } {
  const blocks = new Map<string, { path: string; block: string }>();
  return {
    lookup: (key): string | undefined => {
      const output = entries.get(key);
      if (output == null) {
        return undefined;
      }
      let file = blocks.get(key);
      if (file == null) {
        const hash = createHash('sha256')
          .update(JSON.stringify([callId, key, output]))
          .digest('hex')
          .slice(0, 32);
        const directory = `/tmp/lc-ref-${hash}`;
        const path = `${directory}/${key}`;
        const marker = `LC_REF_${hash}`;
        file = {
          path,
          block: `mkdir -p -m 700 ${directory}\nhead -c ${Buffer.byteLength(output)} > ${path} << '${marker}'\n${output}\n${marker}\n`,
        };
        blocks.set(key, file);
      }
      return file.path;
    },
    header: (): string =>
      Array.from(blocks.values(), ({ block }) => block).join(''),
  };
}

/**
 * Applies `replace` to the script, but not to outputs it already holds.
 * `replaceHeader` applies to the two commands in front of each output.
 */
export function replaceOutsideReferenceFiles(
  script: string,
  replace: (text: string) => string,
  replaceHeader = (text: string): string => text
): string {
  let result = '';
  let cursor = 0;
  for (const match of script.matchAll(FILE_BLOCK)) {
    const [block] = match;
    const outputStart = block.indexOf('\n', block.indexOf('\n') + 1);
    result +=
      replace(script.slice(cursor, match.index)) +
      replaceHeader(block.slice(0, outputStart)) +
      block.slice(outputStart);
    cursor = match.index + match[0].length;
  }
  return result + replace(script.slice(cursor));
}

/** The outputs that the script writes to files, by their reference keys. */
export function readReferenceFiles(script: string): Map<string, string> {
  return new Map(
    Array.from(script.matchAll(FILE_BLOCK), ([, , , key, output]) => [
      key,
      output,
    ])
  );
}

/** The script without the commands that write referenced outputs to files. */
export function stripReferenceFiles(script: string): string {
  return script.replace(FILE_BLOCK, '');
}

/**
 * Moves the referenced outputs to directories only this execution uses, so an
 * identical call that runs at the same time neither shares nor removes them.
 */
export function isolateReferenceFiles(
  script: string,
  args: readonly string[]
): { script: string; args: string[]; directories: string[] } {
  const suffix = randomUUID();
  /** A hook that repeats a reference adds a second, identical block. */
  const originals = new Set(
    Array.from(script.matchAll(FILE_BLOCK), ([, directory]) => directory)
  );
  const isolate = (text: string): string => {
    let result = text;
    for (const directory of originals) {
      result = result.replaceAll(directory, `${directory}-${suffix}`);
    }
    return result;
  };
  return {
    script: replaceOutsideReferenceFiles(script, isolate, isolate),
    args: args.map(isolate),
    directories: Array.from(originals, isolate),
  };
}

/**
 * Runs a script with its referenced outputs in files, and removes the files.
 *
 * When Node shares the machine with the shell it writes the files itself, so
 * the command needs no write access of its own to read a reference. Elsewhere
 * the script writes them where it runs, and `cleanUp` runs a command there.
 */
export async function runWithReferenceFiles<T>(
  input: { script: string; args?: readonly string[] },
  run: (script: string, args: string[]) => Promise<T>,
  cleanUp?: (command: string) => Promise<unknown>
): Promise<T> {
  const { script, args, directories } = isolateReferenceFiles(
    input.script,
    input.args ?? []
  );
  if (directories.length === 0) {
    return run(script, args);
  }
  if (cleanUp != null) {
    try {
      return await run(script, args);
    } finally {
      /** A failed cleanup must not replace the result of the command. */
      await cleanUp(`rm -rf ${directories.join(' ')}`).catch(() => undefined);
    }
  }
  try {
    for (const [, directory, , key, output] of script.matchAll(FILE_BLOCK)) {
      await mkdir(directory, { recursive: true, mode: 0o700 });
      await writeFile(join(directory, key), output, { mode: 0o600 });
    }
    return await run(stripReferenceFiles(script), args);
  } finally {
    await Promise.all(
      directories.map((directory) =>
        rm(directory, { recursive: true, force: true })
      )
    );
  }
}
