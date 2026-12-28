import type * as t from '@/types';
import { Constants } from '@/common';

const PROGRAMMATIC_CONTROL_TOOL_NAMES = new Set<string>([
  Constants.PROGRAMMATIC_TOOL_CALLING,
  Constants.BASH_PROGRAMMATIC_TOOL_CALLING,
  Constants.TOOL_SEARCH,
]);

export type CallerCapabilityProjection = {
  directTools: t.LCTool[];
  codeExecutionTools: t.LCTool[];
  directOnlyTools: t.LCTool[];
  codeExecutionOnlyTools: t.LCTool[];
};

/**
 * Combines event schemas with runtime capability metadata. Matching runtime
 * entries override caller/defer policy without replacing the event schema;
 * runtime-only definitions are appended intact.
 */
export function mergeCallerCapabilityDefinitions(
  toolDefs: Iterable<t.LCTool> | null | undefined,
  overrides: Iterable<t.LCTool> | null | undefined
): t.LCTool[] {
  const runtimeDefinitions = Array.from(overrides ?? []);
  const merged = new Map(
    applyCallerCapabilityDefinitionOverrides(
      toolDefs ?? [],
      runtimeDefinitions
    ).map((toolDef) => [toolDef.name, toolDef])
  );
  for (const override of runtimeDefinitions) {
    if (!merged.has(override.name)) {
      merged.set(override.name, override);
    }
  }
  return Array.from(merged.values());
}

/**
 * Merges runtime `toolRegistry` policy overrides (`allowed_callers`,
 * `defer_loading`, `disabled`) onto a schema `LCTool` definition.
 *
 * Single rule for `disabled`: an own `'disabled'` key on `registryDef` always
 * wins (even when its value is `undefined`, which explicitly clears
 * `schemaDef.disabled`); an omitted `'disabled'` key preserves
 * `schemaDef.disabled`.
 */
export function resolveEffectiveToolDefinition(
  schemaDef: t.LCTool | undefined,
  registryDef: t.LCTool | undefined
): t.LCTool | undefined {
  if (schemaDef == null) {
    return registryDef;
  }
  if (registryDef == null) {
    return schemaDef;
  }
  return {
    ...schemaDef,
    allowed_callers: registryDef.allowed_callers,
    defer_loading: registryDef.defer_loading,
    ...(Object.prototype.hasOwnProperty.call(registryDef, 'disabled') && {
      disabled: registryDef.disabled,
    }),
  };
}

/** Formats the pre-execution refusal error when a tool definition is marked `disabled`. */
export function formatDisabledToolError(
  name: string,
  tool: t.LCTool
): string | undefined {
  if (tool.disabled == null) {
    return undefined;
  }
  const reason = tool.disabled.reason;
  return `Tool "${name}" is disabled in this conversation${
    reason != null && reason !== '' ? `: ${reason}` : '.'
  }`;
}

/**
 * Applies runtime caller metadata to schema-only event definitions without
 * adding registry-only tools or replacing their model-facing schemas.
 */
export function applyCallerCapabilityDefinitionOverrides(
  toolDefs: Iterable<t.LCTool>,
  overrides: Iterable<t.LCTool> | null | undefined
): t.LCTool[] {
  const overridesByName = new Map<string, t.LCTool>();
  for (const override of overrides ?? []) {
    overridesByName.set(override.name, override);
  }
  return Array.from(
    toolDefs,
    (toolDef) =>
      resolveEffectiveToolDefinition(
        toolDef,
        overridesByName.get(toolDef.name)
      )!
  );
}

/** Converts the live projection into the versioned event transport shape. */
export function createCallerCapabilityProjectionSnapshot(
  projection: CallerCapabilityProjection
): t.CallerCapabilityProjectionSnapshot {
  return {
    version: 1,
    directToolNames: projection.directTools.map((toolDef) => toolDef.name),
    codeExecutionToolNames: projection.codeExecutionTools.map(
      (toolDef) => toolDef.name
    ),
    directOnlyToolNames: projection.directOnlyTools.map(
      (toolDef) => toolDef.name
    ),
    codeExecutionOnlyToolNames: projection.codeExecutionOnlyTools.map(
      (toolDef) => toolDef.name
    ),
  };
}

export function getAllowedCallers(
  toolDef: t.LCTool
): readonly t.AllowedCaller[] {
  return toolDef.allowed_callers ?? ['direct'];
}

export function allowsToolCaller(
  toolDef: t.LCTool,
  caller: t.AllowedCaller
): boolean {
  return getAllowedCallers(toolDef).includes(caller);
}

export function isProgrammaticControlTool(name: string): boolean {
  return PROGRAMMATIC_CONTROL_TOOL_NAMES.has(name);
}

export function isToolDefinitionActive(
  toolDef: t.LCTool,
  discoveredToolNames: ReadonlySet<string>
): boolean {
  return (
    toolDef.defer_loading !== true || discoveredToolNames.has(toolDef.name)
  );
}

export function resolveCallerCapabilityProjection(
  toolDefs: Iterable<t.LCTool>,
  isActive: (toolDef: t.LCTool) => boolean = () => true
): CallerCapabilityProjection {
  const directTools: t.LCTool[] = [];
  const codeExecutionTools: t.LCTool[] = [];
  const directOnlyTools: t.LCTool[] = [];
  const codeExecutionOnlyTools: t.LCTool[] = [];

  for (const toolDef of toolDefs) {
    if (!isActive(toolDef)) {
      continue;
    }
    const allowsDirect = allowsToolCaller(toolDef, 'direct');
    const allowsCodeExecution =
      allowsToolCaller(toolDef, 'code_execution') && toolDef.disabled == null;
    if (allowsDirect) {
      directTools.push(toolDef);
    }
    if (allowsCodeExecution) {
      codeExecutionTools.push(toolDef);
    }
    if (allowsDirect && !allowsCodeExecution) {
      directOnlyTools.push(toolDef);
    }
    if (allowsCodeExecution && !allowsDirect) {
      codeExecutionOnlyTools.push(toolDef);
    }
  }

  return {
    directTools,
    codeExecutionTools,
    directOnlyTools,
    codeExecutionOnlyTools,
  };
}
