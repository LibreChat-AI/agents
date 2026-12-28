/**
 * Name-first Claude ids (`claude-sonnet-4-6`, `claude-haiku-5.5`, Bedrock and
 * Vertex forms included). The minor is one or two digits so an 8-digit release
 * date (`claude-opus-4-20250514`) reads as major only. Number-first ids
 * (`claude-3-5-sonnet`) predate 4.6 and never match.
 */
const CLAUDE_FAMILY_VERSION_PATTERN =
  /claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:[-.](\d{1,2}))?(?!\d)/i;

function isClaudeVersionAtLeast(
  model: string | undefined,
  major: number,
  minorFor: (family: string) => number
): boolean {
  const match = CLAUDE_FAMILY_VERSION_PATTERN.exec(model ?? '');
  if (!match) {
    return false;
  }
  const [, family, majorText, minorText = '0'] = match;
  return (
    Number(majorText) > major ||
    (Number(majorText) === major &&
      Number(minorText) >= minorFor(family.toLowerCase()))
  );
}

/** Claude 4.6 and every later release (5.x, Fable, Mythos) reject a trailing assistant prefill. */
export function modelDisallowsAssistantPrefill(model?: string): boolean {
  return isClaudeVersionAtLeast(model, 4, () => 6);
}

/**
 * Claude 4.7 and every later release accept only adaptive thinking, reject
 * sampling parameters, and take a task budget behind its beta header.
 */
export function isAdaptiveOnlyModel(model?: string): boolean {
  return isClaudeVersionAtLeast(model, 4, () => 7);
}

/** Opus and Sonnet from 5.5, Fable and Mythos from 5.1 answer a forced `tool_choice` with a 400. */
export function rejectsForcedToolUse(model?: string): boolean {
  return isClaudeVersionAtLeast(model, 5, (family) => {
    if (family === 'haiku') {
      return Infinity;
    }
    return family === 'fable' || family === 'mythos' ? 1 : 5;
  });
}

/**
 * Models that think when `thinking` is omitted and bind each thinking block to
 * the conversation before it: Opus, Sonnet and Haiku from 5.5, Fable and Mythos
 * from 5.1. Claude 5.6 and Fable 5.2 answer a changed prefix with a 400.
 */
export function bindsThinkingByDefault(model?: string): boolean {
  return isClaudeVersionAtLeast(model, 5, (family) =>
    family === 'fable' || family === 'mythos' ? 1 : 5
  );
}

/** Models that think when `thinking` is omitted: Haiku from 5.5, every other family from 5. */
export function claudeThinksByDefault(model?: string): boolean {
  return isClaudeVersionAtLeast(model, 5, (family) =>
    family === 'haiku' ? 5 : 0
  );
}
