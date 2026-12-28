/** `gemini-3`, `gemini-3.8-flash`, `gemini-4-argon`, and any later major version. */
const GEMINI_3_PLUS_PATTERN = /^gemini-(?:[3-9]|[1-9]\d+)(?:[.-]|$)/;

/** A name in place of the version number, as in `gemini-helium`. */
const GEMINI_UNVERSIONED_PATTERN = /^gemini-[a-z]/;

/** Unversioned names from before Gemini Helium, `gemini-flash-latest` and similar aliases included. */
const GEMINI_EARLIER_UNVERSIONED_PATTERN =
  /^gemini-(?:pro|ultra|flash|exp|robotics)(?:-|$)/;

function getGeminiModelId(model?: string): string {
  return model?.toLowerCase().split('/').pop() ?? '';
}

/** Whether the id names a model like Gemini Helium, which came after Gemini 3.6. */
function isRecentUnversionedGemini(modelId: string): boolean {
  return (
    GEMINI_UNVERSIONED_PATTERN.test(modelId) &&
    !GEMINI_EARLIER_UNVERSIONED_PATTERN.test(modelId)
  );
}

/** Whether `model` (optionally `models/` or provider prefixed) is Gemini 3 or later. */
export function isGemini3PlusModel(model?: string): boolean {
  const modelId = getGeminiModelId(model);
  return (
    GEMINI_3_PLUS_PATTERN.test(modelId) || isRecentUnversionedGemini(modelId)
  );
}

/**
 * Gemini version from which Google rejects a request whose `contents` end with a
 * `model`-role turn (a "prefill"). Google introduced the restriction with Gemini
 * 3.6 Flash and Gemini 3.5 Flash-Lite, for them and all later Gemini models, so
 * it is derived from the model id and a new model needs no change here.
 * @see https://aistudio.google.com/docs/whats-new-gemini-3.6#api-changes-and-parameter-updates
 */
const NO_PREFILL_MIN_VERSION = { major: 3, minor: 6 } as const;

/** `gemini-<major>[.<minor>]`; an omitted minor reads as `.0`. */
const GEMINI_VERSION_PATTERN = /^gemini-(\d+)(?:\.(\d+))?(?:$|-)/;

/** Rejects prefill although Gemini 3.5 Flash, of the same version, accepts it. */
const NO_PREFILL_EARLY_PATTERN = /^gemini-3\.5-flash-lite(?:$|-)/;

export function rejectsModelTurnPrefill(model?: string): boolean {
  const modelId = getGeminiModelId(model);
  if (
    NO_PREFILL_EARLY_PATTERN.test(modelId) ||
    isRecentUnversionedGemini(modelId)
  ) {
    return true;
  }
  const match = GEMINI_VERSION_PATTERN.exec(modelId);
  if (!match) {
    return false;
  }
  const major = Number(match[1]);
  const minor = Number(match[2] || '0');
  if (major !== NO_PREFILL_MIN_VERSION.major) {
    return major > NO_PREFILL_MIN_VERSION.major;
  }
  return minor >= NO_PREFILL_MIN_VERSION.minor;
}
