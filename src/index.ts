/* Main Operations */
export * from './run';
export * from './stream';
export * from './events';
export * from './messages';
export { LANGFUSE_OBSERVATION_METADATA_ARTIFACT_KEY } from './langfuseToolOutputTracing';

/* Graphs */
export * from './graphs';

/* Context-usage projection (host-side pre-send snapshot) */
export * from './agents/projection';

/* Summarization */
export * from './summarization';

/* Tools */
export * from './tools/Calculator';
export * from './tools/GitHubCompare';
export * from './tools/CodeExecutor';
export * from './tools/BashExecutor';
export * from './tools/ProgrammaticToolCalling';
export * from './tools/BashProgrammaticToolCalling';
export * from './tools/SkillTool';
export * from './tools/SubagentTool';
export * from './tools/subagent';
export * from './tools/ReadFile';
export * from './tools/skillCatalog';
export * from './tools/ToolSearch';
export { TOOL_DISPATCHER_NAME } from './tools/toolDispatch';
export * from './tools/ToolNode';
export * from './tools/intentArg';
export * from './tools/schema';
export * from './tools/handlers';
export * from './tools/local';
export * from './tools/cloudflare';
export * from './tools/search';

/* Misc. */
export * from './common';
export * from './utils';

/* Hooks */
export * from './hooks';

/* Programmatic sessions */
export * from './session';

/* Event actors */
export * from './eventActor';

/* HITL helpers */
export * from './hitl';

/* Types */
export type * from './types';

/* LangChain compatibility facade */
export * from './langchain';

/**
 * HITL primitives re-exported from `@langchain/langgraph` so hosts that
 * build durable checkpoint savers, dispatch `Command({ resume })`, or
 * detect interrupts can do so against the same langgraph instance the
 * SDK was compiled against — avoiding accidental dual-version drift.
 */
export {
  Command,
  INTERRUPT,
  interrupt,
  MemorySaver,
  BaseCheckpointSaver,
  isInterrupted,
} from '@langchain/langgraph';
export type { Interrupt } from '@langchain/langgraph';

/* LLM */
export { markTokenCounterCacheCompatible } from './llm/tokenCounterCacheCompatibility';
export { createOpenAIPhysicalAttemptFetch } from './llm/openai/attemptObservation';
export type {
  OpenAIPhysicalAttemptCharge,
  OpenAIPhysicalAttemptErrorCode,
  OpenAIPhysicalAttemptEvent,
  OpenAIPhysicalAttemptObserver,
  OpenAIPhysicalAttemptProvider,
  OpenAIPhysicalAttemptUsage,
} from './llm/openai/attemptObservation';
/** Provider chat-model classes moved off the root barrel: importing any of them here
 *  forced every host to pay that provider SDK's module init at boot. They remain
 *  available from their own entries, e.g. `@librechat/agents/llm/openai`. */
export type {
  OpenRouterReasoning,
  OpenRouterReasoningEffort,
  ChatOpenRouterCallOptions,
} from './llm/openrouter';
export { getChatModelClass } from './llm/providers';
export { registerProvider } from './provider-registration';
export type {
  ProviderFamily,
  ProviderRegistrationOptions,
} from './provider-registration';
export {
  smoothStream,
  resolveStreamDelay,
  DEFAULT_STREAM_DELAY,
  computeAdaptivePieceSize,
} from './llm/stream/smoother';
export type { SmoothItem, SmoothPiece } from './llm/stream/smoother';
export { FakeChatModel, createFakeStreamingLLM } from './llm/fake';
export { initializeModel } from './llm/init';
export { attemptInvoke, tryFallbackProviders } from './llm/invoke';
export { prepareProviderRequest } from './llm/prepareProviderRequest';
export type {
  PreparedProviderRequest,
  PrepareProviderRequestParams,
  ProviderMessageProjectionMode,
  ProviderPayloadMeasurement,
  ProviderRequestContext,
} from './llm/prepareProviderRequest';
export { canSealPreempt } from './llm/preempt';
export { isThinkingEnabled, getMaxOutputTokensKey } from './llm/request';
export {
  DEFAULT_MAX_TOOL_CALL_ARG_BYTES,
  StreamLimitExceededError,
  resolveStreamLimits,
} from './llm/streamLimits';
export type {
  StreamedToolCallArgTally,
  ResolvedStreamLimits,
  StreamLimitState,
  StreamLimitKind,
} from './llm/streamLimits';
export * from './decisions';
export * from './rerank';

export {
  PROVIDER_TEXT_PROTECTION_VERSION,
  PROVIDER_TEXT_BATCHING_VERSION,
  ProviderTextProtectionError,
  serializeProviderTextProtectionError,
  deserializeProviderTextProtectionError,
} from './protection/providerText';
export type {
  ProviderTextBatching,
  ProviderTextProtection,
  ProviderTextProtectionResult,
  ProviderTextProtectionErrorCode,
  ProviderTextProtectionFailure,
} from './protection/providerText';
export {
  TOOL_RESULT_PROTECTION_VERSION,
  ToolResultProtectionError,
} from './protection/toolResult';
export type {
  ToolResultProtection,
  ToolResultProtectionResult,
} from './protection/toolResult';

export {
  GEMINI_PARTS,
  GEMINI_REPLAY_UNSUPPORTED,
  captureGeminiReplayParts,
  restoreGeminiReplayParts,
  isGeminiReplayParts,
} from './llm/google/utils/signatures';
export type { GeminiReplayPart } from './llm/google/utils/signatures';

/* Host execution harness */
export * from './harness';

export { ProviderTextAdmission } from './protection/providerTextAdmission';
export type {
  ProviderTextAdmissionLimits,
  ProviderTextAdmissionSnapshot,
} from './protection/providerTextAdmission';
