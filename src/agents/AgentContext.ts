/* eslint-disable no-console */
import { RunnableLambda } from '@langchain/core/runnables';
import {
  ToolMessage,
  HumanMessage,
  SystemMessage,
  coerceMessageLikeToMessage,
} from '@langchain/core/messages';
import type {
  UsageMetadata,
  BaseMessage,
  BaseMessageFields,
  BaseMessageLike,
  MessageContentComplex,
} from '@langchain/core/messages';
import type { RunnableConfig, Runnable } from '@langchain/core/runnables';
import type { BedrockTailCacheOptions, PromptCacheTtl } from '@/messages/cache';
import type { CoalesceAdjacentUserTurnsOptions } from '@/messages/alternation';
import type { ExactTokenCountCache } from '@/llm/contextPressureMeter';
import type * as t from '@/types';
import {
  addTailCacheControl,
  hasVolatileCacheBlock,
  isSyntheticMetaMessage,
  addBedrockTailCacheControl,
  isNovaModelId,
  stripBedrockCacheControl,
  stripAnthropicCacheControl,
  addCacheControlToStablePrefixMessages,
  buildAnthropicCacheControl,
  buildBedrockCachePoint,
  resolvePromptCacheTtl,
  resolveBedrockPromptCacheTtl,
  supportsBedrockToolCache,
  cloneMessage,
  getCacheControl,
} from '@/messages/cache';
import {
  type CallerCapabilityProjection,
  allowsToolCaller,
  applyCallerCapabilityDefinitionOverrides,
  createCallerCapabilityProjectionSnapshot,
  isToolDefinitionActive,
  isProgrammaticControlTool,
  mergeCallerCapabilityDefinitions,
  resolveCallerCapabilityProjection,
  resolveEffectiveToolDefinition,
} from '@/tools/CallerCapabilities';
import {
  DEFAULT_RESERVE_RATIO,
  ORIGINAL_CONTENT_MAX_CHARS,
  clampCalibrationRatio,
  coalesceAdjacentUserTurns,
  resolveAlternationOptions,
  createPruneMessages,
  findLastIndex,
  getProviderMessageProvenance,
  isSyntheticProviderContextMessage,
  syncBudgetDerivedFields,
} from '@/messages';
import {
  bindableToolNames,
  filterBindableTools,
  isProgrammaticRunnerAutoBound,
  isProgrammaticRunnerResolvedDirectly,
  filterToolsByLocalAllowlist,
  resolveLocalImplementationNames,
  resolveLocalToolRegistry,
} from '@/tools/local/resolveLocalExecutionTools';
import {
  ANTHROPIC_TOOL_TOKEN_MULTIPLIER,
  DEFAULT_TOOL_TOKEN_MULTIPLIER,
  ContentTypes,
  Constants,
  Providers,
} from '@/common';
import {
  TOOL_DISPATCHER_NAME,
  createToolDispatcherDefinition,
  resolveToolDispatch,
} from '@/tools/toolDispatch';
import {
  hasComputerCallOutputMarker,
  cloneToolMessageWithContent,
} from '@/utils/toolContent';
import { isTokenCounterCacheCompatible } from '@/llm/tokenCounterCacheCompatibility';
import { normalizeToBashIdentifier } from '@/tools/BashProgrammaticToolCalling';
import { snapshotCompactionSemanticIndex } from '@/summarization/semanticIndex';
import { flattenLegacyContent, isLegacyConvertible } from '@/messages/content';
import { normalizeToPythonIdentifier } from '@/tools/ProgrammaticToolCalling';
import { createExactTokenCountCache } from '@/llm/contextPressureMeter';
import { omitImageBlocks, omitArtifactImages } from '@/messages/vision';
import { markStableInstructions } from '@/messages/stableInstructions';
import { markProviderTextInput } from '@/protection/providerTextInput';
import { resolveServingToolFiles } from '@/llm/toolFileDestination';
import { buildSummaryCarrierText } from '@/summarization/shared';
import { createSchemaOnlyTools } from '@/tools/schema';
import { apportionTokenCounts } from '@/utils/tokens';
import { isThinkingEnabled } from '@/llm/request';
import { toJsonSchema } from '@/utils/schema';

const PROVIDER_EXECUTED_TOOL_TYPES = new Set([
  'web_search',
  'web_search_preview',
  'web_fetch',
  'file_search',
  'code_interpreter',
  'code_execution',
  'image_generation',
  'mcp',
  'mcp_toolset',
]);

const PROVIDER_EXECUTED_TOOL_PREFIXES = [
  'web_search_',
  'web_fetch_',
  'code_execution_',
  'tool_search_tool_',
];

const GOOGLE_NATIVE_TOOL_KEYS = [
  'googleSearch',
  'googleSearchRetrieval',
  'codeExecution',
  'urlContext',
  'googleMaps',
] as const;

function isProviderExecutedToolType(type: unknown): type is string {
  if (typeof type !== 'string' || type === '') {
    return false;
  }
  return (
    PROVIDER_EXECUTED_TOOL_TYPES.has(type) ||
    PROVIDER_EXECUTED_TOOL_PREFIXES.some((prefix) => type.startsWith(prefix))
  );
}

type AgentSystemTextBlock = {
  type: 'text';
  text: string;
  cache_control?: { type: 'ephemeral'; ttl?: '1h' };
};

type AgentSystemContentBlock =
  | AgentSystemTextBlock
  | { cachePoint: { type: 'default'; ttl?: '1h' } };

export type InlineTextState = {
  /** Model attempt this state belongs to */
  attempt?: number;
  /** Whether the attempt has streamed any text yet */
  started: boolean;
  /** Opening or closing tag text withheld until settled or flushed */
  held: string;
  metadata?: Record<string, unknown>;
  closeTag?: '</think>' | '</thinking>';
  closed?: boolean;
  col?: number;
  indent?: number;
  fence?: string;
  ticks?: number;
  runChar?: '`' | '~';
  runLen?: number;
  runStart?: boolean;
};

type PromptCacheProvider = Providers.ANTHROPIC | Providers.OPENROUTER;

/** Anthropic's limit of cache_control blocks per request. */
const MAX_PROMPT_CACHE_BREAKPOINTS = 4;

/** The last messages the Bedrock tail marker can land on or be stripped from. */
const BEDROCK_TAIL_WINDOW = 8;

function hasMarkerBefore(
  messages: readonly BaseMessage[],
  end: number
): boolean {
  for (let i = 0; i < end; i++) {
    const content = messages[i].content;
    if (!Array.isArray(content)) {
      continue;
    }
    for (const block of content) {
      if (
        typeof block === 'object' &&
        ('cachePoint' in block || 'cache_control' in block)
      ) {
        return true;
      }
    }
  }
  return false;
}

/**
 * The messages before `end` without their cache points, in one read of their blocks: only a marked
 * message is cloned, and a system message keeps its checkpoint, as the full pass keeps it.
 * `undefined` at an Anthropic marker, which only the full pass removes.
 */
function stripOlderCachePoints(
  messages: readonly BaseMessage[],
  end: number
): BaseMessage[] | undefined {
  const result = messages.slice(0, end);
  for (let i = 0; i < end; i++) {
    const content = result[i].content;
    if (!Array.isArray(content)) {
      continue;
    }
    let marked = false;
    for (const block of content) {
      if (typeof block !== 'object') {
        continue;
      }
      if ('cache_control' in block) {
        return undefined;
      }
      marked ||= 'cachePoint' in block;
    }
    if (marked && result[i].getType() !== 'system') {
      result[i] = stripBedrockCacheControl([result[i]])[0];
    }
  }
  return result;
}

/**
 * `addBedrockTailCacheControl` over the history's last messages only. It walks every content block
 * of every message it visits, so the older messages are kept as they are, apart from dropping
 * their cache points: the Graph's pass leaves a second one on an earlier human message, often
 * outside the window. Falls back to the whole history for an Anthropic marker, or when no message
 * in the window can hold the marker, so the result is the same.
 */
function addBedrockTailWithinWindow(
  messages: BaseMessage[],
  ttl: PromptCacheTtl | undefined,
  options: BedrockTailCacheOptions
): BaseMessage[] {
  const start = messages.length - BEDROCK_TAIL_WINDOW;
  const older = start > 0 ? stripOlderCachePoints(messages, start) : undefined;
  if (older == null) {
    return addBedrockTailCacheControl(messages, ttl, options);
  }
  const window = addBedrockTailCacheControl(
    messages.slice(start),
    ttl,
    options
  );
  if (!hasMarkerBefore(window, window.length)) {
    return addBedrockTailCacheControl(messages, ttl, options);
  }
  for (const message of window) {
    older.push(message);
  }
  return older;
}

/**
 * Drops the earliest message cache points until the request fits Bedrock's limit. The tail ones
 * stay: they write what the next call reads. A system message's checkpoints stay too.
 */
function dropEarliestCachePoints(
  body: BaseMessage[],
  excess: number
): BaseMessage[] {
  const result = [...body];
  let left = excess;
  for (let i = 0; i < result.length && left > 0; i++) {
    const message = result[i];
    if (message.getType() === 'system') {
      continue;
    }
    const points = countMarkedBlocks([message], 'cachePoint');
    if (points === 0) {
      continue;
    }
    result[i] = stripBedrockCacheControl([message])[0];
    left -= points;
  }
  return result;
}

/** Cache markers already in the body; runs on every cached request, so it counts without copying. */
function countMarkedBlocks(
  messages: BaseMessage[],
  marker: 'cache_control' | 'cachePoint'
): number {
  let count = 0;
  for (const message of messages) {
    if (!Array.isArray(message.content)) {
      continue;
    }
    for (const block of message.content) {
      if (typeof block === 'object' && marker in block) {
        count++;
      }
    }
  }
  return count;
}

type ProgrammaticToolInstructionTarget = {
  name: string;
  codeGuidance: string;
  runtimes: Array<'Bash' | 'Python'>;
  executesDirectly: boolean;
};

/**
 * Consecutive summarization attempts that may return no usable summary before
 * the run stops asking. Every such attempt spends a full model call over the
 * whole history and leaves the message set exactly as it was, so the cap
 * bounds spend as much as it bounds the compaction loop.
 */
const MAX_SUMMARIZATION_FAILURES = 3;

/**
 * User-role context the SDK builds, such as tool history folded for an agent
 * without tools or the payload `projectArtifactPayload` appends for a tool's
 * images. Provenance survives the copies legacy formatting makes: a fold's
 * starts with a synthetic part, and a tool payload's names no user part.
 */
function isProviderContextMessage(message: BaseMessage): boolean {
  if (isSyntheticProviderContextMessage(message)) {
    return true;
  }
  if (hasVolatileCacheBlock(message)) {
    return false;
  }
  const parts = getProviderMessageProvenance(message)?.parts ?? [];
  return (
    parts.length > 0 &&
    (parts.some((part) => part.attribution === 'synthetic') ||
      !parts.some((part) => part.attribution === 'user'))
  );
}

/** The user's own message: not a cue, a skill prime or context the SDK built. */
function isUserMessage(message: BaseMessage): boolean {
  return (
    message.getType() === 'human' &&
    !isSyntheticMetaMessage(message) &&
    !isProviderContextMessage(message)
  );
}

/** Whether a message carries a cache breakpoint. */
function hasCacheMarker(message: BaseMessage): boolean {
  return (
    Array.isArray(message.content) &&
    message.content.some((block) => getCacheControl(block) != null)
  );
}

/**
 * Encapsulates agent-specific state that can vary between agents in a multi-agent system
 */
export class AgentContext {
  /**
   * Create an AgentContext from configuration with token accounting initialization
   */
  static fromConfig(
    agentConfig: t.AgentInputs,
    tokenCounter?: t.TokenCounter,
    indexTokenCountMap?: Record<string, number>,
    toolExecution?: t.ToolExecutionConfig
  ): AgentContext {
    const {
      agentId,
      endpoint,
      codeSessionKey,
      name,
      provider,
      clientOptions,
      langfuse,
      tools,
      toolMap,
      toolEnd,
      toolRegistry,
      toolDefinitions,
      instructions,
      additional_instructions,
      conversation_instructions,
      streamBuffer,
      maxContextTokens,
      reasoningKey,
      providerReasoningReplay,
      useLegacyContent,
      vision,
      keepArtifacts,
      discoveredTools,
      summarizationEnabled,
      summarizeOnly,
      summarizationConfig,
      compactionSemanticIndex,
      initialSummary,
      contextPruningConfig,
      maxToolResultChars,
      toolSchemaTokens,
      subagentConfigs,
      maxSubagentDepth,
      graphTools,
      toolDispatch,
      toolNameAliases,
    } = agentConfig;

    const agentContext = new AgentContext({
      agentId,
      endpoint,
      codeSessionKey,
      name: name ?? agentId,
      provider,
      clientOptions,
      langfuse,
      maxContextTokens,
      streamBuffer,
      tools,
      toolMap,
      toolRegistry,
      toolExecution,
      toolDefinitions,
      instructions,
      additionalInstructions: additional_instructions,
      conversationInstructions: conversation_instructions,
      reasoningKey,
      toolEnd,
      instructionTokens: 0,
      tokenCounter,
      useLegacyContent,
      vision,
      keepArtifacts,
      discoveredTools,
      summarizationEnabled,
      summarizeOnly,
      summarizationConfig,
      compactionSemanticIndex,
      contextPruningConfig,
      maxToolResultChars,
    });

    agentContext._sourceInputs =
      compactionSemanticIndex == null
        ? agentConfig
        : {
          ...agentConfig,
          compactionSemanticIndex: agentContext.compactionSemanticIndex,
        };
    agentContext.createModel = agentConfig.createModel;
    agentContext.subagentConfigs = subagentConfigs;
    agentContext.maxSubagentDepth = maxSubagentDepth;
    agentContext.toolDispatch = resolveToolDispatch(toolDispatch);
    agentContext.toolNameAliases = toolNameAliases;
    /**
     * Host-supplied direct tools (see `AgentInputs.graphTools`). Copied — never
     * aliased — because the SDK later pushes graph-managed tools (handoff /
     * subagent) into this same array and must not mutate the host's input.
     */
    if (graphTools && graphTools.length > 0) {
      agentContext.graphTools = [
        ...((filterToolsByLocalAllowlist(graphTools, toolExecution) as
          | t.GenericTool[]
          | undefined) ?? []),
      ] as t.GraphTools;
    }
    agentContext.assertNoDispatcherNameCollision();
    if (providerReasoningReplay === true) {
      agentContext.providerReasoningReplay = true;
      if (provider === Providers.ANTHROPIC) {
        agentContext.clientOptions = {
          ...clientOptions,
          dropMismatchedThinkingBlocks: true,
        } as t.ClientOptions;
      } else if (provider === Providers.BEDROCK) {
        agentContext.clientOptions = {
          ...clientOptions,
          retryWithoutReasoningOnRejection: true,
        } as t.ClientOptions;
      }
    }

    if (initialSummary?.text != null && initialSummary.text !== '') {
      agentContext.setInitialSummary(
        initialSummary.text,
        initialSummary.tokenCount
      );
    }

    if (tokenCounter) {
      agentContext.initializeSystemRunnable();

      const tokenMap = indexTokenCountMap || {};
      agentContext.baseIndexTokenCountMap = { ...tokenMap };
      agentContext.indexTokenCountMap = tokenMap;

      /** A cached total counts the host's unfiltered tools. Once the local
       *  allowlist removed some, recount, but only when the recount can
       *  measure every retained tool (it reads `.schema`); otherwise the
       *  larger cached total is the safer budget. */
      const allowlistRemovedTools =
        (tools?.length ?? 0) !== (agentContext.tools?.length ?? 0) ||
        (toolDefinitions?.length ?? 0) !==
          (agentContext.toolDefinitions?.length ?? 0) ||
        (graphTools?.length ?? 0) !== (agentContext.graphTools?.length ?? 0);
      const recountMeasuresAll = [
        ...((agentContext.tools as unknown[] | undefined) ?? []),
        ...((agentContext.graphTools as unknown[] | undefined) ?? []),
      ].every(
        (tool) =>
          tool != null &&
          typeof (tool as { schema?: unknown }).schema === 'object'
      );
      if (
        toolSchemaTokens != null &&
        toolSchemaTokens > 0 &&
        !(allowlistRemovedTools && recountMeasuresAll)
      ) {
        /** Use pre-computed (cached) tool schema tokens — skip calculateInstructionTokens */
        agentContext.toolSchemaTokens = toolSchemaTokens;
        agentContext.tokenCalculationPromise = Promise.resolve();
        agentContext.updateTokenMapWithInstructions(tokenMap);
      } else {
        agentContext.tokenCalculationPromise = agentContext
          .calculateInstructionTokens(tokenCounter)
          .then(() => {
            agentContext.updateTokenMapWithInstructions(tokenMap);
          })
          .catch((err) => {
            console.error('Error calculating instruction tokens:', err);
          });
      }
    } else if (indexTokenCountMap) {
      agentContext.baseIndexTokenCountMap = { ...indexTokenCountMap };
      agentContext.indexTokenCountMap = indexTokenCountMap;
    }

    return agentContext;
  }

  /** Agent identifier */
  agentId: string;
  /** Logical endpoint selected by the host before provider resolution. */
  endpoint: string;
  /** Partition for this agent's transient code session and file refs. */
  codeSessionKey?: string;
  /** Human-readable name for this agent (used in handoff context). Falls back to agentId if not provided. */
  name?: string;
  /** Provider for this specific agent */
  provider: t.ProviderName;
  /** Client options for this agent */
  clientOptions?: t.ClientOptions;
  /** Supplies this agent's model (see `AgentInputs.createModel`). */
  createModel?: t.AgentInputs['createModel'];
  /** Per-agent Langfuse tracing configuration. */
  langfuse?: t.LangfuseConfig;
  /** Token count map indexed by message position */
  indexTokenCountMap: Record<string, number | undefined> = {};
  /** Canonical pre-run token map used to restore token accounting on reset */
  baseIndexTokenCountMap: Record<string, number> = {};
  /** Maximum context tokens for this agent */
  maxContextTokens?: number;
  /** Current usage metadata for this agent */
  currentUsage?: Partial<UsageMetadata>;
  /**
   * Usage from the most recent LLM call only (not accumulated).
   * Used for accurate provider calibration in pruning.
   */
  lastCallUsage?: {
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
    cacheRead?: number;
    cacheCreation?: number;
  };
  /**
   * Whether totalTokens data is fresh (set true when provider usage arrives,
   * false at the start of each turn before the LLM responds).
   * Prevents stale token data from driving pruning/trigger decisions.
   */
  totalTokensFresh: boolean = false;
  /** Context pruning configuration. */
  contextPruningConfig?: t.ContextPruningConfig;
  maxToolResultChars?: number;
  /** Prune messages function configured for this agent */
  pruneMessages?: ReturnType<typeof createPruneMessages>;
  /** Token counter function for this agent */
  tokenCounter?: t.TokenCounter;
  /** Exact stable-message counts reused by request-scoped context-pressure meters. */
  readonly contextPressureTokenCounts?: ExactTokenCountCache;
  /** Token count for the system message (instructions text). */
  systemMessageTokens: number = 0;
  /** Token count for instruction text emitted outside the system message. */
  dynamicInstructionTokens: number = 0;
  /** Token count for tool schemas only. */
  toolSchemaTokens: number = 0;
  /** Per-tool schema token counts (post-multiplier), keyed by tool name.
   *  `undefined` when not calculated (e.g. cached aggregate schema tokens). */
  toolTokenCounts?: Record<string, number>;
  /** Names of counted tools that are deferred (`defer_loading`) and discovered. */
  deferredToolNames: string[] = [];
  /** Running calibration ratio from the pruner — persisted across runs via contextMeta. */
  calibrationRatio: number = 1;
  /** Latched context-fading tier from the pruner — persisted across runs via contextMeta. */
  fadingTier?: t.FadingTier;
  /** Provider-observed instruction overhead from the pruner's best-variance turn. */
  resolvedInstructionOverhead?: number;
  private _pendingOriginalToolContent?: Map<number, string>;
  private pendingOriginalToolContentChars = 0;
  /** Provider-bound projection for this Run; graph messages remain canonical. */
  private providerProjectedMessages?: BaseMessage[];
  /** Canonical object identities corresponding to the projected slots. */
  private providerProjectionSources?: BaseMessage[];
  /** Without image input, the image-free history the pruner rewrites the projection from. */
  private providerProjectionCanonical?: BaseMessage[];
  /** Canonical messages by ID, used to distinguish identity replay from replacement. */
  private providerProjectionSourcesById?: Map<string, BaseMessage>;
  /** Conservative counts retained by canonical identity across a rebuild. */
  private providerProjectionRecountFloors?: WeakMap<BaseMessage, number>;
  /** Recount after discarding a projection whose token map contains capped sizes. */
  private providerProjectionRequiresRecount = false;
  /** Pre-masking tool content keyed by message index, consumed by the summarize node. */
  get pendingOriginalToolContent(): Map<number, string> | undefined {
    return this._pendingOriginalToolContent;
  }
  set pendingOriginalToolContent(value: Map<number, string> | undefined) {
    this._pendingOriginalToolContent = value;
    this.pendingOriginalToolContentChars = 0;
    if (value != null) {
      for (const content of value.values()) {
        this.pendingOriginalToolContentChars += content.length;
      }
      this.enforcePendingOriginalContentCap();
    }
  }

  /** Total instruction overhead: system message + tool schemas + summary carried as a message. */
  get instructionTokens(): number {
    const summaryOverhead =
      this._summaryLocation === 'user_message' || this.summaryAsMessage
        ? this.summaryTokenCount
        : 0;
    return (
      this.systemMessageTokens +
      this.dynamicInstructionTokens +
      this.toolSchemaTokens +
      summaryOverhead
    );
  }
  /** The amount of time that should pass before another consecutive API call */
  streamBuffer?: number;
  /** Last stream call timestamp for rate limiting */
  lastStreamCall?: number;
  /** Tools available to this agent */
  tools?: t.GraphTools;
  /** Graph-managed tools (e.g., handoff tools created by MultiAgentGraph) that bypass event-driven dispatch */
  graphTools?: t.GraphTools;
  /** Tool map for this agent */
  toolMap?: t.ToolMap;
  /**
   * Tool definitions registry (includes deferred and programmatic tool metadata).
   * Used for tool search and programmatic tool calling.
   */
  toolRegistry?: t.LCToolRegistry;
  /** Run-scoped backend used to identify auto-bound programmatic runners. */
  private toolExecution?: t.ToolExecutionConfig;
  /**
   * Serializable tool definitions for event-driven execution.
   * When provided, ToolNode operates in event-driven mode.
   */
  toolDefinitions?: t.LCTool[];
  /** Binds the `call_tool` dispatcher (`AgentInputs.toolDispatch`). */
  toolDispatch: false | t.ToolDispatchOptions = false;
  /** As the host passed them; `getToolNameAliases` keeps the safe ones. */
  private toolNameAliases?: readonly t.ToolNameAlias[];
  /** Set of tool names discovered via tool search (to be loaded) */
  discoveredToolNames: Set<string> = new Set();
  /** Definitions added by tool results during this run, in the order they arrived. */
  private toolAdditions = new Map<string, t.LCTool>();
  /** The agent's own definitions and registry, restored when a new run starts. */
  private configuredTools?: Pick<
    AgentContext,
    'toolDefinitions' | 'toolRegistry'
  >;
  /** Original AgentInputs used to create this context — used for self-spawn subagent resolution. */
  _sourceInputs?: t.AgentInputs;
  /** Subagent configurations for hierarchical delegation. */
  subagentConfigs?: t.SubagentConfigEntry[];
  /** Maximum subagent nesting depth. */
  maxSubagentDepth?: number;
  /** Instructions for this agent */
  instructions?: string;
  /** Additional instructions for this agent */
  additionalInstructions?: string;
  /** Per-conversation instructions kept at a fixed position after `instructions` */
  conversationInstructions?: string;
  /** Reasoning key for this agent */
  reasoningKey: 'reasoning_content' | 'reasoning' = 'reasoning_content';
  /** Inline `<think>` / `<thinking>` detection for the current model attempt */
  inlineText?: InlineTextState;
  /** Token type switch state */
  tokenTypeSwitch?: 'reasoning' | 'content';
  /** Tracks how many reasoning→text transitions have occurred (ensures unique post-reasoning step keys) */
  reasoningTransitionCount = 0;
  /** Streamed reasoning carries signed provider blocks (`provider_replay`). */
  providerReasoningReplay = false;
  /** Current token type being processed */
  currentTokenType: ContentTypes.TEXT | ContentTypes.THINK = ContentTypes.TEXT;
  /** Whether tools should end the workflow */
  toolEnd: boolean = false;
  /** Cached system runnable (created lazily) */
  private cachedSystemRunnable?: Runnable<
    BaseMessage[],
    (BaseMessage | SystemMessage)[],
    RunnableConfig<Record<string, unknown>>
  >;
  private applySystemMessages?: (
    messages: BaseMessage[],
    resolvedCoalesceOptions?: CoalesceAdjacentUserTurnsOptions | null
  ) => (BaseMessage | SystemMessage)[];
  /** Whether system runnable needs rebuild (set when discovered tools change) */
  private systemRunnableStale: boolean = true;
  /** Promise for token calculation initialization */
  tokenCalculationPromise?: Promise<void>;
  /** Format content blocks as strings (for legacy compatibility) */
  useLegacyContent: boolean = false;
  /** `false` when this agent's model cannot read images (see `AgentInputs.vision`) */
  vision?: boolean;
  /** Limits for artifacts that stay in later requests (see `AgentInputs.keepArtifacts`) */
  private keepArtifacts?: t.KeepArtifactsConfig;
  /** A provider refused a request that repeated artifacts, so this run repeats none. */
  private repeatedArtifactsRefused: boolean = false;
  /** Enables graph-level summarization for this agent */
  summarizationEnabled?: boolean;
  /** Summarize-only run: request a summary on the first model step and end after it */
  summarizeOnly?: boolean;
  /** Whether the summarize-only run has already issued its one request */
  private _manualSummarizationRequested: boolean = false;
  /** Summarization runtime settings used by graph pruning hooks */
  summarizationConfig?: t.SummarizationConfig;
  /** Host-supplied advisory guidance consumed only when compaction runs. */
  compactionSemanticIndex?: t.CompactionSemanticIndex;
  /** Current summary text produced by the summarize node, integrated into system message */
  private summaryText?: string;
  /** Token count of the current summary (tracked for token accounting) */
  private summaryTokenCount: number = 0;
  /**
   * Where the summary should be injected:
   * - `'system_prompt'`: cross-run summary, included in the dynamic system tail
   * - `'user_message'`: mid-run compaction, injected as HumanMessage on clean slate
   * - `'none'`: no summary present
   * With `conversation_instructions` both kinds are injected as the same
   * message right after the system message (see `summaryAsMessage`).
   */
  private _summaryLocation: 'system_prompt' | 'user_message' | 'none' = 'none';
  /** Whether a mid-run summary must appear before every retained message. */
  private summaryPrecedesMessages: boolean = false;
  /**
   * Durable summary that survives reset() calls. Set from initialSummary
   * during fromConfig() and updated by setSummary() so that the latest
   * summary (whether cross-run or intra-run) is always restored after
   * processStream's resetValues() cycle.
   */
  private _durableSummaryText?: string;
  private _durableSummaryTokenCount: number = 0;
  private durableSummaryPrecedesMessages: boolean = false;
  /** Number of summarization cycles that have occurred for this agent context */
  private _summaryVersion: number = 0;
  /** Whether this run compacted canonical history and reset its fading tier. */
  private _fadingTierReset: boolean = false;
  /**
   * Message count at the time summarization was last triggered.
   * Used to prevent re-summarizing the same unchanged message set.
   * Summarization is allowed to fire again only when new messages appear.
   */
  private _lastSummarizationMsgCount: number = 0;
  /**
   * Consecutive summarization attempts that produced no usable summary.
   * An empty or failed summary leaves the message set exactly as it was, so
   * the next prune cycle would ask again on identical state. Cleared by
   * `setSummary` and by `reset()`.
   */
  private _summarizationFailures: number = 0;
  /**
   * Forced compactions performed after a provider rejected a prompt as too
   * large. Bounds the recovery loop so a model that keeps refusing cannot
   * make the run compact indefinitely.
   */
  private _overflowRecoveryAttempts: number = 0;
  /**
   * Budget in force before the first overflow correction of the current run.
   * Recorded so `reset()` can undo the correction for the next run without
   * disturbing a `maxContextTokens` that no correction ever touched.
   */
  private _preOverflowMaxContextTokens?: number;
  /**
   * Provider-space headroom the pruner leaves for wire formatting it cannot
   * see. Grown only by a local pre-invoke overflow and cleared with the rest
   * of the run's overflow state.
   */
  private _formattingReserveTokens: number = 0;
  private correctedContextBudgetMode?: t.ContextBudgetMode;

  get summarizationBudgetMode(): t.ContextBudgetMode {
    return (
      this.correctedContextBudgetMode ??
      this.summarizationConfig?.contextBudgetMode ??
      'input'
    );
  }
  /**
   * Prompt size, normalized into the local counter's uncalibrated units, at
   * the last overflow correction. Keeping both measurements in the same units
   * lets a later overflow prove whether compaction changed anything even when
   * the provider observation updated calibration between attempts.
   */
  private _lastOverflowPromptTokens?: number;
  /**
   * Handoff context when this agent receives control via handoff.
   * Contains source and parallel execution info for system message context.
   */
  handoffContext?: {
    /** Source agent that transferred control */
    sourceAgentName: string;
    /** Names of sibling agents executing in parallel (empty if sequential) */
    parallelSiblings: string[];
  };

  constructor({
    agentId,
    endpoint,
    codeSessionKey,
    name,
    provider,
    clientOptions,
    langfuse,
    maxContextTokens,
    streamBuffer,
    tokenCounter,
    tools,
    toolMap,
    toolRegistry,
    toolExecution,
    toolDefinitions,
    instructions,
    additionalInstructions,
    conversationInstructions,
    reasoningKey,
    toolEnd,
    instructionTokens,
    useLegacyContent,
    vision,
    keepArtifacts,
    discoveredTools,
    summarizationEnabled,
    summarizeOnly,
    summarizationConfig,
    compactionSemanticIndex,
    contextPruningConfig,
    maxToolResultChars,
  }: {
    agentId: string;
    endpoint?: string;
    codeSessionKey?: string;
    name?: string;
    provider: t.ProviderName;
    clientOptions?: t.ClientOptions;
    langfuse?: t.LangfuseConfig;
    maxContextTokens?: number;
    streamBuffer?: number;
    tokenCounter?: t.TokenCounter;
    tools?: t.GraphTools;
    toolMap?: t.ToolMap;
    toolRegistry?: t.LCToolRegistry;
    toolExecution?: t.ToolExecutionConfig;
    toolDefinitions?: t.LCTool[];
    instructions?: string;
    additionalInstructions?: string;
    conversationInstructions?: string;
    reasoningKey?: 'reasoning_content' | 'reasoning';
    toolEnd?: boolean;
    instructionTokens?: number;
    useLegacyContent?: boolean;
    vision?: boolean;
    keepArtifacts?: t.KeepArtifactsConfig;
    discoveredTools?: string[];
    summarizationEnabled?: boolean;
    summarizeOnly?: boolean;
    summarizationConfig?: t.SummarizationConfig;
    compactionSemanticIndex?: t.CompactionSemanticIndex;
    contextPruningConfig?: t.ContextPruningConfig;
    maxToolResultChars?: number;
  }) {
    this.agentId = agentId;
    this.endpoint = endpoint ?? provider;
    this.codeSessionKey = codeSessionKey;
    this.name = name;
    this.provider = provider;
    this.clientOptions = clientOptions;
    this.langfuse = langfuse;
    this.maxContextTokens = maxContextTokens;
    this.streamBuffer = streamBuffer;
    this.tokenCounter = tokenCounter;
    this.contextPressureTokenCounts =
      tokenCounter != null && isTokenCounterCacheCompatible(tokenCounter)
        ? createExactTokenCountCache(tokenCounter)
        : undefined;
    this.tools = filterToolsByLocalAllowlist(tools, toolExecution);
    this.toolMap = toolMap;
    this.toolRegistry = resolveLocalToolRegistry({
      toolRegistry,
      toolExecution,
    });
    this.toolExecution = toolExecution;
    this.toolDefinitions = this.filterAllowedDefinitions(toolDefinitions);
    this.instructions = instructions;
    this.additionalInstructions = additionalInstructions;
    this.conversationInstructions = conversationInstructions;
    if (reasoningKey) {
      this.reasoningKey = reasoningKey;
    }
    if (toolEnd !== undefined) {
      this.toolEnd = toolEnd;
    }
    if (instructionTokens !== undefined) {
      this.systemMessageTokens = instructionTokens;
    }

    this.useLegacyContent = useLegacyContent ?? false;
    this.vision = vision;
    this.keepArtifacts = keepArtifacts;
    this.summarizationEnabled = summarizationEnabled;
    this.summarizeOnly = summarizeOnly;
    this.summarizationConfig = summarizationConfig;
    if (compactionSemanticIndex != null) {
      this.compactionSemanticIndex = snapshotCompactionSemanticIndex(
        compactionSemanticIndex
      );
    }
    this.contextPruningConfig = contextPruningConfig;
    this.maxToolResultChars = maxToolResultChars;

    if (discoveredTools && discoveredTools.length > 0) {
      for (const toolName of discoveredTools) {
        this.discoveredToolNames.add(toolName);
      }
    }
  }

  /** Applies the run's local tool allowlist to schema-only definitions. */
  private filterAllowedDefinitions(
    definitions: t.LCTool[] | undefined
  ): t.LCTool[] | undefined {
    return filterToolsByLocalAllowlist(
      definitions as t.GraphTools | undefined,
      this.toolExecution
    ) as t.LCTool[] | undefined;
  }

  /** Builds the caller boundary and schemas for programmatic-only tools. */
  private buildProgrammaticOnlyToolsInstructions(): string {
    const programmaticTools = this.getProgrammaticToolInstructionTargets();
    if (programmaticTools.length === 0) return '';
    const directProgrammaticTools = programmaticTools.filter(
      (tool) => tool.executesDirectly
    );
    const eventProgrammaticTools = programmaticTools.filter(
      (tool) => !tool.executesDirectly
    );
    const groups: Array<{
      tools: ProgrammaticToolInstructionTarget[];
      capabilities: CallerCapabilityProjection;
      label: string;
    }> = [];
    if (directProgrammaticTools.length > 0) {
      groups.push({
        tools: directProgrammaticTools,
        capabilities: this.getDirectProgrammaticCapabilityProjection(),
        label: 'Direct programmatic runners',
      });
    }
    if (eventProgrammaticTools.length > 0) {
      groups.push({
        tools: eventProgrammaticTools,
        capabilities: this.getCallerCapabilityProjection(),
        label: 'Event-dispatched programmatic runners',
      });
    }
    if (groups.length === 0) {
      return '';
    }
    const showGroupLabels = groups.length > 1;
    return (
      '\n\n## Programmatic Tool Calling' +
      groups
        .map(
          ({ tools, capabilities, label }) =>
            (showGroupLabels ? `\n\n### ${label}` : '') +
            this.buildProgrammaticToolGroupInstructions(tools, capabilities)
        )
        .join('')
    );
  }

  private buildProgrammaticToolGroupInstructions(
    programmaticTools: ProgrammaticToolInstructionTarget[],
    capabilities: CallerCapabilityProjection
  ): string {
    const programmaticOnlyTools = capabilities.codeExecutionOnlyTools;
    const programmaticToolNames = capabilities.codeExecutionTools.map(
      (toolDef) => toolDef.name
    );
    const directOnlyToolNames = capabilities.directOnlyTools
      .map((toolDef) => toolDef.name)
      .filter((name) => !isProgrammaticControlTool(name));

    const programmaticRunnerNames = programmaticTools
      .map((tool) => `\`${tool.name}\``)
      .join(' or ');
    const quotedProgrammaticNames =
      programmaticToolNames.length > 0
        ? programmaticToolNames.map((name) => `\`${name}\``).join(', ')
        : 'none';
    const directOnlyBoundary =
      directOnlyToolNames.length > 0
        ? `\nCall these tools directly; never list them in the \`tool_manifest\` or reference them inside ${programmaticRunnerNames}: ${directOnlyToolNames
          .map((name) => `\`${name}\``)
          .join(
            ', '
          )}. Every ${programmaticRunnerNames} call must include a \`tool_manifest\` containing the registered names or sandbox names used by its code; the manifest is validated before execution starts.`
        : '';
    const runtimes = new Set(
      programmaticTools.flatMap((tool) => tool.runtimes)
    );
    const identifierOwners = new Map<string, string | null>();
    for (const runtime of runtimes) {
      const normalizeIdentifier =
        runtime === 'Bash'
          ? normalizeToBashIdentifier
          : normalizeToPythonIdentifier;
      for (const toolDefs of [
        capabilities.codeExecutionTools,
        capabilities.directOnlyTools,
      ]) {
        for (const toolDef of toolDefs) {
          const key = `${runtime}:${normalizeIdentifier(toolDef.name)}`;
          const owner = identifierOwners.get(key);
          identifierOwners.set(
            key,
            owner === undefined || owner === toolDef.name ? toolDef.name : null
          );
        }
      }
    }
    const sandboxNames: string[] = [];
    const collidingNames: string[] = [];
    for (const toolDef of capabilities.codeExecutionTools) {
      const names: string[] = [];
      const collisions: string[] = [];
      for (const runtime of runtimes) {
        const identifier =
          runtime === 'Bash'
            ? normalizeToBashIdentifier(toolDef.name)
            : normalizeToPythonIdentifier(toolDef.name);
        if (identifier === toolDef.name) {
          continue;
        }
        if (identifierOwners.get(`${runtime}:${identifier}`) !== toolDef.name) {
          collisions.push(`${runtime} code \`${identifier}\``);
        } else {
          names.push(`${runtime} \`${identifier}\``);
        }
      }
      if (names.length > 0) {
        sandboxNames.push(`- \`${toolDef.name}\`: ${names.join('; ')}`);
      }
      if (collisions.length > 0) {
        collidingNames.push(`- \`${toolDef.name}\`: ${collisions.join('; ')}`);
      }
    }
    const sandboxNameGuidance =
      sandboxNames.length === 0
        ? ''
        : '\n\nUse sandbox names in both code and `tool_manifest` for the tools below; registered names are also accepted in `tool_manifest`:\n' +
          sandboxNames.join('\n');
    const collidingNameGuidance =
      collidingNames.length === 0
        ? ''
        : '\n\nFor colliding sandbox names, use registered names in `tool_manifest` and sandbox names in code. Select only one tool per sandbox name:\n' +
          collidingNames.join('\n');
    const boundary =
      '\n\n' +
      `Only these tools may be invoked inside ${programmaticRunnerNames}: ${quotedProgrammaticNames}.` +
      directOnlyBoundary +
      sandboxNameGuidance +
      collidingNameGuidance;

    if (programmaticOnlyTools.length === 0) {
      return boundary;
    }

    const toolDescriptions = programmaticOnlyTools
      .map((tool) => {
        let desc = `- **${tool.name}**`;
        if (tool.description != null && tool.description !== '') {
          desc += `: ${tool.description}`;
        }
        if (tool.parameters) {
          desc += `\n  Parameters: ${JSON.stringify(tool.parameters, null, 2).replace(/\n/g, '\n  ')}`;
        }
        return desc;
      })
      .join('\n\n');

    return (
      boundary +
      '\n\n### Programmatic-Only Tools\n\n' +
      `The following tools are available exclusively through ${programmaticRunnerNames}. ` +
      `You cannot call these tools directly; instead, ${programmaticTools
        .map(
          (tool) =>
            `use \`${tool.name}\` with ${tool.codeGuidance} that invokes them`
        )
        .join(', or ')}.\n\n` +
      toolDescriptions
    );
  }

  private getProgrammaticToolInstructionTargets(): ProgrammaticToolInstructionTarget[] {
    const targets: ProgrammaticToolInstructionTarget[] = [];
    if (
      this.hasBoundTool(Constants.BASH_PROGRAMMATIC_TOOL_CALLING) ||
      isProgrammaticRunnerAutoBound(
        Constants.BASH_PROGRAMMATIC_TOOL_CALLING,
        this.toolExecution
      )
    ) {
      targets.push({
        name: Constants.BASH_PROGRAMMATIC_TOOL_CALLING,
        codeGuidance: 'Bash code',
        runtimes: ['Bash'],
        executesDirectly: this.isProgrammaticRunnerDirectlyBound(
          Constants.BASH_PROGRAMMATIC_TOOL_CALLING
        ),
      });
    }

    if (
      this.hasBoundTool(Constants.PROGRAMMATIC_TOOL_CALLING) ||
      isProgrammaticRunnerAutoBound(
        Constants.PROGRAMMATIC_TOOL_CALLING,
        this.toolExecution
      )
    ) {
      const localDefault =
        this.toolExecution?.engine === 'local' ||
        this.toolExecution?.engine === 'cloudflare-sandbox';
      targets.push({
        name: Constants.PROGRAMMATIC_TOOL_CALLING,
        codeGuidance: localDefault
          ? 'Bash code by default, or set `lang: "py"` to use Python code'
          : 'Python code',
        runtimes: localDefault ? ['Bash', 'Python'] : ['Python'],
        executesDirectly: this.isProgrammaticRunnerDirectlyBound(
          Constants.PROGRAMMATIC_TOOL_CALLING
        ),
      });
    }

    return targets;
  }

  /** Whether ToolNode executes this runner in-process instead of via an event. */
  private isProgrammaticRunnerDirectlyBound(name: string): boolean {
    return (
      isProgrammaticRunnerResolvedDirectly(
        name,
        this.toolExecution,
        this.toolDefinitions?.some((toolDef) => toolDef.name === name) === true
      ) ||
      this.graphTools?.some((tool) => 'name' in tool && tool.name === name) ===
        true
    );
  }

  /** Mirrors ToolNode's executable implementation gate for direct runners. */
  private getDirectProgrammaticCapabilityProjection(): CallerCapabilityProjection {
    const implementationNames = new Set<string>();
    const isEventDriven = (this.toolDefinitions?.length ?? 0) > 0;
    const resolverInputNames = new Set<string>();
    if (isEventDriven) {
      for (const toolDef of this.toolDefinitions ?? []) {
        resolverInputNames.add(toolDef.name);
      }
    } else {
      for (const tool of (this.tools as t.GenericTool[] | undefined) ?? []) {
        if ('name' in tool && typeof tool.name === 'string') {
          implementationNames.add(tool.name);
          resolverInputNames.add(tool.name);
        }
      }
    }
    for (const tool of (this.graphTools as t.GenericTool[] | undefined) ?? []) {
      if ('name' in tool && typeof tool.name === 'string') {
        implementationNames.add(tool.name);
        resolverInputNames.add(tool.name);
      }
    }
    for (const name of resolveLocalImplementationNames(
      resolverInputNames,
      this.toolExecution
    )) {
      implementationNames.add(name);
    }
    const activeCapabilities = this.getCallerCapabilityProjection();
    const executableCapabilities = resolveCallerCapabilityProjection(
      mergeCallerCapabilityDefinitions(
        this.toolDefinitions,
        this.toolRegistry?.values()
      ),
      (toolDef) =>
        implementationNames.has(toolDef.name) &&
        isToolDefinitionActive(toolDef, this.discoveredToolNames)
    );
    return {
      directTools: activeCapabilities.directTools,
      directOnlyTools: activeCapabilities.directOnlyTools,
      codeExecutionTools: executableCapabilities.codeExecutionTools,
      codeExecutionOnlyTools: executableCapabilities.codeExecutionOnlyTools,
    };
  }

  private hasBoundTool(name: string): boolean {
    return (
      this.getToolsForBinding()?.some(
        (tool) => 'name' in tool && tool.name === name
      ) === true
    );
  }

  /**
   * Gets the system runnable, creating it lazily if needed.
   * Includes stable instructions, dynamic additional instructions, and
   * programmatic-only tools documentation.
   * Only rebuilds when marked stale (via markToolsAsDiscovered).
   */
  get systemRunnable():
    | Runnable<
        BaseMessage[],
        (BaseMessage | SystemMessage)[],
        RunnableConfig<Record<string, unknown>>
      >
    | undefined {
    if (!this.systemRunnableStale && this.cachedSystemRunnable !== undefined) {
      return this.cachedSystemRunnable;
    }

    this.cachedSystemRunnable = this.buildSystemRunnable({
      stableInstructions: this.buildStableInstructionsString(),
      conversationInstructions: this.conversationInstructions ?? '',
      dynamicInstructions: this.buildDynamicInstructionsString(),
    });
    this.systemRunnableStale = false;
    return this.cachedSystemRunnable;
  }

  /**
   * Returns `systemRunnable` bound to alternation options already resolved
   * from the serving model (`null` disables strict alternation explicitly).
   */
  getSystemRunnable(
    coalesceOptions: CoalesceAdjacentUserTurnsOptions | null
  ):
    | Runnable<
        BaseMessage[],
        (BaseMessage | SystemMessage)[],
        RunnableConfig<Record<string, unknown>>
      >
    | undefined {
    if (this.systemRunnable == null || this.applySystemMessages == null) {
      return undefined;
    }
    const apply = this.applySystemMessages;
    return markProviderTextInput(
      RunnableLambda.from((messages: BaseMessage[]) =>
        apply(messages, coalesceOptions)
      )
    ).withConfig({ runName: 'prompt' });
  }

  /**
   * Explicitly initializes the system runnable.
   * Call this before async token calculation to ensure system message tokens are counted first.
   */
  initializeSystemRunnable(): void {
    if (this.systemRunnableStale || this.cachedSystemRunnable === undefined) {
      this.cachedSystemRunnable = this.buildSystemRunnable({
        stableInstructions: this.buildStableInstructionsString(),
        conversationInstructions: this.conversationInstructions ?? '',
        dynamicInstructions: this.buildDynamicInstructionsString(),
      });
      this.systemRunnableStale = false;
    }
  }

  /**
   * Builds the cacheable instructions string (without creating SystemMessage).
   * Includes agent identity preamble and handoff context when available.
   */
  private buildStableInstructionsString(): string {
    const parts: string[] = [];

    const identityPreamble = this.buildIdentityPreamble();
    if (identityPreamble) {
      parts.push(identityPreamble);
    }

    if (this.instructions != null && this.instructions !== '') {
      parts.push(this.instructions);
    }

    const programmaticToolsDoc = this.buildProgrammaticOnlyToolsInstructions();
    if (programmaticToolsDoc) {
      parts.push(programmaticToolsDoc);
    }

    return parts.join('\n\n');
  }

  /**
   * With `conversation_instructions` the summary is its own message right
   * after the system message, rendered the same way whether it came from a
   * compaction in this run or from `initialSummary`, so the requests after a
   * compaction and the next run share their prefix. Hosts that do not pass
   * the field keep the earlier placement.
   */
  private get summaryAsMessage(): boolean {
    return this.conversationInstructions != null;
  }

  /**
   * Builds the dynamic system-tail string (without creating SystemMessage).
   * Keep this out of prompt-cache-marked content so volatile context does not
   * invalidate the stable prefix.
   */
  private buildDynamicInstructionsString(): string {
    const parts: string[] = [];

    if (
      this.additionalInstructions != null &&
      this.additionalInstructions !== ''
    ) {
      parts.push(this.additionalInstructions);
    }

    // Cross-run summary: include in the system tail so the model has context
    // from the prior run without invalidating the cacheable prefix. Mid-run
    // summaries are injected as a HumanMessage on the post-compaction clean
    // slate instead (see buildSystemRunnable).
    if (
      !this.summaryAsMessage &&
      this._summaryLocation === 'system_prompt' &&
      this.summaryText != null &&
      this.summaryText !== ''
    ) {
      parts.push('## Conversation Summary\n\n' + this.summaryText);
    }

    return parts.join('\n\n');
  }

  /**
   * Builds the agent identity preamble including handoff context if present.
   * This helps the agent understand its role in the multi-agent workflow.
   */
  private buildIdentityPreamble(): string {
    if (!this.handoffContext) return '';

    const displayName = this.name ?? this.agentId;
    const { sourceAgentName, parallelSiblings } = this.handoffContext;
    const isParallel = parallelSiblings.length > 0;

    const lines: string[] = [];
    lines.push('## Multi-Agent Workflow');
    lines.push(
      `You are "${displayName}", transferred from "${sourceAgentName}".`
    );

    if (isParallel) {
      lines.push(`Running in parallel with: ${parallelSiblings.join(', ')}.`);
    }

    lines.push(
      'Execute only tasks relevant to your role. Routing is already handled if requested, unless you can route further.'
    );

    return lines.join('\n');
  }

  /**
   * Build system runnable from pre-built instructions string.
   * Only called when content has actually changed.
   */
  private buildSystemRunnable({
    stableInstructions,
    conversationInstructions,
    dynamicInstructions,
  }: {
    stableInstructions: string;
    conversationInstructions: string;
    dynamicInstructions: string;
  }):
    | Runnable<
        BaseMessage[],
        (BaseMessage | SystemMessage)[],
        RunnableConfig<Record<string, unknown>>
      >
    | undefined {
    const hasMidRunSummary =
      (this.summaryAsMessage || this._summaryLocation === 'user_message') &&
      this.hasSummary();

    if (
      !stableInstructions &&
      !conversationInstructions &&
      !dynamicInstructions &&
      !hasMidRunSummary
    ) {
      this.systemMessageTokens = 0;
      this.dynamicInstructionTokens = 0;
      this.applySystemMessages = undefined;
      return undefined;
    }

    const promptCacheProvider = this.getPromptCacheProvider();
    const anchorsOnUser = this.anchorsPromptCacheOnUser(promptCacheProvider);
    /**
     * Bedrock reads `tools`, `system` and `messages` in that order, so text after the
     * last system checkpoint sits in front of the whole history and a changing tail
     * there misses every message checkpoint. With prompt caching the tail moves behind
     * the history, as for Anthropic, even without stable instructions: per-turn text
     * left in the system message would invalidate the cached prefix on every turn.
     */
    const bedrockCache = this.hasBedrockPromptCache();
    const shouldMoveDynamicInstructions =
      (promptCacheProvider != null || bedrockCache) &&
      dynamicInstructions !== '';
    const movedBedrockTail = bedrockCache && shouldMoveDynamicInstructions;
    const buildSystem = (
      markConversation: boolean
    ): SystemMessage | undefined =>
      this.buildSystemMessage({
        stableInstructions,
        conversationInstructions,
        dynamicInstructions,
        promptCacheProvider,
        shouldMoveDynamicInstructions,
        markConversation,
      });
    const systemMessage = buildSystem(true);

    if (this.tokenCounter) {
      this.systemMessageTokens = systemMessage
        ? this.tokenCounter(systemMessage)
        : 0;
      this.dynamicInstructionTokens = shouldMoveDynamicInstructions
        ? this.tokenCounter(new HumanMessage(dynamicInstructions))
        : 0;
    }

    const apply = (
      messages: BaseMessage[],
      resolvedCoalesceOptions?: CoalesceAdjacentUserTurnsOptions | null
    ): (BaseMessage | SystemMessage)[] => {
      // Build the non-system portion (summary + conversation), then apply
      // cache markers separately so addCacheControl doesn't strip the
      // SystemMessage's own cache_control breakpoint set above.
      const summaryMessageFirst = this.summaryAsMessage && this.hasSummary();
      const hasSummaryBody =
        !this.summaryAsMessage &&
        this._summaryLocation === 'user_message' &&
        this.hasSummary();

      const coalesceOptions =
        resolvedCoalesceOptions === undefined
          ? resolveAlternationOptions(
            this.provider,
            { clientOptions: this.clientOptions },
            this.useLegacyContent
          )
          : (resolvedCoalesceOptions ?? undefined);

      if (anchorsOnUser) {
        let body = [
          ...(summaryMessageFirst
            ? [this.buildSummaryHumanMessage(undefined)]
            : []),
          ...this.buildUserAnchoredPromptCacheBody({
            messages,
            dynamicInstructions: shouldMoveDynamicInstructions
              ? dynamicInstructions
              : '',
            hasSummaryBody,
            ttl: this.getPromptCacheTtl(promptCacheProvider),
          }),
        ];
        if (coalesceOptions != null) {
          body = coalesceAdjacentUserTurns(body, coalesceOptions);
        }
        return systemMessage ? [systemMessage, ...body] : body;
      }

      const bodyWithSummary =
        hasSummaryBody && promptCacheProvider == null && !movedBedrockTail
          ? [this.buildSummaryHumanMessage(promptCacheProvider), ...messages]
          : messages;
      const dynamicTail = this.buildPromptCacheDynamicTail({
        dynamicInstructions,
        hasSummaryBody,
        promptCacheProvider:
          promptCacheProvider ??
          (movedBedrockTail ? Providers.BEDROCK : undefined),
        shouldMoveDynamicInstructions,
      });
      let body = this.buildBodyWithPromptCacheDynamicTail(
        bodyWithSummary,
        dynamicTail,
        promptCacheProvider
      );

      if (
        promptCacheProvider != null &&
        dynamicTail.length === 0 &&
        (body.length >= 2 ||
          (body.length === 1 && hasVolatileCacheBlock(body[0])))
      ) {
        body = addTailCacheControl(
          body,
          this.getPromptCacheTtl(promptCacheProvider)
        );
      }

      if (summaryMessageFirst) {
        body = [this.buildSummaryHumanMessage(undefined), ...body];
      }
      // The conversation block gets a breakpoint only while one is left after
      // tools, the stable block and the markers already in the body.
      const toolPoints = bedrockCache
        ? Number(
          supportsBedrockToolCache(
            (this.clientOptions as { model?: string } | undefined)?.model
          )
        )
        : 1;
      const stablePoints = stableInstructions !== '' ? 1 : 0;
      const markers = countMarkedBlocks(
        body,
        bedrockCache ? 'cachePoint' : 'cache_control'
      );
      const room =
        MAX_PROMPT_CACHE_BREAKPOINTS - toolPoints - stablePoints - markers;
      const system = room >= 1 ? systemMessage : buildSystem(false);
      /**
       * A system message in the history can carry its own checkpoint beside the Graph's two. The
       * tools' point gives way to the stable one before a message point does (`yieldToolCachePoint`):
       * the stable point's prefix reads the tools back too.
       */
      const excess =
        stablePoints +
        markers -
        MAX_PROMPT_CACHE_BREAKPOINTS +
        (stablePoints > 0 ? 0 : toolPoints);
      if (bedrockCache && excess > 0) {
        body = dropEarliestCachePoints(body, excess);
      }
      if (coalesceOptions != null) {
        body = coalesceAdjacentUserTurns(body, coalesceOptions);
      }
      return system ? [system, ...body] : body;
    };

    this.applySystemMessages = apply;
    return markProviderTextInput(
      RunnableLambda.from((messages: BaseMessage[]) => apply(messages))
    ).withConfig({ runName: 'prompt' });
  }

  private buildSummaryHumanMessage(
    promptCacheProvider: PromptCacheProvider | undefined
  ): HumanMessage {
    const wrappedSummary = buildSummaryCarrierText(this.summaryText as string);

    if (promptCacheProvider !== Providers.ANTHROPIC) {
      return new HumanMessage(wrappedSummary);
    }

    return new HumanMessage({
      content: [
        {
          type: 'text',
          text: wrappedSummary,
          cache_control: buildAnthropicCacheControl(
            this.getPromptCacheTtl(Providers.ANTHROPIC)
          ),
        },
      ],
    });
  }

  private buildPromptCacheDynamicTail({
    dynamicInstructions,
    hasSummaryBody,
    promptCacheProvider,
    shouldMoveDynamicInstructions,
  }: {
    dynamicInstructions: string;
    hasSummaryBody: boolean;
    promptCacheProvider: PromptCacheProvider | Providers.BEDROCK | undefined;
    shouldMoveDynamicInstructions: boolean;
  }): BaseMessage[] {
    if (promptCacheProvider == null) {
      return [];
    }

    const dynamicTail = shouldMoveDynamicInstructions
      ? [new HumanMessage(dynamicInstructions)]
      : [];

    if (!hasSummaryBody) {
      return dynamicTail;
    }

    return [...dynamicTail, this.buildSummaryHumanMessage(undefined)];
  }

  private buildBodyWithPromptCacheDynamicTail(
    messages: BaseMessage[],
    tail: BaseMessage[],
    promptCacheProvider: PromptCacheProvider | undefined
  ): BaseMessage[] {
    if (tail.length === 0) {
      return messages;
    }

    const tailIndex =
      this._summaryLocation === 'user_message' && this.summaryPrecedesMessages
        ? 0
        : this.getPromptCacheDynamicTailIndex(messages, promptCacheProvider);
    const stablePrefix = messages.slice(0, tailIndex);
    const trailingMessages = messages.slice(tailIndex);
    if (this.hasBedrockPromptCache()) {
      // The opening message is not an anchor, as for Anthropic.
      const bedrockTtl = this.getBedrockPromptCacheTtl();
      /** Nova rejects a cache point on a tool result or a tool call. */
      const options = {
        excludeToolTurns: isNovaModelId(this.getBedrockModel()),
      };
      /**
       * The previous turn's moved tail sat before its question, so the prefix it cached ends
       * where its history ended. Marking that point again reads it back exactly: Nova has no
       * lookback, and Claude's reaches only 20 blocks behind the newer point.
       */
      const split = this.getPromptCacheDynamicTailIndex(
        stablePrefix,
        undefined
      );
      const anchored = split > 1 && split < stablePrefix.length;
      const body = [...stripBedrockCacheControl(stablePrefix.slice(0, 1))];
      const append = (messages: BaseMessage[]): void => {
        for (const message of messages) {
          body.push(message);
        }
      };
      append(
        addBedrockTailWithinWindow(
          stablePrefix.slice(1, anchored ? split : undefined),
          bedrockTtl,
          options
        )
      );
      if (anchored) {
        append(
          addBedrockTailCacheControl(
            stablePrefix.slice(split),
            bedrockTtl,
            options
          )
        );
      }
      append(tail);
      append(addBedrockTailCacheControl(trailingMessages, bedrockTtl, options));
      return body;
    }
    const ttl = this.getPromptCacheTtl(promptCacheProvider);
    const cacheablePrefix = this.addStablePromptCacheMarkers(stablePrefix, ttl);
    // Mark only the conversation suffix: marking the assembled body would strip
    // the stable-prefix breakpoint and could anchor an instruction-only carrier.
    const cacheableTrailingMessages = addTailCacheControl(
      trailingMessages,
      ttl
    );

    return [...cacheablePrefix, ...tail, ...cacheableTrailingMessages];
  }

  /**
   * OpenAI models behind OpenRouter read a cached prefix back only from a
   * system, user or tool breakpoint (observed in live probes; an assistant
   * breakpoint gives nothing to read), so their volatile context follows the
   * latest user message, which carries the conversation breakpoint.
   */
  private anchorsPromptCacheOnUser(
    promptCacheProvider: PromptCacheProvider | undefined
  ): boolean {
    if (promptCacheProvider !== Providers.OPENROUTER) {
      return false;
    }
    const model = (this.clientOptions as { model?: string } | undefined)?.model;
    return (
      typeof model === 'string' && model.toLowerCase().startsWith('openai/')
    );
  }

  private buildUserAnchoredPromptCacheBody({
    messages,
    dynamicInstructions,
    hasSummaryBody,
    ttl,
  }: {
    messages: BaseMessage[];
    dynamicInstructions: string;
    hasSummaryBody: boolean;
    ttl?: PromptCacheTtl;
  }): BaseMessage[] {
    const summary = hasSummaryBody
      ? [this.buildSummaryHumanMessage(undefined)]
      : [];
    const dynamic =
      dynamicInstructions !== '' ? [new HumanMessage(dynamicInstructions)] : [];
    const anchorIndex = findLastIndex(messages, isUserMessage);

    if (anchorIndex < 0) {
      return [
        ...summary,
        ...this.markPromptCacheTail(messages, ttl),
        ...dynamic,
      ];
    }

    const summaryFirst = this.summaryPrecedesMessages;
    return [
      ...(summaryFirst ? summary : []),
      ...stripAnthropicCacheControl(messages.slice(0, anchorIndex)),
      ...(!summaryFirst ? summary : []),
      ...addTailCacheControl([messages[anchorIndex]], ttl),
      ...dynamic,
      ...this.markPromptCacheTail(messages.slice(anchorIndex + 1), ttl),
    ];
  }

  /**
   * Marks the last message these models can read a cached prefix back from.
   * Assistant breakpoints give them nothing to read, so the marker passes
   * over assistant messages, such as a predecessor agent's reply before a
   * handoff cue, and a tail with nothing else to mark carries none.
   */
  private markPromptCacheTail(
    messages: BaseMessage[],
    ttl?: PromptCacheTtl
  ): BaseMessage[] {
    const stripped = stripAnthropicCacheControl(messages);
    for (let index = stripped.length - 1; index >= 0; index--) {
      if (stripped[index].getType() === 'ai') {
        continue;
      }
      const [marked] = addTailCacheControl([stripped[index]], ttl);
      if (hasCacheMarker(marked)) {
        return [
          ...stripped.slice(0, index),
          marked,
          ...stripped.slice(index + 1),
        ];
      }
    }
    return stripped;
  }

  private getPromptCacheDynamicTailIndex(
    messages: BaseMessage[],
    promptCacheProvider: PromptCacheProvider | undefined
  ): number {
    const lastIndex = messages.length - 1;

    if (lastIndex < 0) {
      return 0;
    }

    if (promptCacheProvider === Providers.OPENROUTER && messages.length === 1) {
      return messages.length;
    }

    for (let index = lastIndex; index >= 0; index--) {
      if (messages[index].getType() === 'human') {
        if (promptCacheProvider === Providers.OPENROUTER && index === 0) {
          return 1;
        }
        return index;
      }
    }

    return messages.length;
  }

  private addStablePromptCacheMarkers(
    messages: BaseMessage[],
    ttl?: PromptCacheTtl
  ): BaseMessage[] {
    // Reserve the other three breakpoints for tools, system, and conversation tail.
    // The opening message is not an anchor, including when it has inherited markers.
    const openingMessage = stripAnthropicCacheControl(messages.slice(0, 1));
    return [
      ...openingMessage,
      ...addCacheControlToStablePrefixMessages(messages.slice(1), 1, ttl),
    ];
  }

  private getPromptCacheProvider(): PromptCacheProvider | undefined {
    if (this.provider === Providers.ANTHROPIC) {
      const anthropicOptions = this.clientOptions as
        | t.AnthropicClientOptions
        | undefined;
      return anthropicOptions?.promptCache === true
        ? Providers.ANTHROPIC
        : undefined;
    }

    if (this.provider === Providers.OPENROUTER) {
      const openRouterOptions = this.clientOptions as
        | t.ProviderOptionsMap[Providers.OPENROUTER]
        | undefined;
      return openRouterOptions?.promptCache === true
        ? Providers.OPENROUTER
        : undefined;
    }

    return undefined;
  }

  private hasBedrockPromptCache(): boolean {
    if (this.provider !== Providers.BEDROCK) {
      return false;
    }
    const bedrockOptions = this.clientOptions as
      | t.BedrockAnthropicClientOptions
      | undefined;
    // Nova accepts system/message cachePoints (only the tool checkpoint is
    // Claude-only), so this is gated on promptCache alone.
    return bedrockOptions?.promptCache === true;
  }

  /**
   * Resolved TTL for the active prompt-cache provider (Anthropic or OpenRouter).
   * Both expose `promptCacheTtl` and use the Anthropic `cache_control` format, so
   * the configured value resolves the same way (default `'1h'` extended cache).
   */
  private getPromptCacheTtl(
    provider: PromptCacheProvider | undefined
  ): PromptCacheTtl | undefined {
    if (provider == null) {
      return undefined;
    }
    return resolvePromptCacheTtl(
      (this.clientOptions as { promptCacheTtl?: PromptCacheTtl } | undefined)
        ?.promptCacheTtl
    );
  }

  /**
   * Resolved TTL for Bedrock prompt-cache checkpoints (default `'1h'` on Claude).
   * Claude models downgrade an unsupported 1h to 5m server-side; non-Claude
   * models (Nova) reject the extended TTL, so they are clamped to 5m.
   */
  private getBedrockPromptCacheTtl(): PromptCacheTtl {
    const bedrockOptions = this.clientOptions as
      | t.BedrockAnthropicClientOptions
      | undefined;
    return resolveBedrockPromptCacheTtl(
      bedrockOptions?.promptCacheTtl,
      this.getBedrockModel()
    );
  }

  private getBedrockModel(): string | undefined {
    return (this.clientOptions as { model?: string } | undefined)?.model;
  }

  private buildSystemMessage({
    stableInstructions,
    conversationInstructions,
    dynamicInstructions,
    promptCacheProvider,
    shouldMoveDynamicInstructions,
    markConversation,
  }: {
    stableInstructions: string;
    conversationInstructions: string;
    dynamicInstructions: string;
    promptCacheProvider: PromptCacheProvider | undefined;
    shouldMoveDynamicInstructions: boolean;
    markConversation: boolean;
  }): SystemMessage | undefined {
    if (
      !stableInstructions &&
      !conversationInstructions &&
      (!dynamicInstructions || shouldMoveDynamicInstructions)
    ) {
      return undefined;
    }

    const systemDynamic = shouldMoveDynamicInstructions
      ? ''
      : dynamicInstructions;

    if (promptCacheProvider != null) {
      const cacheControl = buildAnthropicCacheControl(
        this.getPromptCacheTtl(promptCacheProvider)
      );
      const content: AgentSystemContentBlock[] = [];
      if (stableInstructions) {
        content.push({
          type: 'text',
          text: stableInstructions,
          cache_control: cacheControl,
        });
      }
      if (conversationInstructions) {
        content.push({
          type: 'text',
          text: conversationInstructions,
          ...(markConversation && { cache_control: cacheControl }),
        });
      }
      if (systemDynamic) {
        content.push({ type: 'text', text: systemDynamic });
      }
      return new SystemMessage({ content } as BaseMessageFields);
    }

    if (
      this.hasBedrockPromptCache() &&
      (stableInstructions || conversationInstructions)
    ) {
      const ttl = this.getBedrockPromptCacheTtl();
      const content: AgentSystemContentBlock[] = [];
      if (stableInstructions) {
        content.push(
          { type: 'text', text: stableInstructions },
          { cachePoint: buildBedrockCachePoint(ttl) }
        );
      }
      if (conversationInstructions) {
        content.push({ type: 'text', text: conversationInstructions });
        if (markConversation) {
          content.push({ cachePoint: buildBedrockCachePoint(ttl) });
        }
      }
      if (systemDynamic) {
        content.push({ type: 'text', text: systemDynamic });
      }
      return new SystemMessage({ content } as BaseMessageFields);
    }

    const message = new SystemMessage(
      [stableInstructions, conversationInstructions, dynamicInstructions]
        .filter((part) => part !== '')
        .join('\n\n')
    );
    if (
      stableInstructions &&
      this.clientOptions &&
      'promptCacheBreakpoint' in this.clientOptions &&
      this.clientOptions.promptCacheBreakpoint
    ) {
      markStableInstructions(message, stableInstructions);
    }
    return message;
  }

  /**
   * Reset context for a new run
   */
  reset(options?: { preserveOriginalToolContent?: boolean }): void {
    this._fadingTierReset = false;
    this.systemMessageTokens = 0;
    this.dynamicInstructionTokens = 0;
    this.toolSchemaTokens = 0;
    this.toolTokenCounts = undefined;
    this.deferredToolNames = [];
    this.cachedSystemRunnable = undefined;
    this.systemRunnableStale = true;
    this.inlineText = undefined;
    this.indexTokenCountMap = { ...this.baseIndexTokenCountMap };
    this.currentUsage = undefined;
    this.pruneMessages = undefined;
    this.clearProviderProjection(false);
    this.lastStreamCall = undefined;
    this.tokenTypeSwitch = undefined;
    this.reasoningTransitionCount = 0;
    this.currentTokenType = ContentTypes.TEXT;
    this.discoveredToolNames.clear();
    this.clearToolAdditions();
    this.handoffContext = undefined;
    if (options?.preserveOriginalToolContent !== true) {
      this.pendingOriginalToolContent = undefined;
    }

    this.summaryText = this._durableSummaryText;
    this.summaryTokenCount = this._durableSummaryTokenCount;
    this.summaryPrecedesMessages = this.durableSummaryPrecedesMessages;
    this._lastSummarizationMsgCount = 0;
    this._summarizationFailures = 0;
    this._manualSummarizationRequested = false;
    this.lastCallUsage = undefined;
    this.totalTokensFresh = false;
    this.restoreContextBudgetAfterOverflow();
    this.repeatedArtifactsRefused = false;

    if (this.tokenCounter) {
      this.initializeSystemRunnable();
      const baseTokenMap = { ...this.baseIndexTokenCountMap };
      this.indexTokenCountMap = baseTokenMap;
      this.tokenCalculationPromise = this.calculateInstructionTokens(
        this.tokenCounter
      )
        .then(() => {
          this.updateTokenMapWithInstructions(baseTokenMap);
        })
        .catch((err) => {
          console.error('Error calculating instruction tokens:', err);
        });
    } else {
      this.tokenCalculationPromise = undefined;
    }
  }

  /**
   * Update the token count map from a base map.
   *
   * Previously this inflated index 0 with instructionTokens to indirectly
   * reserve budget for the system prompt.  That approach was imprecise: with
   * large tool-schema overhead (e.g. 26 MCP tools ~5 000 tokens) the first
   * conversation message appeared enormous and was always pruned, while the
   * real available budget was never explicitly computed.
   *
   * Now instruction tokens are passed to getMessagesWithinTokenLimit via
   * the `getInstructionTokens` factory param so the pruner subtracts them
   * from the budget directly.  The token map contains only real per-message
   * token counts.
   */
  updateTokenMapWithInstructions(baseTokenMap: Record<string, number>): void {
    this.indexTokenCountMap = { ...baseTokenMap };
  }

  /** Event definitions with matching runtime caller/defer metadata applied. */
  getEffectiveToolDefinitions(): t.LCTool[] | undefined {
    if (!this.toolDefinitions) {
      return undefined;
    }
    return applyCallerCapabilityDefinitionOverrides(
      this.toolDefinitions,
      this.toolRegistry?.values()
    );
  }

  /** Active tool definitions for token accounting (excludes deferred-and-undiscovered entries). */
  private getActiveToolDefinitions(): t.LCTool[] {
    const effectiveToolDefinitions = this.getEffectiveToolDefinitions();
    if (!effectiveToolDefinitions) {
      return [];
    }
    /**
     * Mirror `getEventDrivenToolsForBinding`'s gate: a definition is only
     * bound to the model when its `allowed_callers` include `'direct'` and
     * (if deferred) it has been discovered. Filtering by `defer_loading`
     * alone left programmatic-only definitions counted in
     * `toolSchemaTokens` even though they were never bound.
     */
    return resolveCallerCapabilityProjection(
      effectiveToolDefinitions,
      (toolDef) => this.isToolDefinitionBound(toolDef)
    ).directTools;
  }

  /**
   * With a dispatcher, deferred tools are reached through it and never bound,
   * even once discovered: binding them would change `tools` mid-conversation.
   */
  private isToolDefinitionBound(toolDef: t.LCTool): boolean {
    return this.toolDispatch !== false
      ? toolDef.defer_loading !== true
      : isToolDefinitionActive(toolDef, this.discoveredToolNames);
  }

  /**
   * Single source of truth for "which entries of `this.tools` should be
   * treated as actually bound". Callers:
   *   - `getToolsForBinding` (non-event-driven branch)
   *   - `getEventDrivenToolsForBinding` (appends instance tools alongside
   *     schema-only definitions)
   *   - `calculateInstructionTokens` (counts schema bytes for accounting)
   *
   * In event-driven mode (`toolDefinitions` present) instance tools are
   * appended unfiltered; outside event-driven mode they pass through
   * `filterToolsForBinding`. Centralizing the decision here prevents the
   * accounting/binding paths from drifting apart, which was the root
   * cause of the original miscount.
   */
  private getEffectiveToolDefinitionByName(name: string): t.LCTool | undefined {
    const schemaDef = this.toolDefinitions?.find((def) => def.name === name);
    const registryDef = this.toolRegistry?.get(name);
    return resolveEffectiveToolDefinition(schemaDef, registryDef);
  }

  private getProviderOwnedToolDefs(tool: unknown): t.LCTool[] {
    if (tool == null || typeof tool !== 'object') {
      return [];
    }
    const candidate = tool as Record<string, unknown>;
    if (typeof candidate.invoke === 'function') {
      return [];
    }
    if (isProviderExecutedToolType(candidate.type)) {
      const aliases: string[] = [];
      if (typeof candidate.name === 'string' && candidate.name !== '') {
        aliases.push(candidate.name);
      }
      aliases.push(candidate.type);
      let schemaDef: t.LCTool | undefined;
      let registryDef: t.LCTool | undefined;
      for (const alias of aliases) {
        schemaDef ??= this.toolDefinitions?.find((def) => def.name === alias);
        registryDef ??= this.toolRegistry?.get(alias);
      }
      const resolved = resolveEffectiveToolDefinition(schemaDef, registryDef);
      return resolved != null ? [resolved] : [];
    }
    const resolvedDefs: t.LCTool[] = [];
    for (const key of GOOGLE_NATIVE_TOOL_KEYS) {
      if (key in candidate && candidate[key] != null) {
        const resolved = this.getEffectiveToolDefinitionByName(key);
        if (resolved != null) {
          resolvedDefs.push(resolved);
        }
      }
    }
    return resolvedDefs;
  }

  private isDisabledProviderOwnedTool(tool: unknown): boolean {
    return this.getProviderOwnedToolDefs(tool).some(
      (def) => def.disabled != null
    );
  }

  private stripDisabledProviderOwnedTools(tools: t.GraphTools): t.GraphTools {
    let changed = false;
    const result: unknown[] = [];
    for (const tool of tools as unknown[]) {
      if (tool == null || typeof tool !== 'object') {
        result.push(tool);
        continue;
      }
      const candidate = tool as Record<string, unknown>;
      if (typeof candidate.invoke === 'function') {
        result.push(tool);
        continue;
      }
      if (isProviderExecutedToolType(candidate.type)) {
        if (this.isDisabledProviderOwnedTool(tool)) {
          changed = true;
          continue;
        }
        result.push(tool);
        continue;
      }
      const disabledKeys = GOOGLE_NATIVE_TOOL_KEYS.filter(
        (key) =>
          key in candidate &&
          candidate[key] != null &&
          this.getEffectiveToolDefinitionByName(key)?.disabled != null
      );
      if (disabledKeys.length === 0) {
        result.push(tool);
        continue;
      }
      changed = true;
      const remaining: Record<string, unknown> = { ...candidate };
      for (const key of disabledKeys) {
        delete remaining[key];
      }
      if (Object.keys(remaining).length > 0) {
        result.push(remaining);
      }
    }
    return changed ? (result as t.GraphTools) : tools;
  }

  private getEffectiveInstanceTools(): t.GraphTools | undefined {
    if (!this.tools) {
      return undefined;
    }
    const isEventDriven = (this.toolDefinitions?.length ?? 0) > 0;
    const hasFilterSource =
      this.toolRegistry != null || (this.toolDefinitions?.length ?? 0) > 0;
    if ((isEventDriven && this.toolDispatch === false) || !hasFilterSource) {
      return hasFilterSource
        ? this.stripDisabledProviderOwnedTools(this.tools)
        : this.tools;
    }
    return this.filterToolsForBinding(this.tools);
  }

  private getEffectiveGraphTools(): t.GraphTools {
    if (!this.graphTools || this.graphTools.length === 0) {
      return [];
    }
    const hasFilterSource =
      this.toolRegistry != null || (this.toolDefinitions?.length ?? 0) > 0;
    if (this.toolDispatch === false || !hasFilterSource) {
      return hasFilterSource
        ? this.stripDisabledProviderOwnedTools(this.graphTools)
        : this.graphTools;
    }
    return this.filterToolsForBinding(this.graphTools);
  }

  /**
   * Calculate tool tokens and add to instruction tokens
   * Note: System message tokens are calculated during systemRunnable creation
   */
  async calculateInstructionTokens(
    tokenCounter: t.TokenCounter
  ): Promise<void> {
    let toolTokens = 0;
    const countedToolNames = new Set<string>();
    /** Prototype-free: external tool names like `toString` must not hit
     *  inherited properties during accumulation */
    const rawToolTokenCounts: Record<string, number> = Object.create(null);
    const deferredCountedNames = new Set<string>();

    /**
     * Iterate both `tools` (user-provided instance tools) and `graphTools`
     * (graph-managed tools like handoff + subagent). `graphTools` is often
     * populated after `fromConfig()` kicks off the initial calculation, so
     * callers that mutate `graphTools` must re-trigger this method to
     * refresh `toolSchemaTokens`.
     *
     * Use `getEffectiveInstanceTools()` so accounting reflects exactly the
     * subset that `getToolsForBinding` would emit — preventing the
     * worst-case-ceiling miscount that triggered spurious `empty_messages`
     * preflight rejections at low `maxContextTokens`. Deferred and
     * non-`'direct'` `toolDefinitions` are excluded by
     * `getActiveToolDefinitions()` below.
     */
    const instanceTools: t.GraphTools = [
      ...((this.getEffectiveInstanceTools() as t.GenericTool[] | undefined) ??
        []),
      ...(this.getEffectiveGraphTools() as t.GenericTool[]),
    ];

    if (instanceTools.length > 0) {
      for (const tool of instanceTools) {
        const genericTool = tool as Record<string, unknown>;
        if (
          genericTool.schema != null &&
          typeof genericTool.schema === 'object'
        ) {
          const toolName = (genericTool.name as string | undefined) ?? '';
          const jsonSchema = toJsonSchema(
            genericTool.schema,
            toolName,
            (genericTool.description as string | undefined) ?? ''
          );
          const schemaTokens = tokenCounter(
            new SystemMessage(JSON.stringify(jsonSchema))
          );
          toolTokens += schemaTokens;
          if (toolName) {
            countedToolNames.add(toolName);
            rawToolTokenCounts[toolName] =
              (rawToolTokenCounts[toolName] ?? 0) + schemaTokens;
          }
        }
      }
    }

    const dispatcher =
      this.toolDispatch === false ? [] : [createToolDispatcherDefinition()];
    for (const def of [...this.getActiveToolDefinitions(), ...dispatcher]) {
      if (countedToolNames.has(def.name)) {
        continue;
      }
      const schema = {
        type: 'function',
        function: {
          name: def.name,
          description: def.description ?? '',
          parameters: def.parameters ?? {},
        },
      };
      const schemaTokens = tokenCounter(
        new SystemMessage(JSON.stringify(schema))
      );
      toolTokens += schemaTokens;
      countedToolNames.add(def.name);
      rawToolTokenCounts[def.name] =
        (rawToolTokenCounts[def.name] ?? 0) + schemaTokens;
      if (def.defer_loading === true) {
        deferredCountedNames.add(def.name);
      }
    }

    const isAnthropic =
      this.provider !== Providers.BEDROCK &&
      (this.provider === Providers.ANTHROPIC ||
        /anthropic|claude/i.test(
          String(
            (this.clientOptions as { model?: string } | undefined)?.model ?? ''
          )
        ));
    const toolTokenMultiplier = isAnthropic
      ? ANTHROPIC_TOOL_TOKEN_MULTIPLIER
      : DEFAULT_TOOL_TOKEN_MULTIPLIER;
    this.toolSchemaTokens = Math.ceil(toolTokens * toolTokenMultiplier);

    /** Largest-remainder apportionment keeps the per-tool counts summing
     *  exactly to the aggregate despite per-entry rounding */
    const toolTokenCounts = apportionTokenCounts(
      rawToolTokenCounts,
      toolTokenMultiplier,
      this.toolSchemaTokens
    );
    const deferredToolNames: string[] = [];
    for (const name of Object.keys(rawToolTokenCounts)) {
      if (
        deferredCountedNames.has(name) ||
        this.getEffectiveToolDefinitionByName(name)?.defer_loading === true
      ) {
        deferredToolNames.push(name);
      }
    }
    this.toolTokenCounts = toolTokenCounts;
    this.deferredToolNames = deferredToolNames;
  }

  /**
   * Gets the tool registry for deferred tools (for tool search).
   * @param onlyDeferred If true, only returns tools with defer_loading=true
   * @returns LCToolRegistry with tool definitions
   */
  getDeferredToolRegistry(onlyDeferred: boolean = true): t.LCToolRegistry {
    const registry: t.LCToolRegistry = new Map();

    if (!this.toolRegistry) {
      return registry;
    }

    for (const [name, toolDef] of this.toolRegistry) {
      if (!onlyDeferred || toolDef.defer_loading === true) {
        registry.set(name, toolDef);
      }
    }

    return registry;
  }

  /**
   * Sets the handoff context for this agent.
   * Call this when the agent receives control via handoff from another agent.
   * Marks system runnable as stale to include handoff context in system message.
   * @param sourceAgentName - Name of the agent that transferred control
   * @param parallelSiblings - Names of other agents executing in parallel with this one
   */
  setHandoffContext(sourceAgentName: string, parallelSiblings: string[]): void {
    this.handoffContext = { sourceAgentName, parallelSiblings };
    this.systemRunnableStale = true;
  }

  /**
   * Clears any handoff context.
   * Call this when resetting the agent or when handoff context is no longer relevant.
   */
  clearHandoffContext(): void {
    if (this.handoffContext) {
      this.handoffContext = undefined;
      this.systemRunnableStale = true;
    }
  }

  setSummary(
    text: string,
    tokenCount: number,
    options?: { precedesMessages?: boolean }
  ): void {
    this.summaryText = text;
    this.summaryTokenCount = tokenCount;
    this._summaryLocation = 'user_message';
    this.summaryPrecedesMessages =
      !this.summaryAsMessage && options?.precedesMessages === true;
    this._durableSummaryText = text;
    this._durableSummaryTokenCount = tokenCount;
    this.durableSummaryPrecedesMessages = this.summaryPrecedesMessages;
    this._summaryVersion += 1;
    this._fadingTierReset = true;
    this._summarizationFailures = 0;
    this.systemRunnableStale = true;
    this.pruneMessages = undefined;
    this.fadingTier = undefined;
    this.clearProviderProjection(false);
  }

  /** Sets a cross-run summary that is injected into the system prompt. */
  setInitialSummary(text: string, tokenCount: number): void {
    this.summaryText = text;
    this.summaryTokenCount = tokenCount;
    this._summaryLocation = 'system_prompt';
    this.summaryPrecedesMessages = false;
    this._durableSummaryText = text;
    this._durableSummaryTokenCount = tokenCount;
    this.durableSummaryPrecedesMessages = false;
    this._summaryVersion += 1;
    this.systemRunnableStale = true;
    this.pruneMessages = undefined;
    this.fadingTier = undefined;
    this.clearProviderProjection(false);
  }

  /**
   * Replaces the indexTokenCountMap with a fresh map keyed to the surviving
   * context messages after summarization.  Called by the summarize node after
   * it emits RemoveMessage operations that shift message indices.
   */
  rebuildTokenMapAfterSummarization(newTokenMap: Record<string, number>): void {
    this.indexTokenCountMap = newTokenMap;
    this.baseIndexTokenCountMap = { ...newTokenMap };
    this._lastSummarizationMsgCount = Object.keys(newTokenMap).length;
    this.currentUsage = undefined;
    this.lastCallUsage = undefined;
    this.totalTokensFresh = false;
  }

  hasSummary(): boolean {
    return this.summaryText != null && this.summaryText !== '';
  }

  /** True when a mid-run compaction summary is ready to be injected as a HumanMessage. */
  hasPendingCompactionSummary(): boolean {
    return this._summaryLocation === 'user_message' && this.hasSummary();
  }

  getSummaryText(): string | undefined {
    return this.summaryText;
  }

  get summaryVersion(): number {
    return this._summaryVersion;
  }

  get fadingTierReset(): boolean {
    return this._fadingTierReset;
  }

  /**
   * Returns true when the message count hasn't changed since the last
   * summarization — re-summarizing would produce an identical result.
   * Oversized individual messages are handled by fit-to-budget truncation
   * in the pruner, which keeps them in context without triggering overflow.
   */
  shouldSkipSummarization(currentMsgCount: number): boolean {
    return (
      this._lastSummarizationMsgCount > 0 &&
      currentMsgCount <= this._lastSummarizationMsgCount
    );
  }

  /**
   * Records the message count at which summarization was triggered,
   * so subsequent calls with the same count are suppressed.
   */
  markSummarizationTriggered(msgCount: number): void {
    this._lastSummarizationMsgCount = msgCount;
  }

  /**
   * Claims the single summarization request a summarize-only run makes.
   * True exactly once per run, on the first model step; the step that gets
   * `false` is the one after the summary, which reports usage and ends
   * without a model call. Always false when `summarizeOnly` is off.
   */
  claimManualSummarization(): boolean {
    if (this.summarizeOnly !== true || this._manualSummarizationRequested) {
      return false;
    }
    this._manualSummarizationRequested = true;
    return true;
  }

  /**
   * Records a summarization attempt that produced no usable summary — an
   * empty model response, or a provider failure the run declined to paper
   * over with a metadata stub. Cleared by the next successful summary.
   */
  recordSummarizationFailure(): void {
    this._summarizationFailures += 1;
  }

  get summarizationFailures(): number {
    return this._summarizationFailures;
  }

  /**
   * True once consecutive no-progress attempts reach {@link MAX_SUMMARIZATION_FAILURES}.
   * A summarizer that has returned nothing this many times in a row will keep
   * returning nothing: each empty result leaves the history unchanged, so the
   * next prune cycle re-triggers on the same state and the run burns its
   * recursion budget on empty summary steps. Summarization stays off for the
   * remainder of the run; `reset()` restores it for the next one.
   */
  get summarizationExhausted(): boolean {
    return this._summarizationFailures >= MAX_SUMMARIZATION_FAILURES;
  }

  get overflowRecoveryAttempts(): number {
    return this._overflowRecoveryAttempts;
  }

  get formattingReserveTokens(): number {
    return this._formattingReserveTokens;
  }

  /** Whether an overflow correction of this run moved the budget itself. */
  get contextBudgetCorrected(): boolean {
    return this.correctedContextBudgetMode != null;
  }

  /** Sets the formatting headroom the next pruner leaves; never shrinks it within a run. */
  reserveFormattingTokens(tokens: number): void {
    if (Number.isFinite(tokens) && tokens > this._formattingReserveTokens) {
      this._formattingReserveTokens = Math.ceil(tokens);
    }
  }

  shouldSummarizeOverflow(): boolean {
    return (
      this.summarizationEnabled === true &&
      (this.tokenCounter == null ||
        this.maxContextTokens == null ||
        this._overflowRecoveryAttempts > 0)
    );
  }

  /** Preserves the earliest full tool output recorded for each message index. */
  preserveOriginalToolContent(
    originalToolContent: Map<number, string> | undefined
  ): void {
    if (originalToolContent == null || originalToolContent.size === 0) {
      return;
    }
    if (this.pendingOriginalToolContent == null) {
      this.pendingOriginalToolContent = new Map();
    }
    for (const [index, content] of originalToolContent) {
      if (!this.pendingOriginalToolContent.has(index)) {
        this.pendingOriginalToolContent.set(index, content);
        this.pendingOriginalToolContentChars += content.length;
      }
    }
    this.enforcePendingOriginalContentCap();
  }

  private enforcePendingOriginalContentCap(): void {
    const pending = this._pendingOriginalToolContent;
    if (pending == null) {
      return;
    }
    while (
      this.pendingOriginalToolContentChars > ORIGINAL_CONTENT_MAX_CHARS &&
      pending.size > 0
    ) {
      const oldest = pending.keys().next();
      if (oldest.done === true) {
        break;
      }
      const removed = pending.get(oldest.value);
      if (removed != null) {
        this.pendingOriginalToolContentChars -= removed.length;
      }
      pending.delete(oldest.value);
    }
  }

  /**
   * Retargets the context budget after a provider rejected the prompt as too
   * large, and clears the memoized pruner so the next call is planned against
   * the corrected budget rather than the one that was evidently wrong.
   *
   * Also clears the "already summarized at this message count" guard: that
   * guard exists to stop redundant summarization of an unchanged history, but
   * here the history has not changed and compaction is exactly what is
   * needed.
   */
  applyContextBudgetCorrection(
    budgetTokens: number | undefined,
    promptTokens?: number
  ): void {
    if (this._overflowRecoveryAttempts === 0) {
      this._preOverflowMaxContextTokens = this.maxContextTokens;
    }
    if (budgetTokens != null) {
      this.maxContextTokens = budgetTokens;
      this.correctedContextBudgetMode = 'input';
    }
    this.pruneMessages = undefined;
    this.clearProviderProjection(true);
    this._lastSummarizationMsgCount = 0;
    this._lastOverflowPromptTokens =
      promptTokens != null
        ? this.normalizePromptTokens(promptTokens)
        : promptTokens;
    this._overflowRecoveryAttempts += 1;
  }

  /**
   * Returns the mutable provider projection for this Run while preserving the
   * graph-owned messages as the canonical history. Appends are synchronized
   * incrementally so the pruner's watermarks remain valid. Any rewritten or
   * compacted canonical prefix starts a fresh projection and pruner.
   */
  getProviderProjectedMessages(messages: BaseMessage[]): BaseMessage[] {
    const sources = this.providerProjectionSources;
    let projection = this.providerProjectedMessages;
    const priorLength = sources?.length ?? 0;
    const prefixChanged =
      sources != null &&
      (messages.length < sources.length ||
        (messages.length === priorLength
          ? sources.some((source, index) => messages[index] !== source)
          : priorLength > 0 &&
            messages[priorLength - 1] !== sources[priorLength - 1]));

    if (projection == null || sources == null || prefixChanged) {
      if (prefixChanged) {
        this.pruneMessages = undefined;
        /** The originals map is keyed by index; a rewritten prefix would let
         * the summarizer restore one tool's bytes onto another message. */
        this.pendingOriginalToolContent = undefined;
        this.prepareProviderProjectionRecount(sources);
      }
      const counter = this.tokenCounter;
      const recount = this.providerProjectionRequiresRecount && counter != null;
      const floors = this.providerProjectionRecountFloors;
      const hostCounts = this.indexTokenCountMap;
      /** A rewrite recounts every message; otherwise host counts stand, and the first replaced image copies them so other agents' maps stay intact. */
      let counts: Record<string, number | undefined> = recount
        ? {}
        : hostCounts;
      const canonical: BaseMessage[] | undefined =
        this.vision === false ? [] : undefined;
      const nextSources: BaseMessage[] = [];
      const sourcesById = new Map<string, BaseMessage>();
      projection = messages.map((message, index) => {
        nextSources.push(message);
        if (message.id != null) {
          sourcesById.set(message.id, message);
        }
        const projected = this.projectMessage(message);
        canonical?.push(projected.canonical);
        if (counter == null) {
          return projected.message;
        }
        if (projected.omittedImages) {
          if (counts === hostCounts) {
            counts = { ...hostCounts };
          }
          /** Priced as the marker its request sends, never as the image a host count or floor remembers. */
          counts[index] = counter(projected.message);
        } else if (recount) {
          const localCount = counter(message);
          const conservativeFloor = floors?.get(message);
          counts[index] =
            conservativeFloor == null
              ? localCount
              : Math.max(localCount, conservativeFloor);
        }
        return projected.message;
      });
      this.providerProjectedMessages = projection;
      this.providerProjectionCanonical = canonical;
      this.providerProjectionSources = nextSources;
      this.providerProjectionSourcesById = sourcesById;
      this.indexTokenCountMap = counts;
      if (recount) {
        this.providerProjectionRequiresRecount = false;
        this.providerProjectionRecountFloors = undefined;
      }
      return projection;
    }

    for (let i = sources.length; i < messages.length; i++) {
      const message = messages[i];
      sources.push(message);
      if (message.id != null) {
        this.providerProjectionSourcesById?.set(message.id, message);
      }
      const projected = this.projectMessage(message);
      projection.push(projected.message);
      this.providerProjectionCanonical?.push(projected.canonical);
    }
    return projection;
  }

  /**
   * The canonical history the pruner rewrites the projection from: for a model
   * without image input, the messages last given to
   * `getProviderProjectedMessages` with each image as its marker, so fading,
   * masking and input caps never bring an image back; otherwise `messages`.
   */
  getProviderCanonicalMessages(messages: BaseMessage[]): BaseMessage[] {
    return this.providerProjectionCanonical ?? messages;
  }

  /**
   * The projection's copy of `message` and the canonical message it is
   * rewritten from; without image input, both read each image as its marker,
   * also in a tool artifact the request expands later. `omittedImages` marks a
   * content change that needs a new count.
   */
  private projectMessage(message: BaseMessage): {
    message: BaseMessage;
    canonical: BaseMessage;
    omittedImages: boolean;
  } {
    const content = Array.isArray(message.content)
      ? (message.content as MessageContentComplex[])
      : undefined;
    const omits =
      this.vision === false && !hasComputerCallOutputMarker(message);
    const omitted =
      omits && content != null ? omitImageBlocks(content) : undefined;
    const artifact =
      omits && message instanceof ToolMessage
        ? omitArtifactImages(message.artifact)
        : undefined;
    if (omitted == null && artifact == null) {
      return {
        message:
          content == null ? message : cloneMessage(message, [...content]),
        canonical: message,
        omittedImages: false,
      };
    }
    let readable = message.content as string | MessageContentComplex[];
    if (omitted != null) {
      readable =
        this.useLegacyContent && isLegacyConvertible(message, omitted)
          ? flattenLegacyContent(omitted)
          : omitted;
    }
    const copy = (value: string | MessageContentComplex[]): BaseMessage =>
      artifact == null
        ? cloneMessage(message, value)
        : cloneToolMessageWithContent(
            message as ToolMessage,
            value as BaseMessage['content'],
            artifact
        );
    return {
      message: copy(typeof readable === 'string' ? readable : [...readable]),
      canonical: copy(readable),
      omittedImages: omitted != null,
    };
  }

  /**
   * Invalidates the provider projection when a graph reducer update rewrites
   * canonical history. Reducer updates expose replacements and removals before
   * they are folded into a potentially longer array, avoiding a prefix scan on
   * the normal append-only path.
   */
  invalidateProviderProjectionForMessageUpdates(
    updates:
      | BaseMessage
      | BaseMessageLike
      | Array<BaseMessage | BaseMessageLike | null | undefined>
      | null
      | undefined
  ): void {
    if (this.providerProjectionSources == null) {
      return;
    }
    const updateList = (Array.isArray(updates) ? updates : [updates]) as Array<
      BaseMessageLike | null | undefined
    >;
    for (const rawUpdate of updateList) {
      if (rawUpdate == null) {
        continue;
      }
      const update = coerceMessageLikeToMessage(rawUpdate);
      const priorSource =
        update.id == null
          ? undefined
          : this.providerProjectionSourcesById?.get(update.id);
      if (
        update.getType() === 'remove' ||
        (priorSource != null && priorSource !== update)
      ) {
        this.pruneMessages = undefined;
        this.pendingOriginalToolContent = undefined;
        this.clearProviderProjection(true);
        return;
      }
    }
  }

  private clearProviderProjection(recountOnNextUse: boolean): void {
    if (recountOnNextUse) {
      this.prepareProviderProjectionRecount(this.providerProjectionSources);
    } else {
      this.providerProjectionRequiresRecount = false;
      this.providerProjectionRecountFloors = undefined;
    }
    this.providerProjectedMessages = undefined;
    this.providerProjectionSources = undefined;
    this.providerProjectionSourcesById = undefined;
    this.providerProjectionCanonical = undefined;
  }

  private prepareProviderProjectionRecount(
    sources: BaseMessage[] | undefined
  ): void {
    this.providerProjectionRequiresRecount = true;
    if (sources == null) {
      return;
    }
    const floors = new WeakMap<BaseMessage, number>();
    for (let i = 0; i < sources.length; i++) {
      const count = this.indexTokenCountMap[i];
      if (count != null && Number.isFinite(count) && count >= 0) {
        floors.set(sources[i], count);
      }
    }
    this.providerProjectionRecountFloors = floors;
  }

  /** Applies token calibration only when the observation came from this provider. */
  applyObservedOverflowCalibration(
    provider: t.ProviderName | undefined,
    observedCalibrationRatio: number | undefined
  ): void {
    if (
      provider !== this.provider ||
      observedCalibrationRatio == null ||
      observedCalibrationRatio <= 0
    ) {
      return;
    }
    this.calibrationRatio = clampCalibrationRatio(observedCalibrationRatio);
  }

  /**
   * True when a previous correction failed to make the prompt any smaller —
   * the signature of a state nothing can compact further (an emptied message
   * list carrying its content in an injected summary, for example). Retrying
   * from there resends a byte-identical prompt, so the caller should stop.
   */
  overflowRecoveryStalled(currentPromptTokens?: number): boolean {
    const previous = this._lastOverflowPromptTokens;
    if (
      previous == null ||
      currentPromptTokens == null ||
      !Number.isFinite(currentPromptTokens)
    ) {
      return false;
    }
    const rawCurrent = this.normalizePromptTokens(currentPromptTokens);
    return rawCurrent >= previous;
  }

  private normalizePromptTokens(promptTokens: number): number {
    if (this.calibrationRatio <= 0) {
      return promptTokens;
    }
    const messageTokens = Math.max(0, promptTokens - this.instructionTokens);
    return this.instructionTokens + messageTokens / this.calibrationRatio;
  }

  /** The limits in force, or `undefined` where artifacts are sent for one step only. */
  get artifactLimits(): t.KeepArtifactsConfig | undefined {
    return this.vision === false || this.repeatedArtifactsRefused
      ? undefined
      : this.keepArtifacts;
  }

  /** Sends artifacts for one step only from here to the end of the run. */
  stopRepeatingArtifacts(): void {
    this.repeatedArtifactsRefused = true;
  }

  /**
   * Undoes overflow corrections so a reused context starts the next run with
   * the budget it was configured with and a fresh recovery allowance.
   *
   * Without this, a single overflow would permanently shrink the budget for
   * every later turn, and two would exhaust the per-run allowance for the
   * lifetime of the context.
   */
  private restoreContextBudgetAfterOverflow(): void {
    if (this._overflowRecoveryAttempts === 0) {
      return;
    }
    this.maxContextTokens = this._preOverflowMaxContextTokens;
    this._preOverflowMaxContextTokens = undefined;
    this.correctedContextBudgetMode = undefined;
    this._lastOverflowPromptTokens = undefined;
    this._overflowRecoveryAttempts = 0;
    this._formattingReserveTokens = 0;
  }

  clearSummary(): void {
    if (this.summaryText != null) {
      this.summaryText = undefined;
      this.summaryTokenCount = 0;
      this._durableSummaryText = undefined;
      this._durableSummaryTokenCount = 0;
      this.summaryPrecedesMessages = false;
      this.durableSummaryPrecedesMessages = false;
      this._summaryLocation = 'none';
      this.systemRunnableStale = true;
    }
  }

  /**
   * Returns a structured breakdown of how the context token budget is consumed.
   * Useful for diagnostics when context overflow or pruning issues occur.
   *
   * Note: `markToolsAsDiscovered` re-triggers `calculateInstructionTokens`,
   * so `toolSchemaTokens`/`toolTokenCounts` refresh before the next call.
   */
  getTokenBudgetBreakdown(messages?: BaseMessage[]): t.TokenBudgetBreakdown {
    const maxContextTokens = this.maxContextTokens ?? 0;
    /**
     * Derive `toolCount` from `getToolsForBinding()` so the diagnostic stays
     * aligned with what is actually bound to the model — and with what
     * `calculateInstructionTokens` counts into `toolSchemaTokens`. Using raw
     * `this.tools.length` would inflate the count whenever the registry
     * marks instance tools as deferred-undiscovered or non-`'direct'`,
     * producing the same misleading "N tools" diagnostic this fix is meant
     * to eliminate.
     */
    const toolCount = this.getToolsForBinding()?.length ?? 0;
    const messageCount = messages?.length ?? 0;

    let messageTokens = 0;
    if (messages != null) {
      for (let i = 0; i < messages.length; i++) {
        messageTokens +=
          (this.indexTokenCountMap[i] as number | undefined) ?? 0;
      }
    }

    /** Mirror the pruner's reserve math so availableForMessages agrees
     *  with the contextBudget computed during pruning */
    const reserveRatio =
      this.summarizationConfig?.reserveRatio ?? DEFAULT_RESERVE_RATIO;
    const reserveTokens =
      reserveRatio > 0 && reserveRatio < 1
        ? Math.round(maxContextTokens * reserveRatio)
        : 0;
    const availableForMessages = Math.max(
      0,
      maxContextTokens - reserveTokens - this.instructionTokens
    );

    return {
      maxContextTokens,
      instructionTokens: this.instructionTokens,
      systemMessageTokens: this.systemMessageTokens,
      dynamicInstructionTokens: this.dynamicInstructionTokens,
      toolSchemaTokens: this.toolSchemaTokens,
      summaryTokens: this.summaryTokenCount,
      toolCount,
      messageCount,
      messageTokens,
      availableForMessages,
      toolTokenCounts:
        this.toolTokenCounts != null ? { ...this.toolTokenCounts } : undefined,
      deferredToolNames:
        this.deferredToolNames.length > 0
          ? [...this.deferredToolNames]
          : undefined,
    };
  }

  /**
   * Returns a human-readable string of the token budget breakdown
   * for inclusion in error messages and diagnostics.
   */
  formatTokenBudgetBreakdown(messages?: BaseMessage[]): string {
    const b = this.getTokenBudgetBreakdown(messages);
    const lines = [
      'Token budget breakdown:',
      `  maxContextTokens:    ${b.maxContextTokens}`,
      `  instructionTokens:   ${b.instructionTokens} (system: ${b.systemMessageTokens}, dynamic: ${b.dynamicInstructionTokens}, tools: ${b.toolSchemaTokens} [${b.toolCount} tools])`,
      `  summaryTokens:       ${b.summaryTokens}`,
      `  messageTokens:       ${b.messageTokens} (${b.messageCount} messages)`,
      `  availableForMessages: ${b.availableForMessages}`,
    ];
    return lines.join('\n');
  }

  /**
   * Projects the context-usage snapshot for an arbitrary message set WITHOUT
   * invoking the model — the pre-send / page-load / window-switch counterpart to
   * the live `ON_CONTEXT_USAGE` snapshot. Runs the same pruner + budget math the
   * graph uses (`createPruneMessages` → `getTokenBudgetBreakdown` →
   * `syncBudgetDerivedFields`) so projected numbers match a real call. Returns
   * null when the context lacks the tokenizer or window needed to prune. Omits
   * the live post-format reconciliation (provider-specific, invoke-time) — a
   * small, acceptable delta for a pre-send estimate.
   *
   * Safe to call off the hot path: the supplied `messages` are never mutated
   * (each is passed as a clone — the pruner both replaces tool-result slots and
   * unshifts reasoning blocks into AI content arrays in place), and this
   * context's own state is untouched apart from refreshing stale instruction
   * counts (idempotent, exactly what a real call does). Token counts are
   * recounted for the supplied messages (the context's `indexTokenCountMap` is
   * keyed to the live run's branch and would missum an arbitrary branch) unless
   * the caller passes a map it guarantees matches. Calibration is NOT re-derived
   * from this context's live usage (a fresh pruner would compare the prior
   * call's provider input against the whole projected branch); the learned
   * `calibrationRatio` is applied as a static seed, and callers may override it
   * with a persisted ratio via `opts.calibrationRatio`.
   */
  projectContextUsage(
    messages: BaseMessage[],
    opts?: {
      runId?: string;
      agentId?: string;
      calibrationRatio?: number;
      indexTokenCountMap?: Record<string, number | undefined>;
    }
  ): t.ContextUsageEvent | null {
    const tokenCounter = this.tokenCounter;
    if (tokenCounter == null || this.maxContextTokens == null) {
      return null;
    }
    /** Refresh stale system overhead (handoff/summary changes) so instruction
     *  tokens match the prompt a real call would send. */
    this.initializeSystemRunnable();
    /** The projection's copies: the pruner unshifts reasoning blocks into AI
     *  content arrays in place, which would otherwise corrupt the caller's
     *  history, and a model without image input reads each image as its
     *  marker. (Slot replacements land on the mapped array, not the caller's.) */
    const supplied = opts?.indexTokenCountMap;
    let indexTokenCountMap: Record<string, number | undefined> = supplied ?? {};
    const projected: BaseMessage[] = [];
    for (let i = 0; i < messages.length; i++) {
      const { message, omittedImages } = this.projectMessage(messages[i]);
      projected.push(message);
      if (supplied == null) {
        indexTokenCountMap[String(i)] = tokenCounter(
          omittedImages ? message : messages[i]
        );
      } else if (omittedImages) {
        /** A supplied count priced the image the marker replaces; the copy keeps the caller's map intact. */
        if (indexTokenCountMap === supplied) {
          indexTokenCountMap = { ...supplied };
        }
        indexTokenCountMap[String(i)] = tokenCounter(message);
      }
    }
    const prune = createPruneMessages({
      startIndex: 0,
      provider: this.provider,
      tokenCounter,
      maxTokens: this.maxContextTokens,
      maxToolResultChars: this.maxToolResultChars,
      thinkingEnabled: isThinkingEnabled(this.provider, this.clientOptions),
      indexTokenCountMap,
      contextPruningConfig: this.contextPruningConfig,
      summarizationEnabled: this.summarizationEnabled,
      reserveRatio: this.summarizationConfig?.reserveRatio,
      calibrationRatio: opts?.calibrationRatio ?? this.calibrationRatio,
      fadingTier: this.fadingTier,
      getInstructionTokens: () => this.instructionTokens,
    });
    const {
      context,
      prePruneContextTokens,
      remainingContextTokens,
      contextBudget,
      effectiveInstructionTokens,
      calibrationRatio,
    } = prune({
      messages: projected,
      toolFiles: resolveServingToolFiles({
        messages: projected,
        provider: this.provider,
        clientOptions: this.clientOptions,
      }),
      usageMetadata: undefined,
      lastCallUsage: undefined,
      totalTokensFresh: false,
    });
    const breakdown = this.getTokenBudgetBreakdown(messages);
    breakdown.messageCount = context.length;
    const usage: t.ContextUsageEvent = {
      runId: opts?.runId,
      agentId: opts?.agentId,
      breakdown,
      contextBudget,
      effectiveInstructionTokens,
      prePruneContextTokens,
      remainingContextTokens,
      calibrationRatio,
    };
    syncBudgetDerivedFields(
      usage,
      context,
      this.contextPressureTokenCounts?.count ?? tokenCounter,
      undefined,
      this.provider
    );
    return usage;
  }

  /**
   * Updates the last-call usage with data from the most recent LLM response.
   * Unlike `currentUsage` which accumulates, this captures only the single call.
   */
  updateLastCallUsage(usage: Partial<UsageMetadata>): void {
    const baseInputTokens = Number(usage.input_tokens) || 0;
    const cacheCreation =
      Number(usage.input_token_details?.cache_creation) || 0;
    const cacheRead = Number(usage.input_token_details?.cache_read) || 0;

    const outputTokens = Number(usage.output_tokens) || 0;
    const cacheSum = cacheCreation + cacheRead;
    const cacheIsAdditive = cacheSum > 0 && cacheSum > baseInputTokens;
    const totalInputTokens = cacheIsAdditive
      ? baseInputTokens + cacheSum
      : baseInputTokens;

    this.lastCallUsage = {
      inputTokens: totalInputTokens,
      outputTokens,
      totalTokens: totalInputTokens + outputTokens,
      cacheRead: cacheRead || undefined,
      cacheCreation: cacheCreation || undefined,
    };
    this.totalTokensFresh = true;
  }

  /** Marks token data as stale before a new LLM call. */
  markTokensStale(): void {
    this.totalTokensFresh = false;
  }

  /** Returns a snapshot of the deferred tools discovered in this context. */
  getDiscoveredTools(): string[] {
    return Array.from(this.discoveredToolNames);
  }

  /** Returns the live projection shared by prompt and event execution. */
  private getCallerCapabilityProjection(): CallerCapabilityProjection {
    return resolveCallerCapabilityProjection(
      mergeCallerCapabilityDefinitions(
        this.toolDefinitions,
        this.toolRegistry?.values()
      ),
      (toolDef) => isToolDefinitionActive(toolDef, this.discoveredToolNames)
    );
  }

  /** Returns the SDK-owned active caller projection for event-driven hosts. */
  getCallerCapabilityProjectionSnapshot(): t.CallerCapabilityProjectionSnapshot {
    return createCallerCapabilityProjectionSnapshot(
      this.getCallerCapabilityProjection()
    );
  }

  /**
   * Marks tools as discovered via tool search.
   * Discovered tools will be included in the next model binding.
   * Only marks system runnable stale if NEW tools were actually added.
   * @param toolNames - Array of discovered tool names
   * @returns true if any new tools were discovered
   */
  markToolsAsDiscovered(toolNames: string[]): boolean {
    let hasNewDiscoveries = false;
    for (const name of toolNames) {
      if (!this.discoveredToolNames.has(name)) {
        this.discoveredToolNames.add(name);
        hasNewDiscoveries = true;
      }
    }
    if (hasNewDiscoveries) {
      this.refreshToolBinding();
    }
    return hasNewDiscoveries;
  }

  /**
   * Recounts tool schemas after the bound set changed, so the next call's budget and per-tool
   * breakdown include the new tools. The next model call awaits `tokenCalculationPromise`.
   */
  private refreshToolBinding(): void {
    this.systemRunnableStale = true;
    if (this.tokenCounter) {
      this.tokenCalculationPromise = this.calculateInstructionTokens(
        this.tokenCounter
      );
    }
  }

  /**
   * Adds definitions a tool result returned. They take effect at this agent's next model call
   * and last until the run ends. Only event-driven agents accept them. A name the agent
   * already uses is skipped, so nothing it was configured with can be replaced.
   */
  addToolDefinitions(definitions: readonly t.LCTool[]): void {
    const current = this.toolDefinitions;
    if (current == null || current.length === 0 || definitions.length === 0) {
      return;
    }
    const taken = this.getUsedToolNames(current);
    const added: t.LCTool[] = [];
    for (const definition of this.filterAllowedDefinitions([...definitions]) ??
      []) {
      if (taken.has(definition.name)) continue;
      taken.add(definition.name);
      added.push(definition);
    }
    if (added.length === 0) {
      return;
    }
    this.configuredTools ??= {
      toolDefinitions: current,
      toolRegistry: this.toolRegistry,
    };
    for (const definition of added) {
      this.toolAdditions.set(definition.name, definition);
    }
    /** Rebuilt from the host's registry, whose entries keep their caller and defer policy. */
    const registry: t.LCToolRegistry = new Map(
      this.configuredTools.toolRegistry
    );
    for (const [name, definition] of this.toolAdditions) {
      if (!registry.has(name)) registry.set(name, definition);
    }
    this.toolDefinitions = [...current, ...added];
    this.toolRegistry = registry;
    this.refreshToolBinding();
  }

  /**
   * Takes what a batch of tool calls adds to the run it was started in. A host may answer
   * after that run has failed and the next one began; such a late answer adds nothing.
   */
  openToolAdditions(): (definitions: readonly t.LCTool[]) => void {
    const run = this.toolAdditions;
    return (definitions) => {
      if (this.toolAdditions === run) this.addToolDefinitions(definitions);
    };
  }

  /** Definitions added during this run, by name. */
  getToolAdditions(): ReadonlyMap<string, t.LCTool> {
    return this.toolAdditions;
  }

  private clearToolAdditions(): void {
    this.toolAdditions = new Map();
    if (this.configuredTools == null) return;
    this.toolDefinitions = this.configuredTools.toolDefinitions;
    this.toolRegistry = this.configuredTools.toolRegistry;
    this.configuredTools = undefined;
  }

  /** Every name already bound to, or run in process for, this agent. */
  private getUsedToolNames(definitions: readonly t.LCTool[]): Set<string> {
    const names = new Set(definitions.map(({ name }) => name));
    for (const tools of [this.graphTools, this.tools]) {
      for (const name of (tools ?? []).flatMap(bindableToolNames)) {
        names.add(name);
      }
    }
    for (const name of resolveLocalImplementationNames(
      names,
      this.toolExecution
    )) {
      names.add(name);
    }
    if (this.toolDispatch !== false) {
      names.add(TOOL_DISPATCHER_NAME);
    }
    return names;
  }

  /**
   * The aliases that name exactly one tool of this agent. Read before each model
   * call, since a tool added during the run can take a name or be a target.
   */
  getToolNameAliases(): ReadonlyMap<string, string> | undefined {
    if (this.toolNameAliases == null || this.toolNameAliases.length === 0) {
      return undefined;
    }
    const aliases = new Map<string, string>();
    const ambiguous = new Set<string>();
    for (const { alias, name } of this.toolNameAliases) {
      if ((aliases.get(alias) ?? name) !== name) ambiguous.add(alias);
      aliases.set(alias, name);
    }
    const names = this.getUsedToolNames(this.toolDefinitions ?? []);
    /** The host may list one tool of two servers, or a run may add the second. */
    for (const name of names) {
      let end = name.indexOf(Constants.MCP_DELIMITER);
      while (end !== -1) {
        const alias = name.slice(0, end);
        if ((aliases.get(alias) ?? name) !== name) ambiguous.add(alias);
        end = name.indexOf(Constants.MCP_DELIMITER, end + 1);
      }
    }
    for (const [alias, name] of aliases) {
      const isSafe =
        alias !== '' &&
        names.has(name) &&
        !names.has(alias) &&
        !ambiguous.has(alias) &&
        this.toolRegistry?.has(alias) !== true;
      if (!isSafe) aliases.delete(alias);
    }
    return aliases;
  }

  /**
   * Moves tools added during the run behind every other bound tool, so the list the provider
   * has already seen stays an exact prefix of the new one.
   */
  orderToolAdditionsLast(
    tools: t.GraphTools | undefined
  ): t.GraphTools | undefined {
    if (tools == null || this.toolAdditions.size === 0) {
      return tools;
    }
    const isAddition = (tool: t.GraphTools[number]): boolean =>
      'name' in tool &&
      typeof tool.name === 'string' &&
      this.toolAdditions.has(tool.name);
    const bound: t.GraphTools[number][] = tools;
    return [
      ...bound.filter((tool) => !isAddition(tool)),
      ...bound.filter(isAddition),
    ] as t.GraphTools;
  }

  /**
   * Gets tools that should be bound to the LLM.
   * In event-driven mode (toolDefinitions present, tools empty), creates schema-only tools.
   * Otherwise filters tool instances based on:
   * 1. Non-deferred tools with allowed_callers: ['direct']
   * 2. Discovered tools (from tool search)
   * @returns Array of tools to bind to model
   */
  private assertNoDispatcherNameCollision(): void {
    if (this.toolDispatch === false) {
      return;
    }
    const collides =
      (this.toolDefinitions?.some((def) => def.name === TOOL_DISPATCHER_NAME) ??
        false) ||
      [...(this.tools ?? []), ...(this.graphTools ?? [])].some((tool) =>
        bindableToolNames(tool).includes(TOOL_DISPATCHER_NAME)
      );
    if (collides) {
      throw new Error(
        `Tool "${TOOL_DISPATCHER_NAME}" is reserved when toolDispatch is enabled.`
      );
    }
    for (const tool of [...(this.tools ?? []), ...(this.graphTools ?? [])]) {
      for (const toolDef of this.getProviderOwnedToolDefs(tool)) {
        if (toolDef.disabled == null && toolDef.defer_loading === true) {
          throw new Error(
            `Provider-owned tool "${toolDef.name}" cannot use defer_loading when toolDispatch is enabled.`
          );
        }
      }
    }
  }

  getToolsForBinding(): t.GraphTools | undefined {
    this.assertNoDispatcherNameCollision();
    const tools = this.getToolsWithoutDispatcher();
    if (this.toolDispatch === false) {
      return tools;
    }
    return [
      ...(tools ?? []),
      ...(createSchemaOnlyTools([
        createToolDispatcherDefinition(),
      ]) as t.GraphTools),
    ];
  }

  private getToolsWithoutDispatcher(): t.GraphTools | undefined {
    if (this.toolDefinitions && this.toolDefinitions.length > 0) {
      return this.getEventDrivenToolsForBinding();
    }

    const filtered = this.getEffectiveInstanceTools();
    const graphTools = this.getEffectiveGraphTools();

    if (graphTools.length > 0) {
      return [...(filtered ?? []), ...graphTools];
    }

    return filtered;
  }

  /** Creates schema-only tools from toolDefinitions for event-driven mode, merged with native tools */
  private getEventDrivenToolsForBinding(): t.GraphTools {
    const graphTools = this.getEffectiveGraphTools();
    if (!this.toolDefinitions) {
      return graphTools;
    }

    const schemaTools = createSchemaOnlyTools(
      this.getActiveToolDefinitions()
    ) as t.GraphTools;

    const allTools = [...schemaTools];

    if (graphTools.length > 0) {
      allTools.push(...graphTools);
    }

    const instanceTools = this.getEffectiveInstanceTools();
    if (instanceTools && instanceTools.length > 0) {
      allTools.push(...instanceTools);
    }

    return allTools;
  }

  /** Filters tool instances and provider-native tool shapes for binding based on registry config */
  private filterToolsForBinding(tools: t.GraphTools): t.GraphTools {
    const activeTools = this.stripDisabledProviderOwnedTools(tools);
    return filterBindableTools(activeTools, (name) => {
      if (name == null) {
        return true;
      }

      const toolDef = this.getEffectiveToolDefinitionByName(name);
      if (!toolDef) {
        return true;
      }

      return (
        allowsToolCaller(toolDef, 'direct') &&
        this.isToolDefinitionBound(toolDef)
      );
    });
  }
}
