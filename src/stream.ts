// src/stream.ts
import type { ToolCall, ToolCallChunk } from '@langchain/core/messages/tool';
import type { ChatOpenAIReasoningSummary } from '@langchain/openai';
import type { AIMessageChunk } from '@langchain/core/messages';
import type { AgentContext, InlineTextState } from '@/agents/AgentContext';
import type { RunBreakerScope } from '@/llm/streamLimits';
import type { StandardGraph } from '@/graphs';
import type * as t from '@/types';
import {
  claimStreamLimitCharge,
  combineCompleteToolCalls,
  enforceCompleteToolCallArgLimit,
  enforceStreamedToolCallArgLimit,
  enforceStreamDeltaEventLimit,
  requiresStreamLimitAccounting,
  StreamLimitExceededError,
  STREAM_LIMIT_ATTEMPT_KEY,
  STREAM_LIMIT_EPOCH_KEY,
  resolveGenerationKey,
} from '@/llm/streamLimits';
import {
  getStreamedToolCallSeal,
  getStreamedToolCallAdapter,
  streamedToolCallAdapterAllowsSequentialSeal,
  type StreamedToolCallSeal,
} from '@/tools/streamedToolCallSeals';
import {
  ToolCallTypes,
  ContentTypes,
  GraphEvents,
  StepTypes,
  Providers,
  Constants,
  CODE_EXECUTION_TOOLS,
  LOCAL_CODING_BUNDLE_NAMES,
} from '@/common';
import {
  getMessageCreationContentMetadata,
  splitAssistantTextContentByPhase,
} from '@/messages/assistantPhase';
import {
  buildToolExecutionRequestPlan,
  coerceRecordArgs,
  normalizeError,
} from '@/tools/eagerEventExecution';
import {
  serializeStructuredValueBounded,
  serializeToolContentBounded,
} from '@/utils/toolContent';
import {
  handleServerToolResult,
  handleToolCallChunks,
  handleToolCalls,
} from '@/tools/handlers';
import {
  calculateMaxToolResultChars,
  truncateToolResultContent,
} from '@/utils/truncation';
import {
  createToolCallsDispatchedEvent,
  safeDispatchCustomEvent,
} from '@/utils/events';
import { resolveToolOutcome, outcomeFieldsFromResult } from '@/tools/intentArg';
import { snapshotValidatedModelChunk } from '@/graphs/acceptedModelResponse';
import { resolveEffectiveToolDefinition } from '@/tools/CallerCapabilities';
import { ProviderTextProtectionError } from '@/protection/providerText';
import { TOOL_OUTPUT_REF_PATTERN } from '@/tools/toolOutputReferences';
import { getGoogleGroundingMetadata } from '@/tools/search/google';
import { formatToolErrorContent } from '@/tools/toolErrorContent';
import { PreparedSubagentError } from '@/tools/preparedSubagents';
import { responsesSummaryText } from '@/messages/reasoningTypes';
import { TOOL_DISPATCHER_NAME } from '@/tools/toolDispatch';
import { resolveClientOptionsModel } from '@/llm/request';
import { applyTextEdits } from '@/tools/search/citations';
import { isReasoningContentBlock } from '@/messages/core';
import { composeAbortSignals } from '@/utils/misc';
import { isGoogleLike } from '@/utils/llm';
import { getMessageId } from '@/messages';

const LOCAL_CODING_BUNDLE_NAME_SET: ReadonlySet<string> = new Set(
  LOCAL_CODING_BUNDLE_NAMES
);

type ReasoningSummaryLike = {
  summary?: Array<{ text?: string }>;
};

const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';
const OPEN_TAGS = ['<think>', '<thinking>'] as const;
const MAX_TAG = 11;

export type InlinePiece = {
  type: ContentTypes.TEXT | ContentTypes.THINK;
  content: string;
  closed?: boolean;
};

function matchTag(text: string, tags: readonly string[], start = 0): string | 'partial' | undefined {
  const lower = text.slice(start, start + MAX_TAG).toLowerCase();
  return tags.find((tag) => lower.startsWith(tag)) ?? (tags.some((tag) => tag.startsWith(lower)) ? 'partial' : undefined);
}

function pushInlinePiece(pieces: InlinePiece[], type: ContentTypes.TEXT | ContentTypes.THINK, content: string, closed = false): void {
  if (content === '') return;
  const prev = pieces.at(-1);
  if (prev != null && prev.type === type && prev.closed !== true) {
    prev.content += content;
    if (closed) prev.closed = true;
    return;
  }
  pieces.push(closed ? { type, content, closed: true } : { type, content });
}

function stepCode(s: InlineTextState, ch: string): void {
  if (ch === '`' || ch === '~') {
    if (s.runChar === ch) { s.runLen = (s.runLen ?? 0) + 1; return; }
    stepCode(s, '');
    const indent = s.indent ?? 0;
    s.runChar = ch; s.runLen = 1; s.runStart = indent >= 0 && indent <= 3; s.col = 1; s.indent = -1;
    return;
  }
  if (s.runChar != null) {
    const c = s.runChar, n = s.runLen ?? 0, atStart = s.runStart === true;
    s.runChar = undefined; s.runLen = 0;
    if (s.fence != null && atStart && c === s.fence[0] && n >= s.fence.length && (ch === '\n' || ch === '\r' || ch === ' ' || ch === '\t')) {
      if (ch === '\n' || ch === '\r') s.fence = undefined; else s.col = -2;
    } else if (s.fence == null && (s.ticks ?? 0) === 0 && atStart && n >= 3) {
      s.fence = c.repeat(n);
    } else if (s.fence == null && c === '`') {
      const t = s.ticks ?? 0;
      if (t === 0) s.ticks = n; else if (t === n) s.ticks = 0;
    }
  }
  if (ch === '') return;
  if (ch === '\n') {
    if (s.col === -2) s.fence = undefined;
    s.ticks = 0;
    s.col = 0;
    s.indent = 0;
  } else if (ch === ' ') {
    if ((s.indent ?? 0) >= 0) s.indent = (s.indent ?? 0) + 1;
    if (s.col !== -1 && s.col !== -2) s.col = 1;
  } else if (ch === '\t') {
    s.indent = -1;
    if (s.col !== -1 && s.col !== -2) s.col = 1;
  } else if (ch !== '\r') {
    s.col = 1;
    s.indent = -1;
  }
}

/**
 * Splits inline `<think>` / `<thinking>` tags across chunks or a whole reply.
 * Tags match case-insensitively and normalize to `<think>` / `</think>` in
 * reasoning pieces. Opening tags match only outside Markdown code fences and
 * single-line inline code spans at a block boundary (reply start, column 0
 * after newline, or right after a closing tag).
 */
export function splitThinkTags(state: InlineTextState, content: string, final = false): InlinePiece[] {
  const pieces: InlinePiece[] = [];
  const text = state.held + content;
  state.held = '';
  if (text === '') return pieces;
  let i = 0;
  if (!state.started && state.closeTag == null) {
    const ws = text.search(/\S/);
    const matched = ws === -1 ? 'partial' : matchTag(text, OPEN_TAGS, ws);
    if (matched === 'partial' && !final) {
      state.held = text;
      return pieces;
    }
    state.started = true;
    state.col = 0;
    if (matched != null && matched !== 'partial') {
      state.closeTag = matched === '<think>' ? '</think>' : '</thinking>';
      pushInlinePiece(pieces, ContentTypes.THINK, THINK_OPEN);
      i = ws + matched.length;
    }
  }
  while (i < text.length) {
    const inThink = state.closeTag != null;
    const kind = inThink ? ContentTypes.THINK : ContentTypes.TEXT;
    let lt = i;
    if (inThink) {
      lt = text.indexOf('<', i);
      if (lt === -1) lt = text.length;
    } else {
      while (lt < text.length && !(text[lt] === '<' && state.runChar == null && state.fence == null && (state.ticks ?? 0) === 0 && ((state.col ?? 0) === 0 || state.col === -1))) {
        stepCode(state, text[lt++]);
      }
    }
    pushInlinePiece(pieces, kind, text.slice(i, lt));
    if (lt >= text.length) break;
    const matched = matchTag(text, state.closeTag != null ? [state.closeTag] : OPEN_TAGS, lt);
    if (matched === 'partial') {
      const rest = text.slice(lt);
      if (final) pushInlinePiece(pieces, kind, rest);
      else state.held = rest;
      break;
    }
    if (matched == null) {
      if (!inThink) stepCode(state, '<');
      pushInlinePiece(pieces, kind, '<');
      i = lt + 1;
      continue;
    }
    if (inThink) {
      pushInlinePiece(pieces, ContentTypes.THINK, THINK_CLOSE, true);
      Object.assign(state, { closeTag: undefined, col: -1, indent: 0, fence: undefined, ticks: 0, runChar: undefined, runLen: 0 });
    } else {
      state.closeTag = matched === '<think>' ? '</think>' : '</thinking>';
      state.col = 1;
      pushInlinePiece(pieces, ContentTypes.THINK, THINK_OPEN);
    }
    i = lt + matched.length;
  }
  return pieces;
}

export function splitInlineContent(content: unknown): InlinePiece[] | undefined {
  const text = plainInlineText(content, true);
  if (text == null || text === '') return undefined;
  const pieces = splitThinkTags({ started: false, held: '' }, text, true);
  return typeof content === 'string' || pieces.some((p) => p.type === ContentTypes.THINK) ? pieces : undefined;
}

export function plainInlineText(content: unknown, allowToolUse = false): string | undefined {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content) || content.length === 0) return undefined;
  let out = '';
  for (const part of content as Array<{ type?: unknown; text?: unknown; citations?: unknown; edits?: unknown; phase?: unknown; annotations?: unknown; tool_call_ids?: unknown } | null>) {
    if (part == null) return undefined;
    if (allowToolUse && part.type === 'tool_use') continue;
    if ((part.type !== ContentTypes.TEXT && part.type !== 'text_delta') || typeof part.text !== 'string') return undefined;
    if (part.citations != null || part.edits != null || part.phase != null || part.annotations != null || part.tool_call_ids != null) return undefined;
    out += part.text;
  }
  return out;
}

function noteBypassedText(inlineText: InlineTextState, content: unknown): void {
  if (inlineText.closeTag != null) return;
  let text = '';
  if (typeof content === 'string') text = content;
  else if (Array.isArray(content)) {
    for (const part of content as Array<{ text?: unknown } | null>) {
      if (typeof part?.text === 'string') text += part.text;
    }
  }
  if (text === '') return;
  inlineText.started = true;
  for (const ch of text) stepCode(inlineText, ch);
}

/** Inline `<think>` / `<thinking>` state for this model attempt; an earlier attempt's is dropped. */
function getInlineText(
  agentContext: AgentContext,
  attempt: number | undefined
): InlineTextState {
  const current = agentContext.inlineText;
  if (current != null && current.attempt === attempt) {
    return current;
  }
  const inlineText: InlineTextState = { attempt, started: false, held: '' };
  agentContext.inlineText = inlineText;
  if (
    agentContext.currentTokenType === ContentTypes.THINK &&
    agentContext.tokenTypeSwitch === 'content'
  ) {
    agentContext.currentTokenType = ContentTypes.TEXT;
  }
  return inlineText;
}

function takeInlinePieces(
  inlineText: InlineTextState,
  content: string,
  metadata?: Record<string, unknown>
): InlinePiece[] {
  const pieces = splitThinkTags(inlineText, content);
  inlineText.metadata = inlineText.held !== '' ? metadata : undefined;
  return pieces;
}

function setInlineTokenType(
  agentContext: AgentContext,
  piece: InlinePiece
): void {
  const inlineText = agentContext.inlineText;
  if (inlineText?.closed === true) {
    agentContext.reasoningTransitionCount++;
    inlineText.closed = false;
  }
  if (piece.type === ContentTypes.THINK) {
    agentContext.currentTokenType = ContentTypes.THINK;
    agentContext.tokenTypeSwitch = 'content';
    if (inlineText != null) inlineText.closed = piece.closed === true;
    return;
  }
  if (agentContext.currentTokenType !== ContentTypes.TEXT) {
    agentContext.currentTokenType = ContentTypes.TEXT;
    agentContext.tokenTypeSwitch = 'content';
  }
}

async function dispatchInlinePiece({
  graph,
  piece,
  metadata,
}: {
  graph: StandardGraph;
  piece: InlinePiece;
  metadata?: Record<string, unknown>;
}): Promise<void> {
  const stepKey = graph.getStepKey(metadata);
  const messageId = getMessageId(stepKey, graph) ?? '';
  if (messageId) {
    await graph.dispatchRunStep(
      stepKey,
      {
        type: StepTypes.MESSAGE_CREATION,
        message_creation: { message_id: messageId, content_type: piece.type },
      },
      metadata
    );
  }
  const stepId = graph.getStepIdByKey(stepKey);
  if (graph.getRunStep(stepId)?.type === StepTypes.TOOL_CALLS) {
    return;
  }
  if (piece.type === ContentTypes.THINK) {
    await graph.dispatchReasoningDelta(
      stepId,
      { content: [{ type: ContentTypes.THINK, think: piece.content }] },
      metadata
    );
    return;
  }
  await graph.dispatchMessageDelta(
    stepId,
    { content: [{ type: ContentTypes.TEXT, text: piece.content }] },
    metadata
  );
}

export async function dispatchInlinePieces(
  graph: StandardGraph,
  agentContext: AgentContext,
  pieces: InlinePiece[],
  metadata?: Record<string, unknown>
): Promise<void> {
  agentContext.inlineText ??= { started: false, held: '' };
  for (const piece of pieces) {
    setInlineTokenType(agentContext, piece);
    await dispatchInlinePiece({ graph, piece, metadata });
  }
}

export function isInlineFlushBlocked(error: unknown): boolean {
  return error instanceof StreamLimitExceededError || error instanceof PreparedSubagentError || error instanceof ProviderTextProtectionError;
}

export async function flushInlineText(
  graph: StandardGraph,
  metadata?: Record<string, unknown>,
  discard = false
): Promise<void> {
  let contexts: Iterable<AgentContext> = [];
  if (metadata != null) {
    if (typeof metadata.langgraph_node !== 'string') return;
    try { contexts = [graph.getAgentContext(metadata)]; } catch { return; }
  } else if ((graph.agentContexts as Map<string, AgentContext> | undefined) != null) {
    contexts = graph.agentContexts.values();
  }
  for (const agentContext of contexts) {
    if (discard) { agentContext.inlineText = undefined; continue; }
    const inlineText = agentContext.inlineText;
    if (inlineText == null || inlineText.held === '') continue;
    const target = metadata ?? inlineText.metadata;
    inlineText.metadata = undefined;
    const pieces = splitThinkTags(inlineText, '', true);
    if (target == null) continue;
    await dispatchInlinePieces(graph, agentContext, pieces, target);
  }
}

function getNonEmptyValue(possibleValues: string[]): string | undefined {
  for (const value of possibleValues) {
    if (value && value.trim() !== '') {
      return value;
    }
  }
  return undefined;
}

function isBatchSensitiveToolExecution(
  graph: StandardGraph,
  metadata?: Record<string, unknown>
): boolean {
  /**
   * Resolve the hook-session id exactly the way ToolNode will: its hook
   * lookups read `config.configurable.run_id` ONLY, so that source wins here
   * too (a subagent child graph carries its own `graph.runId`, but its
   * ToolNode executes hooks under the PARENT's inherited configurable run
   * id). The metadata / graph.runId fallbacks only apply when no
   * configurable id exists and can only be conservative — a false positive
   * merely skips eager prestart.
   */
  const runId =
    (graph.config?.configurable?.run_id as string | undefined) ??
    (metadata?.run_id as string | undefined) ??
    graph.runId;
  return (
    graph.hookRegistry?.hasResultAlteringHooks(runId) === true ||
    graph.humanInTheLoop?.enabled === true
  );
}

function hasToolOutputReference(value: unknown): boolean {
  if (typeof value === 'string') {
    return TOOL_OUTPUT_REF_PATTERN.test(value);
  }
  if (Array.isArray(value)) {
    return value.some((item) => hasToolOutputReference(item));
  }
  if (value !== null && typeof value === 'object') {
    return Object.values(value as Record<string, unknown>).some((item) =>
      hasToolOutputReference(item)
    );
  }
  return false;
}

function hasAnthropicServerToolId(toolCall: ToolCall): boolean {
  return (
    toolCall.id?.startsWith(Constants.ANTHROPIC_SERVER_TOOL_PREFIX) ?? false
  );
}

function isEagerExecutionExcludedTool(
  name: string,
  graph: StandardGraph,
  toolDefinitions: ReadonlyMap<string, t.LCTool>,
  agentContext?: AgentContext
): boolean {
  if (name === '') {
    return false;
  }
  const excluded = graph.eagerEventToolExecution?.excludeToolNames;
  if (excluded != null && excluded.includes(name)) {
    return true;
  }
  // A protected result must be inspected before its completion is published,
  // which only the committed ToolNode path guarantees.
  if (graph.toolResultProtection?.toolNames.includes(name) === true) {
    return true;
  }
  // ToolNode unwraps dispatched calls and refuses disabled tools; a prestart
  // would run them before that happens.
  const effectiveDef = resolveEffectiveToolDefinition(
    toolDefinitions.get(name),
    agentContext?.toolRegistry?.get(name)
  );
  const dispatch = (agentContext?.toolDispatch ?? false) !== false;
  if (
    (dispatch && name === TOOL_DISPATCHER_NAME) ||
    effectiveDef?.disabled != null ||
    (dispatch && effectiveDef?.defer_loading === true)
  ) {
    return true;
  }
  // Run-scoped circuit breaker: once a prestart for this tool diverged from
  // the final request ("changed after eager execution started"), stop
  // prestarting it so the model's retry executes normally instead of
  // re-diverging in a loop (LibreChat#14371).
  if (
    (graph.eagerEventToolSuppressions as Set<string> | undefined)?.has(name) ===
    true
  ) {
    return true;
  }
  // A code-session participant writes to the shared sandbox, so it is
  // side-effecting: never prestart it speculatively (a revised/superseded turn
  // would leave the write applied). Implies exclusion without the host having
  // to also list the name in excludeToolNames.
  if (graph.codeSessionToolNames?.includes(name) === true) {
    return true;
  }
  // With stateful sessions on, execute_code/bash run against a DURABLE warm
  // runtime. Speculative prestart there is unsafe: if the model revises the
  // args, ToolNode discards the eager result but the mutation has already
  // landed in the session workspace, corrupting later runs. Stateless mode
  // uses a throwaway VM per call, so eager prestart stays safe there.
  if (!CODE_EXECUTION_TOOLS.has(name)) {
    return false;
  }
  if (graph.toolExecution?.sandbox?.statefulSessions === true) {
    return true;
  }
  // A non-default code-session partition is the trusted per-agent signal that
  // this call must remain isolated from the graph-wide stateless session. The
  // actual tool factory may route it to a durable backend, which the stream
  // layer cannot inspect in event-driven mode. Conservatively avoid speculative
  // execution for these calls so discarded eager results cannot mutate that
  // agent's workspace.
  return (
    agentContext?.codeSessionKey != null &&
    agentContext.codeSessionKey !== Constants.EXECUTE_CODE
  );
}

function isDirectGraphTool(
  name: string,
  agentContext: AgentContext | undefined
): boolean {
  if (name.startsWith(Constants.LC_TRANSFER_TO_)) {
    return true;
  }
  return (
    (agentContext?.graphTools as t.GenericTool[] | undefined)?.some(
      (tool) => 'name' in tool && tool.name === name
    ) === true
  );
}

function isDirectLocalTool(name: string, graph: StandardGraph): boolean {
  const toolExecution = graph.toolExecution;
  const engine = toolExecution?.engine;
  if (
    toolExecution == null ||
    (engine !== 'local' && engine !== 'cloudflare-sandbox')
  ) {
    return false;
  }
  const includeCodingTools =
    engine === 'cloudflare-sandbox'
      ? toolExecution.cloudflare?.includeCodingTools
      : toolExecution.local?.includeCodingTools;
  if (includeCodingTools === false) {
    return CODE_EXECUTION_TOOLS.has(name);
  }
  return LOCAL_CODING_BUNDLE_NAME_SET.has(name);
}

function toCodeEnvFile(file: t.FileRef, execSessionId: string): t.CodeEnvFile {
  const base = {
    id: file.id,
    resource_id: file.resource_id ?? file.id,
    name: file.name,
    storage_session_id: file.storage_session_id ?? execSessionId,
  };
  const kind = file.kind ?? 'user';
  if (kind === 'skill' && file.version != null) {
    return { ...base, kind: 'skill', version: file.version };
  }
  if (kind === 'agent') {
    return { ...base, kind: 'agent' };
  }
  return { ...base, kind: 'user' };
}

function getCodeSessionContext(
  graph: StandardGraph,
  name: string,
  agentContext?: AgentContext
): t.ToolCallRequest['codeSessionContext'] | undefined {
  if (
    !CODE_EXECUTION_TOOLS.has(name) &&
    name !== Constants.SKILL_TOOL &&
    name !== Constants.READ_FILE &&
    graph.codeSessionToolNames?.includes(name) !== true
  ) {
    return undefined;
  }

  const codeSession = graph.sessions.get(
    agentContext?.codeSessionKey ?? Constants.EXECUTE_CODE
  ) as t.CodeSessionContext | undefined;
  if (codeSession?.session_id == null || codeSession.session_id === '') {
    return undefined;
  }

  return {
    session_id: codeSession.session_id,
    files: codeSession.files?.map((file) =>
      toCodeEnvFile(file, codeSession.session_id)
    ),
  };
}

function isEagerToolExecutionEnabledForBatch(args: {
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
  agentContext?: AgentContext;
}): boolean {
  const { graph, metadata, agentContext } = args;
  if (graph.eagerEventToolExecution?.enabled !== true) {
    return false;
  }
  if ((agentContext?.toolDefinitions?.length ?? 0) === 0) {
    return false;
  }
  if (isBatchSensitiveToolExecution(graph, metadata)) {
    return false;
  }
  if (
    metadata?.[Constants.PROGRAMMATIC_TOOL_CALLING] === true ||
    metadata?.[Constants.BASH_PROGRAMMATIC_TOOL_CALLING] === true
  ) {
    return false;
  }
  if (
    graph.handlerRegistry?.getHandler(GraphEvents.ON_TOOL_EXECUTE) == null &&
    graph.eventToolExecutionAvailable !== true
  ) {
    return false;
  }
  return true;
}

function hasFinalToolCallSignal(chunk: Partial<AIMessageChunk>): boolean {
  const metadata = chunk.response_metadata as
    | Record<string, unknown>
    | undefined;
  const finishReason =
    metadata?.finish_reason ??
    metadata?.finishReason ??
    metadata?.stop_reason ??
    metadata?.stopReason;
  return finishReason === 'tool_calls' || finishReason === 'tool_use';
}

function canPrestartSequentialStreamedToolChunks(
  agentContext: AgentContext | undefined
): boolean {
  // Anthropic seals each prior streamed tool-use block when the next indexed
  // tool-use block begins. Live Kimi/Moonshot streams can still revise prior
  // args after advancing to the next index, so keep those on the final
  // tool-call path unless they grow an explicit adapter seal.
  return agentContext?.provider === Providers.ANTHROPIC;
}

function hasExplicitStreamedToolCallSeals(
  chunk: Partial<AIMessageChunk>
): boolean {
  return (
    getStreamedToolCallAdapter(
      chunk.response_metadata as Record<string, unknown> | undefined
    ) != null
  );
}

/**
 * True when a provider adapter marked every tool call on this chunk as
 * complete on arrival (seal kind `all`), e.g. Google GenAI / Vertex AI, whose
 * protocol delivers function calls as whole objects rather than arg deltas.
 */
function hasOnArrivalToolCallSeal(chunk: Partial<AIMessageChunk>): boolean {
  const metadata = chunk.response_metadata as
    | Record<string, unknown>
    | undefined;
  return (
    getStreamedToolCallAdapter(metadata) != null &&
    getStreamedToolCallSeal(metadata)?.kind === 'all'
  );
}

function hasDirectToolCallInBatch(args: {
  graph: StandardGraph;
  agentContext?: AgentContext;
  toolCalls: ToolCall[];
}): boolean {
  const { graph, agentContext, toolCalls } = args;
  return toolCalls.some(
    (toolCall) =>
      toolCall.name !== '' &&
      (isDirectGraphTool(toolCall.name, agentContext) ||
        isDirectLocalTool(toolCall.name, graph))
  );
}

function hasPotentialDirectToolInStreamContext(args: {
  graph: StandardGraph;
  agentContext?: AgentContext;
}): boolean {
  const { graph, agentContext } = args;
  const engine = graph.toolExecution?.engine;
  if (engine === 'local' || engine === 'cloudflare-sandbox') {
    return true;
  }
  if ((agentContext?.graphTools?.length ?? 0) > 0) {
    return true;
  }
  return false;
}

function hasDirectToolCallChunkInBatch(args: {
  graph: StandardGraph;
  agentContext?: AgentContext;
  toolCallChunks?: ToolCallChunk[];
}): boolean {
  const { graph, agentContext, toolCallChunks } = args;
  return (
    toolCallChunks?.some(
      (toolCallChunk) =>
        toolCallChunk.name != null &&
        toolCallChunk.name !== '' &&
        (isDirectGraphTool(toolCallChunk.name, agentContext) ||
          isDirectLocalTool(toolCallChunk.name, graph))
    ) === true
  );
}

function hasDirectToolCallChunkStateInStep(args: {
  graph: StandardGraph;
  agentContext?: AgentContext;
  stepKey: string;
}): boolean {
  const { graph, agentContext, stepKey } = args;
  const prefix = `${stepKey}\u0000`;
  for (const [key, state] of graph.eagerEventToolCallChunks) {
    if (!key.startsWith(prefix)) {
      continue;
    }
    const name = state.name;
    if (
      name != null &&
      name !== '' &&
      (isDirectGraphTool(name, agentContext) || isDirectLocalTool(name, graph))
    ) {
      return true;
    }
  }
  return false;
}

function isGoogleServerSideToolContentPart(
  contentPart: t.MessageContentComplex
): boolean {
  return contentPart.type === 'toolCall' || contentPart.type === 'toolResponse';
}

function isReasoningContentPart(contentPart: t.MessageContentComplex): boolean {
  return (
    (contentPart.type?.startsWith(ContentTypes.THINKING) ?? false) ||
    (contentPart.type?.startsWith(ContentTypes.REASONING) ?? false) ||
    (contentPart.type?.startsWith(ContentTypes.REASONING_CONTENT) ?? false) ||
    contentPart.type === 'redacted_thinking'
  );
}

function isTextContentPart(contentPart: t.MessageContentComplex): boolean {
  return contentPart.type?.startsWith(ContentTypes.TEXT) ?? false;
}

function getReasoningTextFromContentPart(
  contentPart: t.MessageContentComplex
): string {
  return (
    (contentPart as t.ThinkingContentText).thinking ??
    (contentPart as Partial<t.GoogleReasoningContentText>).reasoning ??
    (contentPart as Partial<t.BedrockReasoningContentText>).reasoningText
      ?.text ??
    ''
  );
}

interface SignedReasoningPart {
  type?: string;
  thinking?: string;
  reasoning?: string;
  signature?: string;
  data?: string;
  reasoningText?: { text?: string; signature?: string };
  redactedContent?: string;
}

/** The signed blocks a streamed reasoning part carries, tagged with the model that served the call. */
function getReasoningReplay(
  contentPart: t.MessageContentComplex,
  model: string | undefined
): t.ProviderReasoningReplay | undefined {
  const part = contentPart as SignedReasoningPart;
  if (model == null || model === '') {
    return undefined;
  }
  const hasSignature = typeof part.signature === 'string';
  if (
    part.type === ContentTypes.THINKING ||
    (part.type === ContentTypes.REASONING && hasSignature)
  ) {
    const thinking =
      part.type === ContentTypes.THINKING ? part.thinking : part.reasoning;
    if (typeof thinking !== 'string' && !hasSignature) {
      return undefined;
    }
    return {
      anthropic: {
        model,
        blocks: [
          {
            type: ContentTypes.THINKING,
            ...(typeof thinking === 'string' && { thinking }),
            ...(hasSignature && { signature: part.signature }),
          },
        ],
      },
    };
  }
  if (
    part.type === 'redacted_thinking' &&
    part.data != null &&
    part.data !== ''
  ) {
    return {
      anthropic: {
        model,
        blocks: [{ type: 'redacted_thinking', data: part.data }],
      },
    };
  }
  if (part.type !== ContentTypes.REASONING_CONTENT) {
    return undefined;
  }
  const { text, signature } = part.reasoningText ?? {};
  if (typeof text === 'string' || typeof signature === 'string') {
    return {
      bedrock: {
        model,
        blocks: [
          {
            type: ContentTypes.REASONING_CONTENT,
            reasoningText: {
              ...(typeof text === 'string' && { text }),
              ...(typeof signature === 'string' && { signature }),
            },
          },
        ],
      },
    };
  }
  if (part.redactedContent != null && part.redactedContent !== '') {
    return {
      bedrock: {
        model,
        blocks: [
          {
            type: ContentTypes.REASONING_CONTENT,
            redactedContent: part.redactedContent,
          },
        ],
      },
    };
  }
  return undefined;
}

function getReasoningTextFromChunk(
  chunk: Partial<AIMessageChunk>,
  agentContext: AgentContext
): string {
  const reasoning = chunk.additional_kwargs?.[agentContext.reasoningKey] as
    | string
    | Partial<ChatOpenAIReasoningSummary>
    | undefined;
  if (typeof reasoning === 'string') {
    return reasoning;
  }
  return reasoning?.summary?.[0]?.text ?? '';
}

const googleServerSideToolStepIdsByGraph = new WeakMap<
  StandardGraph,
  Set<string>
>();

function markGoogleServerSideToolMessageStep(
  graph: StandardGraph,
  stepId: string
): void {
  const stepIds = googleServerSideToolStepIdsByGraph.get(graph) ?? new Set();
  stepIds.add(stepId);
  googleServerSideToolStepIdsByGraph.set(graph, stepIds);
}

function isGoogleServerSideToolMessageStep(
  graph: StandardGraph,
  stepId: string
): boolean {
  return googleServerSideToolStepIdsByGraph.get(graph)?.has(stepId) === true;
}

function shouldStartFreshMessageStepAfterGoogleServerSideTool({
  graph,
  stepId,
  runStep,
  content,
}: {
  graph: StandardGraph;
  stepId: string;
  runStep?: t.RunStep;
  content: string | t.MessageContentComplex[];
}): boolean {
  if (
    runStep?.type !== StepTypes.MESSAGE_CREATION ||
    !isGoogleServerSideToolMessageStep(graph, stepId)
  ) {
    return false;
  }
  if (typeof content === 'string') {
    return true;
  }
  return (
    content.every((c) => isTextContentPart(c)) ||
    content.every((c) => isReasoningContentBlock(c))
  );
}

async function dispatchMessageCreationStep({
  graph,
  stepKey,
  content,
  contentType,
  metadata,
}: {
  graph: StandardGraph;
  stepKey: string;
  content?: string | t.MessageContentComplex[];
  contentType?: ContentTypes.TEXT | ContentTypes.THINK;
  metadata?: Record<string, unknown>;
}): Promise<string> {
  const messageId = getMessageId(stepKey, graph, true) ?? '';
  return graph.dispatchRunStep(
    stepKey,
    {
      type: StepTypes.MESSAGE_CREATION,
      message_creation: {
        message_id: messageId,
        ...getMessageCreationContentMetadata(content, contentType),
      },
    },
    metadata
  );
}

async function dispatchMessageContentParts({
  graph,
  stepKey,
  content,
  metadata,
}: {
  graph: StandardGraph;
  stepKey: string;
  content: t.MessageContentComplex[];
  metadata?: Record<string, unknown>;
}): Promise<void> {
  for (const contentPart of content) {
    const currentStepId = await dispatchMessageCreationStep({
      graph,
      stepKey,
      content: [contentPart],
      metadata,
    });
    if (isGoogleServerSideToolContentPart(contentPart)) {
      markGoogleServerSideToolMessageStep(graph, currentStepId);
    }
    await graph.dispatchMessageDelta(
      currentStepId,
      {
        content: [contentPart],
      },
      metadata
    );
  }
}

async function dispatchReasoningContentParts({
  graph,
  stepKey,
  content,
  metadata,
}: {
  graph: StandardGraph;
  stepKey: string;
  content: t.MessageContentComplex[];
  metadata?: Record<string, unknown>;
}): Promise<void> {
  if (content.length === 0) {
    return;
  }
  const currentStepId = await dispatchMessageCreationStep({
    graph,
    stepKey,
    content,
    contentType: ContentTypes.THINK,
    metadata,
  });
  await graph.dispatchReasoningDelta(
    currentStepId,
    {
      content,
    },
    metadata
  );
}

async function dispatchGoogleServerSideToolStreamContent({
  graph,
  stepKey,
  chunk,
  agentContext,
  content,
  metadata,
}: {
  graph: StandardGraph;
  stepKey: string;
  chunk: Partial<AIMessageChunk>;
  agentContext: AgentContext;
  content: t.MessageContentComplex[];
  metadata?: Record<string, unknown>;
}): Promise<void> {
  const reasoningContent: t.MessageContentComplex[] = [];
  const reasoningText = getReasoningTextFromChunk(chunk, agentContext);
  if (reasoningText !== '') {
    reasoningContent.push({
      type: ContentTypes.THINK,
      think: reasoningText,
    });
  }
  reasoningContent.push(
    ...content
      .filter((contentPart) => isReasoningContentBlock(contentPart))
      .map((contentPart) => ({
        type: ContentTypes.THINK,
        think: getReasoningTextFromContentPart(contentPart),
      }))
      .filter((contentPart) => contentPart.think !== '')
  );
  await dispatchReasoningContentParts({
    graph,
    stepKey,
    content: reasoningContent,
    metadata,
  });

  const messageContent = content.filter(
    (contentPart) =>
      isTextContentPart(contentPart) ||
      isGoogleServerSideToolContentPart(contentPart)
  );
  await dispatchMessageContentParts({
    graph,
    stepKey,
    content: messageContent,
    metadata,
  });
}

type EagerToolExecutionEntry = {
  id: string;
  toolName: string;
  coercedArgs: Record<string, unknown>;
  request: t.ToolCallRequest;
};

function createEagerToolExecutionPlan(args: {
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
  agentContext?: AgentContext;
  toolCalls: ToolCall[];
  skipExisting?: boolean;
}): EagerToolExecutionEntry[] | undefined {
  const {
    graph,
    metadata,
    agentContext,
    toolCalls,
    skipExisting = false,
  } = args;
  if (
    !isEagerToolExecutionEnabledForBatch({
      graph,
      metadata,
      agentContext,
    })
  ) {
    return undefined;
  }

  if (hasDirectToolCallInBatch({ graph, agentContext, toolCalls })) {
    return undefined;
  }
  if (
    graph.toolOutputReferences?.enabled === true &&
    toolCalls.some((toolCall) => hasToolOutputReference(toolCall.args))
  ) {
    return undefined;
  }

  const unstartedToolCalls = skipExisting
    ? toolCalls.filter((toolCall) => {
      if (toolCall.id == null || toolCall.id === '') {
        return true;
      }
      return !graph.eagerEventToolExecutions.has(toolCall.id);
    })
    : toolCalls;
  // Drop host-excluded tools only AFTER the batch-level guards above have run
  // against the full batch, so excluding a call never hides a sibling direct
  // tool from `hasDirectToolCallInBatch`. Excluded calls fall through to normal
  // ToolNode execution; siblings may still eager-execute. Provider-executed
  // server tool calls (`srvtoolu_`, e.g. Anthropic web_search) already ran on
  // the provider side, so they are never dispatched to the host.
  const toolDefinitions = new Map(
    agentContext?.toolDefinitions?.map((def) => [def.name, def])
  );
  const candidateToolCalls = unstartedToolCalls.filter(
    (toolCall) =>
      !hasAnthropicServerToolId(toolCall) &&
      !isEagerExecutionExcludedTool(
        toolCall.name,
        graph,
        toolDefinitions,
        agentContext
      )
  );
  if (candidateToolCalls.length === 0) {
    return [];
  }

  // Eager execution must preserve ToolNode batch semantics exactly for every
  // unstarted call. If any candidate cannot be planned, fall back for that
  // candidate set.
  if (
    candidateToolCalls.some(
      (toolCall) =>
        toolCall.id == null ||
        toolCall.id === '' ||
        toolCall.name === '' ||
        // A serialized parsed call is not a prepared executable object;
        // parsing is permitted only on sealed raw tool_call_chunks.
        typeof toolCall.args === 'string' ||
        graph.clientDelegatedToolNames?.has(toolCall.name) === true ||
        (!skipExisting && graph.eagerEventToolExecutions.has(toolCall.id))
    )
  ) {
    return undefined;
  }

  /* No runtimeSessionHint here on purpose: the eager path is speculative, and
   * code-session tools (the only ones that carry a hint) are excluded from
   * eager prestart entirely when stateful sessions are on — see
   * isEagerExecutionExcludedTool. The durable runtime is only ever touched by
   * the committed ToolNode path. */
  const plan = buildToolExecutionRequestPlan({
    toolCalls: candidateToolCalls.map((toolCall) => ({
      id: toolCall.id,
      name: toolCall.name,
      args: toolCall.args,
      stepId: graph.toolCallStepIds.get(toolCall.id!) ?? '',
      codeSessionContext: getCodeSessionContext(
        graph,
        toolCall.name,
        agentContext
      ),
    })),
    usageCount: graph.getEagerEventToolUsageCount(agentContext?.agentId),
    getToolSchema: (toolName) => toolDefinitions.get(toolName)?.parameters,
  });
  if (plan == null) {
    return undefined;
  }

  return plan.requests.map(
    (request): EagerToolExecutionEntry => ({
      id: request.id,
      toolName: request.name,
      coercedArgs: request.args,
      request,
    })
  );
}

function startEagerToolExecutions(args: {
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
  agentContext?: AgentContext;
  toolCalls: ToolCall[];
  skipExisting?: boolean;
}): void {
  const { graph, metadata, agentContext, toolCalls, skipExisting } = args;
  // A later call in the same model turn may be client-delegated. Do not
  // pre-execute an earlier SDK call in a run that rejects mixed batches.
  if ((graph.clientDelegatedToolNames?.size ?? 0) > 0) return;
  const entries = createEagerToolExecutionPlan({
    graph,
    metadata,
    agentContext,
    toolCalls,
    skipExisting,
  });
  if (entries == null || entries.length === 0) {
    return;
  }

  const codeSessionBaselineById = new Map(
    entries.map((entry) => [
      entry.id,
      new Map(
        (entry.request.codeSessionContext?.files ?? []).map((file) => [
          file.name,
          `${file.storage_session_id}\0${file.id}`,
        ])
      ),
    ])
  );
  for (const entry of entries) {
    entry.request.codeSessionBaselineId =
      entry.request.codeSessionContext?.session_id;
  }
  const records: t.EagerEventToolExecution[] = [];
  const promise: Promise<t.EagerEventToolExecutionOutcome> = new Promise<
    t.ToolExecuteResult[]
  >((resolve, reject) => {
    let dispatchSettled = false;
    let resultSettled = false;
    let settledResults: t.ToolExecuteResult[] | undefined;
    const maybeResolve = (): void => {
      if (dispatchSettled && resultSettled) {
        resolve(settledResults ?? []);
      }
    };
    const batchRequest: t.ToolExecuteBatchRequest = {
      executionContext: graph.subagentExecutionContext,
      toolCalls: entries.map((entry) => entry.request),
      userId: graph.config?.configurable?.user_id as string | undefined,
      agentId: agentContext?.agentId,
      callerCapabilityProjection: (
        agentContext as
          | Partial<Pick<AgentContext, 'getCallerCapabilityProjectionSnapshot'>>
          | undefined
      )?.getCallerCapabilityProjectionSnapshot?.(),
      configurable: {
        ...graph.config?.configurable,
        executionContext: graph.subagentExecutionContext,
      },
      metadata: {
        ...metadata,
        executionContext: graph.subagentExecutionContext,
      },
      signal: composeAbortSignals(
        graph.config?.signal,
        graph.breakerAbort.signal
      ),
      resolve: (results): void => {
        resultSettled = true;
        settledResults = results;
        maybeResolve();
      },
      reject,
    };

    if (graph.config != null) {
      void safeDispatchCustomEvent(
        GraphEvents.ON_TOOL_CALLS_DISPATCHED,
        createToolCallsDispatchedEvent(graph.config, batchRequest.toolCalls),
        graph.config
      );
    }
    void safeDispatchCustomEvent(
      GraphEvents.ON_TOOL_EXECUTE,
      batchRequest,
      graph.config,
      toolCalls
    )
      .then(() => {
        dispatchSettled = true;
        maybeResolve();
      })
      .catch(reject);
  }).then(
    async (results): Promise<t.EagerEventToolExecutionOutcome> => {
      await dispatchEagerToolCompletions({
        graph,
        agentContext,
        records,
        results,
      });
      return { results };
    },
    (error): t.EagerEventToolExecutionOutcome => ({
      error: normalizeError(error),
    })
  );

  for (const entry of entries) {
    const record: t.EagerEventToolExecution = {
      toolCallId: entry.id,
      toolName: entry.toolName,
      args: entry.coercedArgs,
      request: entry.request,
      codeSessionBaselineByName: codeSessionBaselineById.get(entry.id),
      promise,
    };
    records.push(record);
    graph.eagerEventToolExecutions.set(entry.id, record);
  }
}

async function dispatchEagerToolCompletions(args: {
  graph: StandardGraph;
  agentContext?: AgentContext;
  records: t.EagerEventToolExecution[];
  results: t.ToolExecuteResult[];
}): Promise<void> {
  const { graph, agentContext, records, results } = args;
  const recordById = new Map(
    records.map((record) => [record.toolCallId, record])
  );
  const maxToolResultChars =
    agentContext?.maxToolResultChars ??
    calculateMaxToolResultChars(agentContext?.maxContextTokens);

  for (const result of results) {
    const record = recordById.get(result.toolCallId);
    if (record == null) {
      continue;
    }
    if (graph.eagerEventToolExecutions.get(result.toolCallId) !== record) {
      continue;
    }
    const stepId =
      record.request.stepId ??
      graph.toolCallStepIds.get(result.toolCallId) ??
      '';
    if (stepId === '') {
      continue;
    }
    let output: string;
    if (result.status === 'error') {
      output = formatToolErrorContent(
        result.errorMessage,
        maxToolResultChars,
        graph.config?.signal,
        undefined,
        result.errorKind
      );
    } else if (typeof result.content === 'string') {
      output = truncateToolResultContent(result.content, maxToolResultChars);
    } else {
      output = serializeStructuredValueBounded(
        result.content,
        maxToolResultChars
      ).content;
    }
    const outcome = resolveToolOutcome(
      record.request.args,
      outcomeFieldsFromResult(result),
      { isError: result.status === 'error' }
    );

    try {
      const dispatched = await safeDispatchCustomEvent(
        GraphEvents.ON_RUN_STEP_COMPLETED,
        {
          result: {
            id: stepId,
            index: record.request.turn ?? 0,
            type: 'tool_call' as const,
            eager: true,
            tool_call: {
              args: serializeToolContentBounded(
                record.request.args,
                maxToolResultChars
              ),
              name: record.toolName,
              id: result.toolCallId,
              output,
              progress: 1,
              ...(outcome != null && { outcome }),
            } as t.ProcessedToolCall,
            completed_at: result.received_at ?? Date.now(),
          },
        },
        graph.config
      );
      if (dispatched === false) {
        continue;
      }
      record.completionDispatched = true;
    } catch (error) {
      // Let ToolNode dispatch the completion through the normal path later.

      console.warn(
        `[stream] eager completion dispatch failed for toolCallId=${result.toolCallId}:`,
        error instanceof Error ? error.message : error
      );
    }
  }
}

function getEagerToolChunkKey(
  stepKey: string,
  toolCallChunk: ToolCallChunk
): string | undefined {
  let chunkKey: string | undefined;
  if (typeof toolCallChunk.index === 'number') {
    chunkKey = String(toolCallChunk.index);
  } else if (toolCallChunk.id != null && toolCallChunk.id !== '') {
    chunkKey = toolCallChunk.id;
  }
  if (chunkKey == null) {
    return undefined;
  }
  return `${stepKey}\u0000${chunkKey}`;
}

function getEagerToolChunkIndex(
  toolCallChunk: ToolCallChunk
): number | undefined {
  return typeof toolCallChunk.index === 'number'
    ? toolCallChunk.index
    : undefined;
}

function pruneEagerToolCallChunkStates(args: {
  graph: StandardGraph;
  stepKey: string;
  toolCallIds?: ReadonlySet<string>;
  clearStep?: boolean;
}): void {
  const { graph, stepKey, toolCallIds, clearStep = false } = args;
  const prefix = `${stepKey}\u0000`;
  for (const [key, state] of graph.eagerEventToolCallChunks) {
    if (!key.startsWith(prefix)) {
      continue;
    }
    if (
      clearStep ||
      (state.id != null && toolCallIds?.has(state.id) === true)
    ) {
      graph.eagerEventToolCallChunks.delete(key);
    }
  }
}

function mergeToolCallArgsText(existing: string, incoming: string): string {
  if (incoming === '') {
    return existing;
  }
  if (existing === '') {
    return incoming;
  }
  if (incoming === existing) {
    try {
      JSON.parse(incoming);
      return incoming;
    } catch {
      return `${existing}${incoming}`;
    }
  }
  if (incoming.startsWith(existing)) {
    return incoming;
  }
  if (existing.startsWith(incoming)) {
    return existing;
  }
  try {
    JSON.parse(existing);
    JSON.parse(incoming);
    return incoming;
  } catch {
    // Fall through to delta concatenation.
  }
  for (
    let overlap = Math.min(existing.length, incoming.length);
    overlap >= 8;
    overlap -= 1
  ) {
    if (existing.endsWith(incoming.slice(0, overlap))) {
      return `${existing}${incoming.slice(overlap)}`;
    }
  }
  return `${existing}${incoming}`;
}

function recordEagerToolCallChunks(args: {
  graph: StandardGraph;
  stepKey: string;
  toolCallChunks?: ToolCallChunk[];
  seal?: StreamedToolCallSeal;
}): void {
  const { graph, stepKey, toolCallChunks, seal } = args;
  if (toolCallChunks == null || toolCallChunks.length === 0) {
    return;
  }

  // Streamed args can be cumulative and parseable before the provider has
  // sealed the call. Recording stays separate from dispatch so the boundary
  // logic can wait for either a later tool index or the final tool-call signal.
  for (const toolCallChunk of toolCallChunks) {
    const key = getEagerToolChunkKey(stepKey, toolCallChunk);
    if (key == null) {
      continue;
    }

    const incomingId =
      toolCallChunk.id != null && toolCallChunk.id !== ''
        ? toolCallChunk.id
        : undefined;
    const incomingName =
      toolCallChunk.name != null && toolCallChunk.name !== ''
        ? toolCallChunk.name
        : undefined;
    const previous = graph.eagerEventToolCallChunks.get(key);
    const shouldReset =
      previous != null &&
      ((incomingId != null &&
        previous.id != null &&
        incomingId !== previous.id) ||
        (incomingName != null &&
          previous.name != null &&
          incomingName !== previous.name));
    const existing =
      previous == null || shouldReset
        ? {
          argsText: '',
        }
        : previous;
    const id = incomingId ?? existing.id;
    const name = incomingName ?? existing.name;
    const incomingArgs = toolCallChunk.args ?? '';
    const isRepeatedObservedFragment =
      incomingArgs !== '' &&
      incomingArgs.length > 1 &&
      incomingArgs === existing.lastArgsFragment;
    const argsText = isRepeatedObservedFragment
      ? existing.argsText
      : mergeToolCallArgsText(existing.argsText, incomingArgs);
    const index = getEagerToolChunkIndex(toolCallChunk) ?? existing.index;
    // Only a chunk whose explicit adapter seal covers THIS call may supply a
    // full-args restatement (OpenAI Responses `arguments.done`). Pure-signal
    // seals carry empty args and never set this.
    const sealCoversChunk =
      seal != null &&
      (seal.kind === 'all' ||
        (seal.id != null && seal.id === id) ||
        (seal.index != null && seal.index === index));
    const next = {
      id,
      name,
      argsText,
      // Canonical accumulation length: LangChain concats fragments verbatim
      // to build the final request, and every reconciliation branch above
      // yields text no longer than that concat — equal exactly when every
      // merge was a pure append. Tracking the length (not the text) keeps
      // cumulative/restating streams from retaining every prefix.
      rawArgsLength: (existing.rawArgsLength ?? 0) + incomingArgs.length,
      index,
      lastArgsFragment:
        incomingArgs !== '' ? incomingArgs : existing.lastArgsFragment,
      sealedArgsFragment:
        sealCoversChunk && incomingArgs !== ''
          ? incomingArgs
          : existing.sealedArgsFragment,
    };
    graph.eagerEventToolCallChunks.set(key, next);
  }
}

function getStreamedReadyToolCalls(args: {
  graph: StandardGraph;
  stepKey: string;
  toolCallChunks?: ToolCallChunk[];
  seal?: StreamedToolCallSeal;
  allowSequentialSeal?: boolean;
  sealAll?: boolean;
}): ToolCall[] {
  const {
    graph,
    stepKey,
    toolCallChunks,
    seal,
    allowSequentialSeal = false,
    sealAll = false,
  } = args;
  const currentIndices = new Set<number>();
  for (const toolCallChunk of toolCallChunks ?? []) {
    const index = getEagerToolChunkIndex(toolCallChunk);
    if (index != null) {
      currentIndices.add(index);
    }
  }
  const highestCurrentIndex =
    currentIndices.size > 0 ? Math.max(...currentIndices) : undefined;
  const prefix = `${stepKey}\u0000`;
  const readyEntries: Array<{
    key: string;
    state: t.EagerEventToolCallChunkState;
    sealedByAdapter: boolean;
    parsedArgs: ToolCall['args'];
  }> = [];

  for (const [key, state] of graph.eagerEventToolCallChunks) {
    if (!key.startsWith(prefix)) {
      continue;
    }
    if (state.id != null && graph.eagerEventToolExecutions.has(state.id)) {
      graph.eagerEventToolCallChunks.delete(key);
      continue;
    }
    if (
      state.id == null ||
      state.id === '' ||
      state.name == null ||
      state.name === ''
    ) {
      continue;
    }
    const isSealedByLaterChunk =
      allowSequentialSeal &&
      highestCurrentIndex != null &&
      state.index != null &&
      state.index < highestCurrentIndex &&
      !currentIndices.has(state.index);
    const isSealedExplicitly =
      seal?.kind === 'single' &&
      ((seal.id != null && state.id === seal.id) ||
        (seal.index != null && state.index === seal.index));
    if (
      sealAll ||
      seal?.kind === 'all' ||
      isSealedByLaterChunk ||
      isSealedExplicitly
    ) {
      const parsedArgs = coerceRecordArgs(state.argsText);
      if (parsedArgs == null) {
        continue;
      }
      readyEntries.push({
        key,
        state,
        sealedByAdapter: isSealedExplicitly || seal?.kind === 'all',
        parsedArgs,
      });
    }
  }

  pruneEagerToolCallChunkStates({
    graph,
    stepKey,
    toolCallIds: new Set(
      readyEntries
        .map(({ state }) => state.id)
        .filter((id): id is string => id != null && id !== '')
    ),
  });
  if (sealAll) {
    pruneEagerToolCallChunkStates({ graph, stepKey, clearStep: true });
  }

  return readyEntries
    .sort((left, right) => (left.state.index ?? 0) - (right.state.index ?? 0))
    .flatMap(({ state, sealedByAdapter, parsedArgs }) => {
      // The final request's args come from LangChain's canonical verbatim
      // concatenation of fragments, while `argsText` reconciles provider
      // quirks with lossy heuristics that can also swallow legitimately
      // repetitive payload fragments (LibreChat#14371). `argsText` can never
      // be LONGER than the plain concat, so length equality proves it IS the
      // canonical accumulation.
      const isCanonicalAccumulation =
        state.rawArgsLength != null &&
        state.argsText.length === state.rawArgsLength;
      // Adapter seals may instead restate the finished call's full args on
      // the seal chunk itself (OpenAI Responses
      // `function_call_arguments.done`). Only when the seal-carrying chunk
      // supplied that fragment AND the accumulated text IS that restatement
      // has the adapter vouched for it — plain concatenation intentionally
      // differs there. Pure-signal seals (Bedrock contentBlockStop,
      // `args: ''`) never qualify.
      const isAuthoritativeRestatement =
        sealedByAdapter &&
        state.sealedArgsFragment != null &&
        state.sealedArgsFragment === state.argsText;
      // Prestarting an unconfirmed snapshot trips the "changed after eager
      // execution started" guard and burns a retry loop — leave unconfirmed
      // calls to normal ToolNode execution with final args.
      if (!isCanonicalAccumulation && !isAuthoritativeRestatement) {
        return [];
      }
      return [
        {
          id: state.id,
          name: state.name ?? '',
          args: parsedArgs,
        },
      ];
    });
}

function startReadyStreamedEagerToolExecutions(args: {
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
  agentContext?: AgentContext;
  stepKey: string;
  toolCallChunks?: ToolCallChunk[];
  seal?: StreamedToolCallSeal;
  allowSequentialSeal?: boolean;
  sealAll?: boolean;
}): void {
  const {
    graph,
    metadata,
    agentContext,
    stepKey,
    toolCallChunks,
    seal,
    allowSequentialSeal,
    sealAll,
  } = args;
  if (
    hasPotentialDirectToolInStreamContext({ graph, agentContext }) ||
    hasDirectToolCallChunkInBatch({ graph, agentContext, toolCallChunks }) ||
    hasDirectToolCallChunkStateInStep({ graph, agentContext, stepKey }) ||
    !isEagerToolExecutionEnabledForBatch({ graph, metadata, agentContext })
  ) {
    return;
  }
  const toolCalls = getStreamedReadyToolCalls({
    graph,
    stepKey,
    toolCallChunks,
    seal,
    allowSequentialSeal,
    sealAll,
  });
  if (toolCalls.length === 0) {
    return;
  }
  startEagerToolExecutions({
    graph,
    metadata,
    agentContext,
    toolCalls,
    skipExisting: true,
  });
}

/** Shares provider sealing/parsing with event tools, but never relaxes their batch guard. */
function startPreparedSubagents(
  graph: StandardGraph,
  agentContext: AgentContext | undefined,
  chunk: Partial<AIMessageChunk>,
  metadata?: Record<string, unknown>
): void {
  const attempt = resolveGenerationKey(metadata);
  if ((graph.clientDelegatedToolNames?.size ?? 0) > 0) return;
  // A parsed string call is not executable even if the same event carries
  // sealed raw fragments. Wait for a separately validated complete call.
  if (chunk.tool_calls?.some((call) => typeof call.args === 'string') === true)
    return;
  if (
    (graph as Partial<StandardGraph>).canPrestartSubagents?.(agentContext) !==
      true ||
    graph.preparedSubagents.isOpen(attempt) !== true ||
    graph.hookRegistry?.hasResultAlteringHooks(
      graph.preparedSubagents.getConfig(attempt)?.configurable?.run_id
    ) === true
  ) {
    return;
  }
  let calls: ToolCall[];
  if (hasOnArrivalToolCallSeal(chunk) && (chunk.tool_calls?.length ?? 0) > 0) {
    calls = chunk.tool_calls!;
  } else {
    const seal = getStreamedToolCallSeal(chunk.response_metadata);
    const allowSequentialSeal =
      canPrestartSequentialStreamedToolChunks(agentContext) ||
      streamedToolCallAdapterAllowsSequentialSeal(chunk.response_metadata);
    if (!hasExplicitStreamedToolCallSeals(chunk) && !allowSequentialSeal) {
      return;
    }
    const stepKey = `prepared:${attempt}`;
    recordEagerToolCallChunks({
      graph,
      stepKey,
      toolCallChunks: chunk.tool_call_chunks ?? [],
      seal,
    });
    calls = getStreamedReadyToolCalls({
      graph,
      stepKey,
      toolCallChunks: chunk.tool_call_chunks,
      seal,
      allowSequentialSeal,
    });
    pruneEagerToolCallChunkStates({
      graph,
      stepKey,
      toolCallIds: new Set(calls.map((call) => call.id!)),
    });
  }
  const dispatchEnabled = (agentContext?.toolDispatch ?? false) !== false;
  for (const call of calls) {
    const subagentDef = resolveEffectiveToolDefinition(
      agentContext?.toolDefinitions?.find((def) => def.name === call.name),
      agentContext?.toolRegistry?.get(call.name)
    );
    if (
      call.name === Constants.SUBAGENT &&
      graph.clientDelegatedToolNames?.has(call.name) !== true &&
      subagentDef?.disabled == null &&
      !(dispatchEnabled && subagentDef?.defer_loading === true) &&
      typeof call.args === 'object' &&
      !Array.isArray(call.args) &&
      !hasToolOutputReference(call.args)
    ) {
      graph.prestartSubagent(call, attempt, agentContext);
    }
  }
}

export function getChunkContent({
  chunk,
  provider,
  reasoningKey,
}: {
  chunk?: Partial<AIMessageChunk>;
  provider?: t.ProviderName;
  reasoningKey: 'reasoning_content' | 'reasoning';
}): string | t.MessageContentComplex[] | undefined {
  if (
    isGoogleLike(provider) &&
    Array.isArray(chunk?.content) &&
    chunk.content.some((c) => isGoogleServerSideToolContentPart(c))
  ) {
    return chunk.content;
  }

  if (
    provider === Providers.BEDROCK &&
    Array.isArray(chunk?.content) &&
    chunk.content.length > 0 &&
    chunk.content.every((contentPart) => isReasoningContentPart(contentPart))
  ) {
    return chunk.content;
  }

  if (provider === Providers.OPENAI || provider === Providers.AZURE) {
    if (
      chunk != null &&
      responsesSummaryText in chunk &&
      typeof chunk[responsesSummaryText] === 'string' &&
      (chunk.content === '' ||
        (Array.isArray(chunk.content) &&
          chunk.content.every(isReasoningContentBlock)))
    ) {
      return chunk[responsesSummaryText];
    }
    const reasoning = chunk?.additional_kwargs?.reasoning as
      | Partial<ChatOpenAIReasoningSummary>
      | undefined;
    const text = reasoning?.summary?.[0]?.text;
    if (text != null && text.length > 0) return text;
  }
  if (provider === Providers.OPENROUTER) {
    // Content presence signals end of reasoning phase - prefer content over reasoning
    // This handles transitional chunks that may have both reasoning and content
    if (typeof chunk?.content === 'string' && chunk.content !== '') {
      return chunk.content;
    }
    const reasoning = chunk?.additional_kwargs?.reasoning as string | undefined;
    if (reasoning != null && reasoning !== '') {
      return reasoning;
    }
    const reasoningContent = chunk?.additional_kwargs?.reasoning_content as
      | string
      | undefined;
    if (reasoningContent != null && reasoningContent !== '') {
      return reasoningContent;
    }
    return chunk?.content;
  }
  const keyedReasoning = chunk?.additional_kwargs?.[reasoningKey] as
    | string
    | undefined;
  if (
    typeof chunk?.content === 'string' &&
    chunk.content !== '' &&
    keyedReasoning != null &&
    keyedReasoning !== ''
  ) {
    return chunk.content;
  }
  return ((keyedReasoning as string | undefined) ?? '') || chunk?.content;
}

function isDisableStreamingEnabled(
  clientOptions: t.ClientOptions | undefined
): boolean {
  return (
    clientOptions != null &&
    'disableStreaming' in clientOptions &&
    clientOptions.disableStreaming === true
  );
}

function hasReasoningContent(
  value: string | ReasoningSummaryLike | object[] | null | undefined
): boolean {
  if (typeof value === 'string') {
    return value !== '';
  }
  if (Array.isArray(value)) {
    return value.length > 0;
  }
  if (value == null) {
    return false;
  }
  return (
    value.summary?.some(
      (summary) => summary.text != null && summary.text.length > 0
    ) === true
  );
}

function shouldDeferMixedFinalReasoningChunk({
  chunk,
  agentContext,
}: {
  chunk: Partial<AIMessageChunk>;
  agentContext: AgentContext;
}): boolean {
  if (
    (chunk.tool_calls?.length ?? 0) > 0 ||
    (chunk.tool_call_chunks?.length ?? 0) > 0 ||
    typeof chunk.content !== 'string' ||
    chunk.content === ''
  ) {
    return false;
  }
  const additionalKwargs = chunk.additional_kwargs;
  if (
    agentContext.provider === Providers.OPENROUTER &&
    hasReasoningContent(additionalKwargs?.reasoning_details as object[])
  ) {
    return true;
  }
  if (!isDisableStreamingEnabled(agentContext.clientOptions)) {
    return false;
  }
  return (
    hasReasoningContent(
      additionalKwargs?.[agentContext.reasoningKey] as
        | string
        | ReasoningSummaryLike
        | null
        | undefined
    ) ||
    hasReasoningContent(
      additionalKwargs?.reasoning_content as
        | string
        | ReasoningSummaryLike
        | null
        | undefined
    ) ||
    hasReasoningContent(
      additionalKwargs?.reasoning as
        | string
        | ReasoningSummaryLike
        | null
        | undefined
    ) ||
    hasReasoningContent(additionalKwargs?.reasoning_details as object[])
  );
}

function hasCurrentTextDeltaStep({
  graph,
  metadata,
}: {
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
}): boolean {
  if (metadata == null || graph.stepKeyIds.size === 0) {
    return false;
  }
  const baseStepKey = graph.getStepBaseKey(metadata);
  for (const [stepKey, stepIds] of graph.stepKeyIds) {
    if (stepKey !== baseStepKey && !stepKey.startsWith(`${baseStepKey}_`)) {
      continue;
    }
    if (stepIds.some((stepId) => graph.messageStepHasTextDeltas.has(stepId))) {
      return true;
    }
  }
  return false;
}

function shouldSkipLateOpenRouterReasoningChunk({
  chunk,
  agentContext,
  graph,
  metadata,
}: {
  chunk: Partial<AIMessageChunk>;
  agentContext: AgentContext;
  graph: StandardGraph;
  metadata?: Record<string, unknown>;
}): boolean {
  if (
    agentContext.provider !== Providers.OPENROUTER ||
    (chunk.tool_calls?.length ?? 0) > 0 ||
    (chunk.tool_call_chunks?.length ?? 0) > 0 ||
    (chunk.content != null && chunk.content !== '')
  ) {
    return false;
  }
  return (
    (hasReasoningContent(chunk.additional_kwargs?.reasoning as string) ||
      hasReasoningContent(
        chunk.additional_kwargs?.reasoning_content as string
      ) ||
      hasReasoningContent(
        chunk.additional_kwargs?.reasoning_details as object[]
      )) &&
    hasCurrentTextDeltaStep({ graph, metadata })
  );
}

/**
 * Brands a handler as one that dispatches content parts for the SDK — either
 * `ChatModelStreamHandler` itself or a wrapper forwarding to one.
 *
 * Identity alone is not a usable contract here. Hosts compose and wrap
 * handlers (`composeEventHandlers`, `createRunHandlers`), and every wrapper
 * fails `instanceof` while still driving the same dispatch. A brand survives
 * wrapping, so "does this handler own content-part dispatch" can be answered
 * about a value the SDK did not construct.
 */
export const SDK_STREAM_DISPATCH = Symbol.for(
  '@librechat/agents:chatModelStreamDispatch'
);

/** True when `handler` is, or forwards to, the SDK's stream dispatcher. */
export function dispatchesChatModelStream(handler?: t.EventHandler): boolean {
  if (handler == null) {
    return false;
  }
  if (handler instanceof ChatModelStreamHandler) {
    return true;
  }
  return Reflect.get(handler, SDK_STREAM_DISPATCH) === true;
}

/** Split only after accounting for the original event. Tool argument fragments
 * must stay on the step opened by the first chunk. */
function splitMixedChunk(
  chunk: Partial<AIMessageChunk>,
  { provider, reasoningKey, inlineText }: AgentContext,
  graph: StandardGraph,
  metadata?: Record<string, unknown>
): Partial<AIMessageChunk>[] | undefined {
  const { content, additional_kwargs: fields } = chunk;
  const keyed = fields?.[reasoningKey];
  const other =
    reasoningKey === 'reasoning' ? 'reasoning_content' : 'reasoning';
  const reasoning =
    typeof keyed === 'string' && keyed !== '' ? keyed : fields?.[other];
  const parts = Array.isArray(content) ? content : undefined;
  const blocks = parts?.filter(isReasoningContentBlock);
  const structured = blocks != null && blocks.length > 0;
  const distinct =
    typeof reasoning === 'string' && reasoning !== '' && reasoning !== content;
  if (!structured && !distinct) return;
  if (
    inlineText?.closeTag != null &&
    inlineText.attempt === metadata?.[STREAM_LIMIT_ATTEMPT_KEY]
  ) {
    return;
  }
  if (
    parts &&
    isGoogleLike(provider) &&
    parts.some(isGoogleServerSideToolContentPart)
  ) {
    return;
  }

  const raw = chunk.tool_call_chunks;
  const calls = raw && raw.length > 0 ? raw : chunk.tool_calls;
  const tool = calls != null && calls.length > 0;
  for (const { id, name } of calls ?? []) {
    if (
      id == null ||
      id === '' ||
      (name ?? '') === '' ||
      graph.hasToolCallStep(id, metadata)
    ) {
      return;
    }
  }

  const text = parts ? parts.filter(isTextContentPart) : (content ?? '');
  if (!tool && !text.length) return;

  const rest = { ...chunk, content: text, additional_kwargs: {} };
  // Once a tool step opens, string deltas are treated as arguments.
  const beforeTool =
    tool && text.length && !calls.some((call) => call.args === text)
      ? [{ content: text }, { ...rest, content: '' }]
      : undefined;
  // A new reasoning transition would split the answer mid-word.
  if (text.length && hasCurrentTextDeltaStep({ graph, metadata })) {
    return beforeTool;
  }
  const first: Partial<AIMessageChunk> = structured
    ? { content: blocks }
    : { content: '', additional_kwargs: { [reasoningKey]: reasoning } };
  return beforeTool ? [first, ...beforeTool] : [first, rest];
}

export class ChatModelStreamHandler implements t.EventHandler {
  readonly [SDK_STREAM_DISPATCH] = true;

  async handle(
    event: string,
    data: t.StreamEventData,
    metadata?: Record<string, unknown>,
    graph?: StandardGraph
  ): Promise<void> {
    if (!graph) {
      throw new Error('Graph not found');
    }
    if (!graph.config) {
      throw new Error('Config not found in graph');
    }

    if (!data.chunk) {
      console.warn(`No chunk found in ${event} event`);
      return;
    }

    let chunk = data.chunk as Partial<AIMessageChunk>;

    /** Attempts stamp their breaker epoch into event metadata; a mismatch
     * marks a straggling chunk from a failed run that outlived
     * `resetValues()`. Dropped OUTRIGHT: content handling and the eager
     * paths below compose the LIVE controller, so acting on a dead run's
     * chunk could dispatch host tools into the run now using it. Events
     * without a stamp (direct handler callers, partial stubs) keep the
     * live-controller behavior. */
    const eventEpoch = metadata?.[STREAM_LIMIT_EPOCH_KEY];
    /** Runtime-honest widening: partial handler stubs carry neither an
     * epoch nor a run scope despite the field types. */
    const liveEpoch = graph.breakerEpoch as number | undefined;
    if (eventEpoch != null && liveEpoch != null && eventEpoch !== liveEpoch) {
      return;
    }
    const eventBreaker =
      graph.breakerAbort instanceof AbortController
        ? graph.breakerAbort
        : undefined;
    const entrySignals = [
      eventBreaker?.signal,
      graph.signal,
      graph.config.signal,
    ];
    /** Immutable scope captured at handler entry. A reset while this
     * handler is suspended in an await replaces the object, so ONE
     * reference comparison proves the event still belongs to the live run
     * before anything composes `graph.breakerAbort` or `graph.config`. */
    const entryRunScope = graph.runScope as RunBreakerScope | undefined;
    const runScopeInvalidated = (): boolean =>
      entryRunScope != null && graph.runScope !== entryRunScope;
    const throwIfRunBreakerTripped = (): void => {
      for (const signal of entrySignals) {
        if (
          signal?.aborted === true &&
          (signal.reason instanceof StreamLimitExceededError ||
            signal.reason instanceof PreparedSubagentError ||
            signal.reason instanceof ProviderTextProtectionError)
        ) {
          throw signal.reason;
        }
        if (signal?.aborted === true && graph.providerTextProtection != null) {
          throw new ProviderTextProtectionError('cancelled');
        }
      }
    };

    // Callback delivery can beat the producer's iterator. Validate before
    // accounting, run steps, or eager dispatch reads raw tool descriptors.
    chunk = snapshotValidatedModelChunk(chunk as AIMessageChunk);
    const observedAt = Date.now();

    /**
     * Enforced before every content-specific early return below
     * (server-tool results, deferred mixed reasoning, late OpenRouter
     * reasoning): a looping provider can flood through any of those paths,
     * a coalesced event can carry client `tool_call_chunks` alongside a
     * server-tool result, and the complete-call dispatch branch further
     * down can prestart a side-effecting tool from an arrival-sealed
     * oversized call. Charging is claim-based: the producer loop and this
     * decoupled echo can observe the same chunk object in either order, and
     * only the first claimer charges it. The argument guard is
     * deliberately NOT gated on numeric chunk indices, so id-only or
     * index-less runaway streams stay bounded, and complete parsed
     * `tool_calls` without a raw chunk representation are judged standalone.
     */
    if (
      requiresStreamLimitAccounting(graph, chunk) &&
      claimStreamLimitCharge(graph, data.chunk, 'consumer', metadata)
    ) {
      try {
        enforceStreamDeltaEventLimit({ graph, metadata });
        /** Combined first so raw-chunk name correlation sees invalid calls
         * too; an unnamed raw chunk twinned with a named invalid call must
         * select that tool's override, not the global cap. */
        const completeCalls = combineCompleteToolCalls(chunk);
        if (chunk.tool_call_chunks && chunk.tool_call_chunks.length > 0) {
          enforceStreamedToolCallArgLimit({
            graph,
            metadata,
            toolCallChunks: chunk.tool_call_chunks,
            responseMetadata: chunk.response_metadata as
              | Record<string, unknown>
              | undefined,
            parsedToolCalls: completeCalls,
          });
        }
        /** Judged whenever parsed calls are present, not only when raw
         * chunks are absent — an adapter can pair an empty or partial raw
         * chunk with a complete parsed call; the standalone check is
         * stateless, so the common both-present case is not double-tallied.
         * Invalid calls are included because ToolNode processes and
         * promotes them. */
        if (completeCalls != null) {
          enforceCompleteToolCallArgLimit({
            graph,
            metadata,
            toolCalls: completeCalls,
          });
        }
      } catch (error) {
        /** A breach detected on this consumer path must still stop parallel
         * fan-out work: the producer skips its own enforcement once this
         * side has claimed the emission, so createCallModel's breaker-abort
         * never fires for it. Trip the EVENT's run-bound breaker before the
         * throw rejects the run — never the live controller of a newer run. */
        if (error instanceof StreamLimitExceededError && eventBreaker != null) {
          eventBreaker.abort(error);
        }
        throw error;
      }
    }

    /** A parallel producer can trip the shared breaker while this event was
     * already queued in `streamEvents`. Stop before content handling or the
     * eager-tool paths below — those can dispatch a side-effecting host
     * tool with an already-aborted signal the handler never inspects.
     * Rechecked again immediately before each eager dispatch: the awaits in
     * between (server-tool results, tool-call handling, content dispatch)
     * are windows for a sibling's trip — or for a full reset, after which
     * this event belongs to a dead run and is dropped. */
    if (runScopeInvalidated()) {
      return;
    }
    throwIfRunBreakerTripped();
    if (metadata?.summarization === true) return;

    const agentContext = graph.getAgentContext(metadata);
    const grounding = isGoogleLike(agentContext.provider)
      ? getGoogleGroundingMetadata(chunk)
      : undefined;
    if (grounding != null) {
      graph.groundSearchCitations(metadata, grounding);
    }

    const content = getChunkContent({
      chunk,
      reasoningKey: agentContext.reasoningKey,
      provider: agentContext.provider,
    });
    const skipHandling = await handleServerToolResult({
      graph,
      content,
      metadata,
      agentContext,
    });
    if (runScopeInvalidated()) return;
    throwIfRunBreakerTripped();
    if (skipHandling) {
      return;
    }
    if (shouldDeferMixedFinalReasoningChunk({ chunk, agentContext })) {
      return;
    }
    if (
      shouldSkipLateOpenRouterReasoningChunk({
        chunk,
        agentContext,
        graph,
        metadata,
      })
    ) {
      return;
    }
    const context = {
      graph,
      event,
      metadata,
      agentContext,
      observedAt,
      runScopeInvalidated,
      throwIfRunBreakerTripped,
    };
    const pieces = splitMixedChunk(chunk, agentContext, graph, metadata);
    if (!pieces) return this.handleContent(chunk, content, context);

    const { reasoningKey, provider } = agentContext;
    for (const piece of pieces) {
      if (runScopeInvalidated()) return;
      throwIfRunBreakerTripped();
      const body = getChunkContent({ chunk: piece, reasoningKey, provider });
      await this.handleContent(piece, body, context);
    }
  }

  private async handleContent(
    chunk: Partial<AIMessageChunk>,
    content: ReturnType<typeof getChunkContent>,
    context: {
      graph: StandardGraph;
      event: string;
      metadata?: Record<string, unknown>;
      agentContext: AgentContext;
      observedAt: number;
      runScopeInvalidated: () => boolean;
      throwIfRunBreakerTripped: () => void;
    }
  ): Promise<void> {
    const { graph, event, metadata, agentContext, observedAt } = context;
    const { runScopeInvalidated, throwIfRunBreakerTripped } = context;
    const inlineText = getInlineText(
      agentContext,
      metadata?.[STREAM_LIMIT_ATTEMPT_KEY] as number | undefined
    );
    const hasToolCallChunks =
      (chunk.tool_call_chunks && chunk.tool_call_chunks.length > 0) ?? false;
    const isToolArgs =
      chunk.tool_call_chunks?.some((tc) => tc.args === chunk.content) === true;
    const inlineSource =
      !isToolArgs && content === chunk.content ? plainInlineText(content) : undefined;
    if (
      inlineText.held !== '' &&
      (hasToolCallChunks ||
        (chunk.tool_calls?.length ?? 0) > 0 ||
        (inlineSource == null && content != null && content.length > 0 && (inlineText.started || inlineText.held.trim() !== '')))
    ) {
      await flushInlineText(graph, metadata);
      if (runScopeInvalidated()) return;
      throwIfRunBreakerTripped();
    }
    this.handleReasoning(chunk, agentContext);
    let stepKey = graph.getStepKey(metadata);
    let hasToolCalls = false;
    const hasGoogleServerSideToolContent =
      isGoogleLike(agentContext.provider) &&
      Array.isArray(content) &&
      content.some((c) => isGoogleServerSideToolContentPart(c));
    if (hasGoogleServerSideToolContent && Array.isArray(content)) {
      await dispatchGoogleServerSideToolStreamContent({
        graph,
        stepKey,
        chunk,
        agentContext,
        content,
        metadata,
      });
      if (runScopeInvalidated()) return;
      throwIfRunBreakerTripped();
    }

    if (
      chunk.tool_calls &&
      chunk.tool_calls.length > 0 &&
      chunk.tool_calls.every(
        (tc) =>
          tc.id != null &&
          tc.id !== '' &&
          (tc as Partial<ToolCall>).name != null &&
          tc.name !== ''
      )
    ) {
      hasToolCalls = true;
      await handleToolCalls(chunk.tool_calls, metadata, graph);
      if (runScopeInvalidated()) {
        return;
      }
      throwIfRunBreakerTripped();
      if (hasOnArrivalToolCallSeal(chunk)) {
        startPreparedSubagents(graph, agentContext, chunk, metadata);
      }
      if (hasFinalToolCallSignal(chunk)) {
        startEagerToolExecutions({
          graph,
          metadata,
          agentContext,
          toolCalls: chunk.tool_calls,
          skipExisting: true,
        });
        if (!hasToolCallChunks) {
          pruneEagerToolCallChunkStates({ graph, stepKey, clearStep: true });
        }
      } else if (
        hasOnArrivalToolCallSeal(chunk) &&
        !hasPotentialDirectToolInStreamContext({ graph, agentContext })
      ) {
        // Providers like Google never signal `tool_calls`/`tool_use` as the
        // finish reason, but their adapters seal calls on arrival — prestart
        // these mid-stream under the same direct-tool guard as streamed
        // chunk sealing.
        startEagerToolExecutions({
          graph,
          metadata,
          agentContext,
          toolCalls: chunk.tool_calls,
          skipExisting: true,
        });
      }
    }

    const isEmptyContent =
      typeof content === 'undefined' ||
      !content.length ||
      (typeof content === 'string' && !content);

    /** Set a preliminary message ID if found in empty chunk */
    const isEmptyChunk = isEmptyContent && !hasToolCallChunks;
    if (
      isEmptyChunk &&
      (chunk.id ?? '') !== '' &&
      !graph.prelimMessageIdsByStepKey.has(chunk.id ?? '')
    ) {
      graph.prelimMessageIdsByStepKey.set(stepKey, chunk.id ?? '');
    } else if (isEmptyChunk) {
      return;
    }

    if (
      hasToolCallChunks &&
      chunk.tool_call_chunks &&
      chunk.tool_call_chunks.length &&
      typeof chunk.tool_call_chunks[0]?.index === 'number'
    ) {
      const streamedToolCallSeal = getStreamedToolCallSeal(
        chunk.response_metadata as Record<string, unknown> | undefined
      );
      const allowSequentialSeal =
        canPrestartSequentialStreamedToolChunks(agentContext) ||
        streamedToolCallAdapterAllowsSequentialSeal(
          chunk.response_metadata as Record<string, unknown> | undefined
        );
      const canStreamEager =
        chunk.tool_calls?.some((call) => typeof call.args === 'string') !==
          true &&
        (allowSequentialSeal || hasExplicitStreamedToolCallSeals(chunk)) &&
        !hasPotentialDirectToolInStreamContext({ graph, agentContext }) &&
        isEagerToolExecutionEnabledForBatch({ graph, metadata, agentContext });
      if (canStreamEager) {
        recordEagerToolCallChunks({
          graph,
          stepKey,
          toolCallChunks: chunk.tool_call_chunks,
          seal: streamedToolCallSeal,
        });
      }
      await handleToolCallChunks({
        graph,
        stepKey,
        toolCallChunks: chunk.tool_call_chunks,
        metadata,
        observedAt,
      });
      if (canStreamEager) {
        if (runScopeInvalidated()) {
          return;
        }
        throwIfRunBreakerTripped();
        startReadyStreamedEagerToolExecutions({
          graph,
          metadata,
          agentContext,
          stepKey,
          toolCallChunks: chunk.tool_call_chunks,
          seal: streamedToolCallSeal,
          allowSequentialSeal,
          sealAll: hasFinalToolCallSignal(chunk),
        });
      }
    }

    if (!hasOnArrivalToolCallSeal(chunk) && !runScopeInvalidated()) {
      throwIfRunBreakerTripped();
      startPreparedSubagents(graph, agentContext, chunk, metadata);
    }

    if (isEmptyContent || content == null) {
      return;
    }

    if (hasGoogleServerSideToolContent) {
      return;
    }

    if (Array.isArray(content) && content.every(isTextContentPart)) {
      const contentGroups = splitAssistantTextContentByPhase(content);
      const currentStepId = graph.stepKeyIds.get(stepKey)?.at(-1);
      const currentStep =
        currentStepId == null ? undefined : graph.getRunStep(currentStepId);
      const currentPhase =
        currentStep?.stepDetails.type === StepTypes.MESSAGE_CREATION
          ? currentStep.stepDetails.message_creation.phase
          : undefined;
      const nextPhase = getMessageCreationContentMetadata(
        contentGroups[0]
      ).phase;
      const phaseChanged =
        currentPhase != null && nextPhase != null && currentPhase !== nextPhase;
      if (contentGroups.length > 1 || phaseChanged) {
        for (const contentGroup of contentGroups) {
          const currentStepId = await dispatchMessageCreationStep({
            graph,
            stepKey,
            content: contentGroup,
            metadata,
          });
          await graph.dispatchMessageDelta(
            currentStepId,
            { content: contentGroup },
            metadata
          );
        }
        noteBypassedText(inlineText, content);
        return;
      }
    }

    if (
      inlineSource === '' &&
      inlineText.held !== '' &&
      (agentContext.currentTokenType === ContentTypes.TEXT ||
        agentContext.tokenTypeSwitch === 'content')
    ) {
      return;
    }
    if (
      inlineSource != null &&
      inlineSource !== '' &&
      (agentContext.currentTokenType === ContentTypes.TEXT ||
        agentContext.tokenTypeSwitch === 'content')
    ) {
      const pieces = takeInlinePieces(inlineText, inlineSource, metadata);
      const last = pieces.pop();
      if (last == null) {
        return;
      }
      for (const piece of pieces) {
        setInlineTokenType(agentContext, piece);
        await dispatchInlinePiece({ graph, piece, metadata });
        if (runScopeInvalidated()) {
          return;
        }
        throwIfRunBreakerTripped();
      }
      const keepArray =
        Array.isArray(content) &&
        pieces.length === 0 &&
        last.type === ContentTypes.TEXT &&
        last.content === inlineSource &&
        inlineText.held === '' &&
        agentContext.currentTokenType === ContentTypes.TEXT;
      if (!keepArray) {
        setInlineTokenType(agentContext, last);
        content = last.content;
        stepKey = graph.getStepKey(metadata);
      }
    }

    const message_id = getMessageId(stepKey, graph) ?? '';
    if (message_id) {
      const fallbackContentType =
        agentContext.currentTokenType === ContentTypes.TEXT
          ? ContentTypes.TEXT
          : ContentTypes.THINK;
      await graph.dispatchRunStep(
        stepKey,
        {
          type: StepTypes.MESSAGE_CREATION,
          message_creation: {
            message_id,
            ...getMessageCreationContentMetadata(content, fallbackContentType),
          },
        },
        metadata
      );
    }

    let stepId = graph.getStepIdByKey(stepKey);
    let runStep = graph.getRunStep(stepId);
    if (
      shouldStartFreshMessageStepAfterGoogleServerSideTool({
        graph,
        stepId,
        runStep,
        content,
      })
    ) {
      stepId = await dispatchMessageCreationStep({
        graph,
        stepKey,
        content,
        metadata,
      });
      runStep = graph.getRunStep(stepId);
    }
    if (
      graph.providerTextProtection != null &&
      runStep?.type === StepTypes.TOOL_CALLS &&
      agentContext.currentTokenType === ContentTypes.TEXT &&
      (typeof content === 'string' || content.every(isTextContentPart))
    ) {
      stepId = await dispatchMessageCreationStep({
        graph,
        stepKey,
        content,
        contentType: ContentTypes.TEXT,
        metadata,
      });
      if (runScopeInvalidated()) return;
      throwIfRunBreakerTripped();
      runStep = graph.getRunStep(stepId);
    }
    if (!runStep) {
      console.warn(`\n
==============================================================


Run step for ${stepId} does not exist, cannot dispatch delta event.

event: ${event}
stepId: ${stepId}
stepKey: ${stepKey}
message_id: ${message_id}
hasToolCalls: ${hasToolCalls}
hasToolCallChunks: ${hasToolCallChunks}

==============================================================
\n`);
      return;
    }

    /* Note: tool call chunks may have non-empty content that matches the current tool chunk generation */
    if (typeof content === 'string' && runStep.type === StepTypes.TOOL_CALLS) {
      return;
    } else if (
      hasToolCallChunks &&
      (chunk.tool_call_chunks?.some((tc) => tc.args === content) ?? false)
    ) {
      return;
    } else if (typeof content === 'string') {
      if (agentContext.currentTokenType === ContentTypes.TEXT) {
        if (inlineSource == null) noteBypassedText(inlineText, content);
        await graph.dispatchMessageDelta(
          stepId,
          {
            content: [
              {
                type: ContentTypes.TEXT,
                text: content,
              },
            ],
          },
          metadata
        );
      } else {
        await graph.dispatchReasoningDelta(
          stepId,
          {
            content: [
              {
                type: ContentTypes.THINK,
                think: content,
              },
            ],
          },
          metadata
        );
      }
    } else if (content.every((c) => isTextContentPart(c))) {
      if (inlineSource == null) noteBypassedText(inlineText, content);
      await graph.dispatchMessageDelta(
        stepId,
        {
          content,
        },
        metadata
      );
    } else if (content.every((c) => isReasoningContentBlock(c))) {
      /** Resolved only for an agent that replays reasoning, not per delta of every stream. */
      let servingModel: string | undefined;
      if (agentContext.providerReasoningReplay) {
        const invokedModel = metadata?.[Constants.INVOKED_MODEL];
        servingModel =
          typeof invokedModel === 'string' && invokedModel !== ''
            ? invokedModel
            : resolveClientOptionsModel(agentContext.clientOptions);
      }
      await graph.dispatchReasoningDelta(
        stepId,
        {
          content: content.map((c) => {
            const think: t.ReasoningDeltaUpdate = {
              type: ContentTypes.THINK,
              think:
                (c as t.ThinkingContentText).thinking ??
                (c as Partial<t.GoogleReasoningContentText>).reasoning ??
                (c as Partial<t.BedrockReasoningContentText>).reasoningText
                  ?.text ??
                '',
            };
            const providerReplay =
              servingModel != null
                ? getReasoningReplay(c, servingModel)
                : undefined;
            if (providerReplay != null) {
              think.provider_replay = providerReplay;
            }
            return think;
          }),
        },
        metadata
      );
    }
  }
  handleReasoning(
    chunk: Partial<AIMessageChunk>,
    agentContext: AgentContext
  ): void {
    let reasoning_content = chunk.additional_kwargs?.[
      agentContext.reasoningKey
    ] as string | Partial<ChatOpenAIReasoningSummary> | undefined;
    if (
      Array.isArray(chunk.content) &&
      (chunk.content[0]?.type === ContentTypes.THINKING ||
        chunk.content[0]?.type === ContentTypes.REASONING ||
        chunk.content[0]?.type === ContentTypes.REASONING_CONTENT ||
        chunk.content[0]?.type === 'redacted_thinking')
    ) {
      reasoning_content = 'valid';
    } else if (
      (agentContext.provider === Providers.OPENAI ||
        agentContext.provider === Providers.AZURE) &&
      reasoning_content != null &&
      typeof reasoning_content !== 'string' &&
      reasoning_content.summary?.[0]?.text != null &&
      reasoning_content.summary[0].text
    ) {
      reasoning_content = 'valid';
    } else if (
      agentContext.provider === Providers.OPENROUTER &&
      // Only set reasoning as valid if content is NOT present (content signals end of reasoning)
      (chunk.content == null || chunk.content === '') &&
      // Check for reasoning_details (final chunk) OR reasoning string (intermediate chunks)
      ((chunk.additional_kwargs?.reasoning_details != null &&
        Array.isArray(chunk.additional_kwargs.reasoning_details) &&
        chunk.additional_kwargs.reasoning_details.length > 0) ||
        (typeof chunk.additional_kwargs?.reasoning === 'string' &&
          chunk.additional_kwargs.reasoning !== '') ||
        (typeof chunk.additional_kwargs?.reasoning_content === 'string' &&
          chunk.additional_kwargs.reasoning_content !== ''))
    ) {
      reasoning_content = 'valid';
    }
    if (
      reasoning_content != null &&
      reasoning_content !== '' &&
      (chunk.content == null ||
        chunk.content === '' ||
        reasoning_content === 'valid')
    ) {
      agentContext.currentTokenType = ContentTypes.THINK;
      agentContext.tokenTypeSwitch = 'reasoning';
      if (agentContext.inlineText != null) agentContext.inlineText.closed = false;
      return;
    } else if (
      agentContext.tokenTypeSwitch === 'reasoning' &&
      agentContext.currentTokenType !== ContentTypes.TEXT &&
      ((chunk.content != null && chunk.content !== '') ||
        (chunk.tool_calls?.length ?? 0) > 0 ||
        (chunk.tool_call_chunks?.length ?? 0) > 0)
    ) {
      agentContext.currentTokenType = ContentTypes.TEXT;
      agentContext.tokenTypeSwitch = 'content';
      agentContext.reasoningTransitionCount++;
    } else if (agentContext.inlineText?.closed === true) {
      agentContext.currentTokenType = ContentTypes.TEXT;
      agentContext.tokenTypeSwitch = 'content';
      agentContext.reasoningTransitionCount++;
      agentContext.inlineText.closed = false;
    }
  }
}

type SignedText = Record<string, string | undefined>;

/**
 * Appends a streamed delta's replay blocks to the stored ones. Copy-on-write:
 * only the open last block takes text, so it alone is copied and a delta
 * costs O(blocks) rather than O(reasoning text) over a long thought.
 */
function mergeReplayBlocks<B extends object>(
  existing: { model: string; blocks: B[] } | undefined,
  incoming: { model: string; blocks: B[] } | undefined,
  signedText: (block: B) => SignedText | undefined,
  textKey: 'thinking' | 'text',
  copy: (block: B) => B
): { model: string; blocks: B[] } | undefined {
  if (incoming == null) {
    return existing;
  }
  const blocks =
    existing?.model === incoming.model ? existing.blocks.slice() : [];
  let ownsLast = false;
  for (const block of incoming.blocks) {
    const next = signedText(block);
    const last = blocks.length - 1;
    const current = last >= 0 ? signedText(blocks[last]) : undefined;
    // A signature closes its block, so later text or a signature of its own starts the next one
    const startsNewBlock =
      current?.signature != null &&
      current.signature !== '' &&
      (typeof next?.[textKey] === 'string' ||
        (next?.signature != null && next.signature !== ''));
    if (next == null || current == null || startsNewBlock) {
      blocks.push(copy(block));
      ownsLast = true;
      continue;
    }
    if (!ownsLast) {
      blocks[last] = copy(blocks[last]);
      ownsLast = true;
    }
    const target = signedText(blocks[last]) as SignedText;
    const text = next[textKey];
    if (typeof text === 'string') {
      target[textKey] = (target[textKey] ?? '') + text;
    }
    if (typeof next.signature === 'string') {
      target.signature = (target.signature ?? '') + next.signature;
    }
  }
  return { model: incoming.model, blocks };
}

function mergeProviderReasoningReplay(
  existing: t.ProviderReasoningReplay | undefined,
  incoming: t.ProviderReasoningReplay | undefined
): t.ProviderReasoningReplay | undefined {
  if (incoming == null) {
    return existing;
  }
  const anthropic = mergeReplayBlocks(
    existing?.anthropic,
    incoming.anthropic,
    (block) => (block.type === ContentTypes.THINKING ? block : undefined),
    'thinking',
    (block) => ({ ...block })
  );
  const bedrock = mergeReplayBlocks(
    existing?.bedrock,
    incoming.bedrock,
    (block) => block.reasoningText,
    'text',
    (block) => ({
      ...block,
      ...(block.reasoningText != null && {
        reasoningText: { ...block.reasoningText },
      }),
    })
  );
  return {
    ...(anthropic != null && { anthropic }),
    ...(bedrock != null && { bedrock }),
  };
}

export function createContentAggregator(): t.ContentAggregatorResult {
  type ToolStepContentState = {
    indices: Set<number>;
    chunkIndices: Map<number, number>;
    unclaimedIndices: Set<number>;
    unboundIndices: Set<number>;
    callIdsByIndex: Map<number, string>;
  };

  const contentParts: Array<t.MessageContentComplex | undefined> = [];
  const stepMap = new Map<string, t.RunStep>();
  const toolCallContentIndexMap = new Map<string, number>();
  const providerItemsByToolCallId = new Map<string, t.ProviderOutputItems>();
  const sourceContentIndexMap = new Map<number, number>();
  const toolStepContentMap = new Map<string, ToolStepContentState>();
  let indexedContentLength = 0;
  /** Physical append cursor; event/chunk indices are correlation keys, not array offsets. */
  let nextContentIndex = 0;
  // Track agentId and groupId for each content index (applied to content parts)
  const contentMetaMap = new Map<
    number,
    { agentId?: string; groupId?: number }
  >();
  /** A delta's content may carry several parts (e.g. Google server-side tool
   *  chunks emit multiple reasoning entries at once); every entry must reach
   *  the step's slot, in order, or streamed text is silently lost. */
  const getDeltaContentParts = (
    content?: t.MessageDelta['content'] | t.MessageContentComplex
  ): t.MessageContentComplex[] => {
    if (content == null) {
      return [];
    }
    return Array.isArray(content) ? content : [content];
  };
  const indexContentPart = (
    index: number,
    contentPart?: t.MessageContentComplex
  ): void => {
    if (contentPart == null) {
      return;
    }
    if (contentPart.type === ContentTypes.TOOL_CALL) {
      const toolCallId = contentPart.tool_call.id;
      if (toolCallId != null && toolCallId !== '') {
        toolCallContentIndexMap.set(toolCallId, index);
      }
    }
    const hasAgentId =
      contentPart.agentId != null && contentPart.agentId !== '';
    const hasGroupId = contentPart.groupId != null;
    if (hasAgentId || hasGroupId) {
      const existingMeta = contentMetaMap.get(index) ?? {};
      if (hasAgentId) {
        existingMeta.agentId = contentPart.agentId;
      }
      if (hasGroupId) {
        existingMeta.groupId = contentPart.groupId;
      }
      contentMetaMap.set(index, existingMeta);
    }
  };
  const syncSeededContent = (): void => {
    /** Hosts can seed pre-pause content after creating the aggregator. */
    for (
      let index = indexedContentLength;
      index < contentParts.length;
      index++
    ) {
      indexContentPart(index, contentParts[index]);
    }
    indexedContentLength = contentParts.length;
    nextContentIndex = Math.max(nextContentIndex, contentParts.length);
  };
  const getToolCallContentIndex = (
    toolCallId: string | undefined
  ): number | undefined => {
    if (toolCallId == null || toolCallId === '') {
      return undefined;
    }
    syncSeededContent();
    return toolCallContentIndexMap.get(toolCallId);
  };
  /**
   * The content index of a call announced by `runStep`. Providers may repeat a
   * call id in a later round, so a finished part of another round is not this
   * call's: its id is released and the call gets a part of its own.
   */
  const claimToolCallContentIndex = (
    toolCallId: string | undefined,
    { roundId }: t.RunStep
  ): number | undefined => {
    const contentIndex = getToolCallContentIndex(toolCallId);
    if (contentIndex == null || toolCallId == null || roundId == null) {
      return contentIndex;
    }
    const part = contentParts[contentIndex];
    if (
      part?.type !== ContentTypes.TOOL_CALL ||
      part.tool_call?.progress !== 1 ||
      part.tool_call.roundId === roundId
    ) {
      return contentIndex;
    }
    toolCallContentIndexMap.delete(toolCallId);
    providerItemsByToolCallId.delete(toolCallId);
    return undefined;
  };
  const allocateContentIndex = (minimumIndex = 0): number => {
    syncSeededContent();
    const contentIndex = Math.max(nextContentIndex, minimumIndex);
    nextContentIndex = contentIndex + 1;
    return contentIndex;
  };
  const resolveSourceContentIndex = (sourceIndex: number): number => {
    const existingIndex = sourceContentIndexMap.get(sourceIndex);
    if (existingIndex != null) {
      return existingIndex;
    }
    const contentIndex = allocateContentIndex(sourceIndex);
    sourceContentIndexMap.set(sourceIndex, contentIndex);
    return contentIndex;
  };
  const createToolStepContentState = (
    contentIndex: number
  ): ToolStepContentState => ({
    indices: new Set<number>([contentIndex]),
    chunkIndices: new Map<number, number>(),
    unclaimedIndices: new Set<number>([contentIndex]),
    unboundIndices: new Set<number>([contentIndex]),
    callIdsByIndex: new Map<number, string>(),
  });
  const registerToolContentIndex = (
    state: ToolStepContentState,
    contentIndex: number,
    toolCallId?: string
  ): void => {
    if (!state.indices.has(contentIndex)) {
      state.indices.add(contentIndex);
      state.unclaimedIndices.add(contentIndex);
      state.unboundIndices.add(contentIndex);
    }
    if (toolCallId != null && toolCallId !== '') {
      const existingToolCallId = state.callIdsByIndex.get(contentIndex);
      if (
        existingToolCallId != null &&
        existingToolCallId !== toolCallId &&
        toolCallContentIndexMap.get(existingToolCallId) === contentIndex
      ) {
        toolCallContentIndexMap.delete(existingToolCallId);
      }
      toolCallContentIndexMap.set(toolCallId, contentIndex);
      state.callIdsByIndex.set(contentIndex, toolCallId);
      state.unboundIndices.delete(contentIndex);
    }
  };
  const takeFirstIndex = (indices: Set<number>): number | undefined => {
    const contentIndex = indices.values().next().value;
    if (contentIndex != null) {
      indices.delete(contentIndex);
    }
    return contentIndex;
  };
  const setContentMeta = (index: number, runStep: t.RunStep): void => {
    const hasAgentId = runStep.agentId != null && runStep.agentId !== '';
    const hasGroupId = runStep.groupId != null;
    if (!hasAgentId && !hasGroupId) {
      return;
    }
    const existingMeta = contentMetaMap.get(index) ?? {};
    if (hasAgentId) {
      existingMeta.agentId = runStep.agentId;
    }
    if (hasGroupId) {
      existingMeta.groupId = runStep.groupId;
    }
    contentMetaMap.set(index, existingMeta);
  };
  const applyContentMetadata = (index: number): void => {
    const contentPart = contentParts[index];
    if (contentPart == null) {
      return;
    }
    const meta = contentMetaMap.get(index);
    if (meta?.agentId != null) {
      contentPart.agentId = meta.agentId;
    }
    if (meta?.groupId != null) {
      contentPart.groupId = meta.groupId;
    }
  };

  const updateContent = (
    index: number,
    contentPart?: t.MessageContentComplex,
    finalUpdate = false
  ): void => {
    if (!contentPart) {
      console.warn('No content part found in \'updateContent\'');
      return;
    }
    const partType = contentPart.type ?? '';
    if (!partType) {
      console.warn('No content type found in content part');
      return;
    }

    if (!contentParts[index] && partType !== ContentTypes.TOOL_CALL) {
      contentParts[index] = { type: partType };
    }

    if (!partType.startsWith(contentParts[index]?.type ?? '')) {
      console.warn('Content type mismatch');
      return;
    }

    const incomingText =
      ContentTypes.TEXT in contentPart && typeof contentPart.text === 'string'
        ? contentPart.text
        : undefined;
    /**
     * Anthropic emits a search turn's citations as their own `citations_delta`,
     * which arrives here as a text part carrying `citations` and no `text`.
     */
    const { citations } = contentPart as {
      citations?: t.MessageDeltaUpdate['citations'];
    };
    const incomingCitations = Array.isArray(citations) ? citations : undefined;
    const { edits } = contentPart as { edits?: t.MessageDeltaUpdate['edits'] };
    const incomingEdits = Array.isArray(edits) ? edits : undefined;

    if (
      partType.startsWith(ContentTypes.TEXT) &&
      (incomingText !== undefined ||
        incomingCitations !== undefined ||
        incomingEdits !== undefined)
    ) {
      // TODO: update this!!
      const currentContent = contentParts[index] as t.MessageDeltaUpdate;
      const text = (currentContent.text || '') + (incomingText ?? '');
      const update: t.MessageDeltaUpdate = {
        type: ContentTypes.TEXT,
        text:
          incomingEdits === undefined
            ? text
            : applyTextEdits(text, incomingEdits),
      };

      if (contentPart.tool_call_ids) {
        update.tool_call_ids = contentPart.tool_call_ids;
      } else if (incomingText === undefined && currentContent.tool_call_ids) {
        /** A citations-only delta must not drop ids already accumulated */
        update.tool_call_ids = currentContent.tool_call_ids;
      }

      if (incomingCitations !== undefined) {
        update.citations =
          currentContent.citations !== undefined
            ? [...currentContent.citations, ...incomingCitations]
            : [...incomingCitations];
      } else if (currentContent.citations !== undefined) {
        update.citations = currentContent.citations;
      }
      contentParts[index] = update;
    } else if (
      partType.startsWith(ContentTypes.THINK) &&
      ContentTypes.THINK in contentPart &&
      typeof contentPart.think === 'string'
    ) {
      const currentContent = contentParts[index] as t.ReasoningDeltaUpdate;
      const providerReplay = mergeProviderReasoningReplay(
        currentContent.provider_replay,
        (contentPart as t.ReasoningContentText).provider_replay
      );
      const update: t.ReasoningDeltaUpdate = {
        type: ContentTypes.THINK,
        think: (currentContent.think || '') + contentPart.think,
        ...(providerReplay != null && { provider_replay: providerReplay }),
      };
      contentParts[index] = update;
    } else if (
      partType.startsWith(ContentTypes.AGENT_UPDATE) &&
      ContentTypes.AGENT_UPDATE in contentPart &&
      contentPart.agent_update != null
    ) {
      const update: t.AgentUpdate = {
        type: ContentTypes.AGENT_UPDATE,
        agent_update: contentPart.agent_update,
      };

      contentParts[index] = update;
    } else if (partType === 'toolCall' || partType === 'toolResponse') {
      contentParts[index] = contentPart;
    } else if (partType === ContentTypes.SUMMARY) {
      const currentSummary = contentParts[index] as
        | t.SummaryContentBlock
        | undefined;
      const incoming = contentPart as t.SummaryContentBlock;
      contentParts[index] = {
        ...incoming,
        content: [
          ...(currentSummary?.content ?? []),
          ...(incoming.content ?? []),
        ],
      };
    } else if (
      partType === ContentTypes.IMAGE_URL &&
      'image_url' in contentPart
    ) {
      const current = contentParts[index];
      if (
        current == null ||
        !('image_url' in current) ||
        current.image_url == null
      ) {
        contentParts[index] = {
          ...current,
          type: partType,
          image_url: contentPart.image_url,
        };
      }
    } else if (
      partType === ContentTypes.TOOL_CALL &&
      'tool_call' in contentPart
    ) {
      const incomingName = contentPart.tool_call.name;
      const incomingId = contentPart.tool_call.id;
      const toolCallArgs = (contentPart.tool_call as t.ToolCallPart).args;

      // When we receive a tool call with a name, it's the complete tool call
      // Consolidate with any previously accumulated args from chunks
      const hasValidName = incomingName != null && incomingName !== '';

      // Only process if incoming has a valid name (complete tool call)
      // or if we're doing a final update with complete data
      if (!hasValidName && !finalUpdate) {
        return;
      }

      const existingContent = contentParts[index] as
        | (Omit<t.ToolCallContent, 'tool_call'> & {
            tool_call?: t.ToolCallPart & t.PartMetadata;
          })
        | undefined;
      if (!finalUpdate && existingContent?.tool_call?.progress === 1) {
        return;
      }

      /** When args are a valid object, they are likely already invoked */
      let args =
        finalUpdate ||
        typeof existingContent?.tool_call?.args === 'object' ||
        typeof toolCallArgs === 'object'
          ? contentPart.tool_call.args
          : (existingContent?.tool_call?.args ?? '') + (toolCallArgs ?? '');
      if (
        finalUpdate &&
        args == null &&
        existingContent?.tool_call?.args != null
      ) {
        args = existingContent.tool_call.args;
      }

      const id =
        getNonEmptyValue([incomingId, existingContent?.tool_call?.id]) ?? '';
      const name =
        getNonEmptyValue([incomingName, existingContent?.tool_call?.name]) ??
        '';
      const existingToolCallId = existingContent?.tool_call?.id;
      if (
        existingToolCallId != null &&
        existingToolCallId !== '' &&
        existingToolCallId !== id &&
        toolCallContentIndexMap.get(existingToolCallId) === index
      ) {
        toolCallContentIndexMap.delete(existingToolCallId);
      }

      const newToolCall: ToolCall &
        t.PartMetadata &
        Pick<
          t.ToolCallPart,
          'outcome' | 'roundId' | 'providerItems' | 'outputFormat'
        > = {
          id,
          name,
          args,
          type: ToolCallTypes.TOOL_CALL,
        };

      const auth =
        contentPart.tool_call.auth ?? existingContent?.tool_call?.auth;
      const expiresAt =
        contentPart.tool_call.expires_at ??
        existingContent?.tool_call?.expires_at;
      if (auth != null) {
        newToolCall.auth = auth;
        newToolCall.expires_at = expiresAt;
      }
      const roundId =
        (contentPart.tool_call as t.ToolCallPart).roundId ??
        existingContent?.tool_call?.roundId;
      if (roundId != null) {
        newToolCall.roundId = roundId;
      }
      const providerItems =
        existingContent?.tool_call?.providerItems ??
        providerItemsByToolCallId.get(id);
      if (providerItems != null) {
        newToolCall.providerItems = providerItems;
      }

      if (finalUpdate) {
        newToolCall.progress = 1;
        newToolCall.output = contentPart.tool_call.output;
        const { ref, unresolved_refs, resolved_args } =
          contentPart.tool_call as t.ToolCallPart;
        Object.assign(newToolCall, {
          ...(ref != null && { ref }),
          ...(unresolved_refs != null && { unresolved_refs }),
          ...(resolved_args != null && { resolved_args }),
        });
        const outcome = (contentPart.tool_call as t.ToolCallPart).outcome;
        if (outcome != null) {
          newToolCall.outcome = outcome;
        }
        const { outputFormat } = contentPart.tool_call as t.ToolCallPart;
        if (outputFormat != null) {
          newToolCall.outputFormat = outputFormat;
        }
      }

      const dispatched = finalUpdate
        ? (contentPart.tool_call as t.ToolCallPart).dispatched
        : undefined;
      contentParts[index] = {
        type: ContentTypes.TOOL_CALL,
        tool_call:
          dispatched != null ? { ...newToolCall, dispatched } : newToolCall,
      };
      indexContentPart(index, contentParts[index]);
      indexedContentLength = Math.max(indexedContentLength, index + 1);
    }

    // Apply agentId (for MultiAgentGraph) and groupId (for parallel execution) to content parts
    // - agentId present → MultiAgentGraph (show agent labels)
    // - groupId present → parallel execution (render columns)
    applyContentMetadata(index);
  };

  const aggregateContent = ({
    event,
    data,
  }: {
    event: GraphEvents;
    data:
      | t.RunStep
      | t.AgentUpdate
      | t.MessageDeltaEvent
      | t.ReasoningDeltaEvent
      | t.RunStepDeltaEvent
      | t.ProviderOutputItemsEvent
      | t.SummarizeDeltaData
      | t.SummarizeCompleteEvent
      | { result: t.ToolEndEvent };
  }): void => {
    if (event === GraphEvents.ON_PROVIDER_OUTPUT_ITEMS) {
      for (const { id, providerItems } of (data as t.ProviderOutputItemsEvent)
        .tool_calls) {
        providerItemsByToolCallId.set(id, providerItems);
        const index = toolCallContentIndexMap.get(id);
        const part = index != null ? contentParts[index] : undefined;
        if (part?.type === ContentTypes.TOOL_CALL && part.tool_call != null) {
          part.tool_call = { ...part.tool_call, providerItems };
        }
      }
      return;
    }

    if (event === GraphEvents.ON_SUMMARIZE_DELTA) {
      const deltaData = data as t.SummarizeDeltaData;
      const runStep = stepMap.get(deltaData.id);
      if (!runStep) {
        console.warn('No run step found for summarize delta event');
        return;
      }
      if (deltaData.reset === true) {
        contentParts[runStep.index] = { type: ContentTypes.SUMMARY };
      }
      updateContent(runStep.index, deltaData.delta.summary);
      return;
    }

    if (event === GraphEvents.ON_SUMMARIZE_COMPLETE) {
      const completeData = data as t.SummarizeCompleteEvent;
      const summary = completeData.summary;
      if (!summary?.boundary) {
        return;
      }
      const runStep = stepMap.get(summary.boundary.messageId);
      if (!runStep) {
        return;
      }
      // Replace accumulated delta text with the authoritative final summary.
      // Multi-stage summarization streams deltas from each chunk, which
      // concatenate in updateContent.  This event carries only the correct
      // final text from the last stage.
      contentParts[runStep.index] = summary;
      applyContentMetadata(runStep.index);
      return;
    }

    if (event === GraphEvents.ON_RUN_STEP) {
      const incomingRunStep = data as t.RunStep;
      const toolCalls =
        incomingRunStep.stepDetails.type === StepTypes.TOOL_CALLS
          ? (incomingRunStep.stepDetails.tool_calls as ToolCall[] | undefined)
          : undefined;
      syncSeededContent();
      let runStepIndex: number;
      const toolCallIndices: number[] = [];
      if (toolCalls && toolCalls.length > 0) {
        for (let index = 0; index < toolCalls.length; index++) {
          const toolCallId = toolCalls[index].id;
          let contentIndex = claimToolCallContentIndex(
            toolCallId,
            incomingRunStep
          );
          if (contentIndex == null) {
            contentIndex =
              index === 0
                ? resolveSourceContentIndex(incomingRunStep.index)
                : allocateContentIndex();
          } else if (index === 0) {
            sourceContentIndexMap.set(incomingRunStep.index, contentIndex);
          }
          toolCallIndices.push(contentIndex);
        }
        runStepIndex = toolCallIndices[0];
      } else {
        runStepIndex = resolveSourceContentIndex(incomingRunStep.index);
      }
      const runStep =
        runStepIndex !== incomingRunStep.index
          ? { ...incomingRunStep, index: runStepIndex }
          : incomingRunStep;
      stepMap.set(runStep.id, runStep);

      setContentMeta(runStep.index, runStep);

      if (runStep.summary != null) {
        updateContent(runStep.index, runStep.summary);
      }

      if (runStep.stepDetails.type === StepTypes.TOOL_CALLS) {
        const toolStepContent =
          toolStepContentMap.get(runStep.id) ??
          createToolStepContentState(runStep.index);
        registerToolContentIndex(toolStepContent, runStep.index);
        (runStep.stepDetails.tool_calls as ToolCall[] | undefined)?.forEach(
          (toolCall, toolCallIndex) => {
            const contentIndex =
              toolCallIndices[toolCallIndex] ?? runStep.index;
            const toolCallId = toolCall.id ?? '';
            registerToolContentIndex(toolStepContent, contentIndex, toolCallId);
            const contentPart: t.MessageContentComplex = {
              type: ContentTypes.TOOL_CALL,
              tool_call: {
                args: toolCall.args,
                name: toolCall.name,
                id: toolCallId,
                ...(runStep.roundId != null && { roundId: runStep.roundId }),
              },
            };

            setContentMeta(contentIndex, runStep);
            updateContent(contentIndex, contentPart);
          }
        );
        toolStepContentMap.set(runStep.id, toolStepContent);
      }
    } else if (event === GraphEvents.ON_MESSAGE_DELTA) {
      const messageDelta = data as t.MessageDeltaEvent;
      const runStep = stepMap.get(messageDelta.id);
      if (!runStep) {
        console.warn('No run step or runId found for message delta event');
        return;
      }

      for (const contentPart of getDeltaContentParts(
        messageDelta.delta.content
      )) {
        updateContent(runStep.index, contentPart);
      }
    } else if (
      event === GraphEvents.ON_AGENT_UPDATE &&
      (data as t.AgentUpdate | undefined)?.agent_update
    ) {
      const contentPart = data as t.AgentUpdate | undefined;
      if (!contentPart) {
        return;
      }
      const contentIndex = resolveSourceContentIndex(
        contentPart.agent_update.index
      );
      updateContent(contentIndex, {
        ...contentPart,
        agent_update: {
          ...contentPart.agent_update,
          index: contentIndex,
        },
      });
    } else if (event === GraphEvents.ON_REASONING_DELTA) {
      const reasoningDelta = data as t.ReasoningDeltaEvent;
      const runStep = stepMap.get(reasoningDelta.id);
      if (!runStep) {
        console.warn('No run step or runId found for reasoning delta event');
        return;
      }

      for (const contentPart of getDeltaContentParts(
        reasoningDelta.delta.content
      )) {
        updateContent(runStep.index, contentPart);
      }
    } else if (event === GraphEvents.ON_RUN_STEP_DELTA) {
      const runStepDelta = data as t.RunStepDeltaEvent;
      const runStep = stepMap.get(runStepDelta.id);
      if (!runStep) {
        console.warn('No run step or runId found for run step delta event');
        return;
      }

      if (
        runStepDelta.delta.type === StepTypes.TOOL_CALLS &&
        runStepDelta.delta.tool_calls
      ) {
        const toolStepContent =
          toolStepContentMap.get(runStepDelta.id) ??
          createToolStepContentState(runStep.index);
        runStepDelta.delta.tool_calls.forEach((toolCallDelta) => {
          const chunkIndex =
            typeof toolCallDelta.index === 'number'
              ? toolCallDelta.index
              : undefined;
          const explicitToolCallId =
            toolCallDelta.id != null && toolCallDelta.id !== ''
              ? toolCallDelta.id
              : undefined;
          let contentIndex = claimToolCallContentIndex(
            explicitToolCallId,
            runStep
          );
          if (contentIndex == null && chunkIndex != null) {
            contentIndex = toolStepContent.chunkIndices.get(chunkIndex);
          }
          const soleContentIndex =
            toolStepContent.indices.size === 1
              ? toolStepContent.indices.values().next().value
              : undefined;
          if (
            contentIndex == null &&
            explicitToolCallId == null &&
            soleContentIndex != null &&
            (chunkIndex == null ||
              toolStepContent.callIdsByIndex.has(soleContentIndex) ||
              toolStepContent.unclaimedIndices.has(soleContentIndex))
          ) {
            contentIndex = soleContentIndex;
          }
          if (contentIndex == null) {
            if (chunkIndex == null && explicitToolCallId == null) {
              console.warn(
                'No tool call id or chunk index found for run step delta event'
              );
              return;
            }
            contentIndex =
              explicitToolCallId == null
                ? takeFirstIndex(toolStepContent.unclaimedIndices)
                : takeFirstIndex(toolStepContent.unboundIndices);
            contentIndex ??= allocateContentIndex();
          }
          registerToolContentIndex(
            toolStepContent,
            contentIndex,
            explicitToolCallId
          );
          if (chunkIndex != null) {
            toolStepContent.chunkIndices.set(chunkIndex, contentIndex);
            toolStepContent.unclaimedIndices.delete(contentIndex);
            toolStepContent.unboundIndices.delete(contentIndex);
          }
          const toolCallId =
            explicitToolCallId ??
            toolStepContent.callIdsByIndex.get(contentIndex);

          const contentPart: t.MessageContentComplex = {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              args: toolCallDelta.args ?? '',
              name: toolCallDelta.name,
              id: toolCallId,
              auth: runStepDelta.delta.auth,
              expires_at: runStepDelta.delta.expires_at,
              /** A call first seen as a nameless chunk opens an empty step,
               *  so this delta, not `ON_RUN_STEP`, creates its part.
               *  Assigned rather than spread so a delta allocates nothing
               *  more; `updateContent` keeps only a defined id. */
              roundId: runStep.roundId,
            },
          };

          setContentMeta(contentIndex, runStep);
          updateContent(contentIndex, contentPart);
        });
        toolStepContentMap.set(runStepDelta.id, toolStepContent);
      }
    } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
      const { result } = data as unknown as {
        result:
          | t.ToolEndEvent
          | (t.SummaryCompleted & { id: string; index: number });
      };

      const { id: stepId } = result;

      const runStep = stepMap.get(stepId);

      if (result.type === ContentTypes.SUMMARY && 'summary' in result) {
        if (!runStep) {
          console.warn('No run step or runId found for completed step event');
          return;
        }
        contentParts[runStep.index] = result.summary as t.MessageContentComplex;
        applyContentMetadata(runStep.index);
      } else if ('tool_call' in result) {
        let contentIndex = getToolCallContentIndex(result.tool_call.id);
        if (contentIndex == null && runStep != null) {
          const toolStepContent = toolStepContentMap.get(runStep.id);
          if (toolStepContent?.indices.size === 1) {
            contentIndex = toolStepContent.indices.values().next().value;
          } else if (toolStepContent == null) {
            const declaredToolCalls =
              runStep.stepDetails.type === StepTypes.TOOL_CALLS
                ? runStep.stepDetails.tool_calls
                : undefined;
            if ((declaredToolCalls?.length ?? 0) <= 1) {
              contentIndex = runStep.index;
            }
          }
        }
        if (contentIndex == null) {
          console.warn(
            'No run step or tool call found for completed step event'
          );
          return;
        }
        if (runStep != null) {
          setContentMeta(contentIndex, runStep);
        }
        const toolCall = (result as t.ToolEndEvent).tool_call;
        const contentPart: t.MessageContentComplex = {
          type: ContentTypes.TOOL_CALL,
          tool_call:
            runStep?.roundId != null &&
            (toolCall as t.ToolCallPart).roundId == null
              ? { ...toolCall, roundId: runStep.roundId }
              : toolCall,
        };
        updateContent(contentIndex, contentPart, true);
      }
    }
  };

  return { contentParts, aggregateContent, stepMap };
}
