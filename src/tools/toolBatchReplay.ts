import { isBaseMessage } from '@langchain/core/messages';
import { Command, MemorySaver, isCommand } from '@langchain/langgraph';
import type { RunnableConfig } from '@langchain/core/runnables';
import type { BaseMessage } from '@langchain/core/messages';
import type { Interrupt } from '@langchain/langgraph';
import type {
  SubagentResumeManifest,
  SubagentToolNodeResumeState,
} from '@/tools/subagent/SubagentReplay';
import type { ToolOutputReferenceState } from '@/tools/toolOutputReferences';
import type { ToolApprovalReviewEvidence } from '@/hitl/approvalReview';
import type { PostToolBatchEntry } from '@/hooks/types';
import {
  isToolNodeResumeState,
  isToolOutputReferenceState,
  stripSubagentResumeManifest,
  requireValidSubagentResumeManifest,
  SUBAGENT_RESUME_MANIFEST_CONFIG_KEY,
} from '@/tools/subagent/SubagentReplay';
import {
  TOOL_APPROVAL_REVIEW_CONFIG_KEY,
  getToolApprovalReviewEvidence,
  createToolApprovalReviewEvidence,
} from '@/hitl/approvalReview';
import {
  attachRunStepResumeState,
  getRunStepResumeState,
  stripRunStepResumeState,
} from '@/tools/runStepResume';
import {
  isAskUserQuestionInterrupt,
  isToolApprovalInterrupt,
} from '@/types/hitl';
import { TOOL_APPROVAL_EXECUTION_SCOPE_CONFIG_KEY } from '@/hooks/types';
import { stableStringify } from '@/tools/eagerEventExecution';

export const TOOL_BATCH_REPLAY_KEY = '__librechat_tool_batch_replay';
export const TOOL_REPLAY_CONFIGS_KEY = '__librechat_tool_replay_configs';
export const TOOL_PENDING_APPROVAL_KEY = '__librechat_tool_pending_approval';
const TOOL_BATCH_PAYLOAD_KEY = '__librechat_tool_batch_payload';
const TOOL_BATCH_WRAPPER_KEY = '__librechat_tool_batch_wrapper';

export interface SettledToolBatchResult {
  proposal: { name: string; args: Record<string, unknown> };
  output: BaseMessage | Command;
  additionalContexts: string[];
  resolvedArgs?: Record<string, unknown>;
  /** Code-session identities injected into this completed direct call. */
  codeSessionBaseline?: Array<[string, string]>;
  completionHandled?: boolean;
  referenceContent?: string;
  turn?: number;
  /** What `PostToolBatch` hears about a call the host ran, once the batch is over. */
  batchEntry?: PostToolBatchEntry;
}

/** A call the host has to send again, with what it was first sent with. */
export interface WaitingToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
  turn?: number;
  /** What the tool asked, for whoever answers. */
  request: Record<string, unknown>;
  /** The host's own value. It stays in the checkpoint. */
  state?: string;
  round: number;
  /** A person allowed exactly these arguments. */
  approved: boolean;
  /** The arguments as the model wrote them, when references were filled in. */
  template?: Record<string, unknown>;
  unresolved?: string[];
}

/** The part of a batch that waits, and what its finished calls left for its end. */
export interface ToolInputPause {
  id: string;
  calls: WaitingToolCall[];
  contexts: string[];
  injected: BaseMessage[];
}

/** Saved beside the finished calls. A version that does not know it refuses the record. */
export const TOOL_INPUT_PAUSE_KEY = 'tool_input_pause';

/** The direct call still awaiting a reply and the prefix consumed by completed calls. */
export interface DirectResume {
  call?: string;
  consumed: number;
  /** Retained prefix at the last pause, including earlier rounds of this call. */
  next?: number;
  /** Calls held back until the interrupting group finishes. */
  deferred?: string[];
}

export interface ToolBatchReplayRecord {
  direct?: DirectResume;
  owner: string;
  batch: string;
  encoding: string;
  data: string;
  turnState?: SubagentToolNodeResumeState;
  referenceState?: ToolOutputReferenceState;
}

export type ToolReplayResumeStatus = 'active' | 'stale' | 'unverifiable';

interface ToolBatchReplayState {
  version: 1;
  approvalOwner?: string;
  /** Populated from the pending interrupt by Run, including question pauses. */
  interruptId?: string;
  questionCallId?: string;
  records: ToolBatchReplayRecord[];
  wrappedPayload?: boolean;
}

interface CheckpointPendingApproval extends ToolApprovalReviewEvidence {
  value: Interrupt['value'];
}

export function getCheckpointPendingApproval(
  config: RunnableConfig
): CheckpointPendingApproval | undefined {
  return config.configurable?.[TOOL_PENDING_APPROVAL_KEY] as
    | CheckpointPendingApproval
    | undefined;
}

type ToolReplayConfig = {
  [TOOL_PENDING_APPROVAL_KEY]?: CheckpointPendingApproval;
  [TOOL_BATCH_REPLAY_KEY]?: ToolBatchReplayState;
  [TOOL_APPROVAL_REVIEW_CONFIG_KEY]?: ToolApprovalReviewEvidence;
  [SUBAGENT_RESUME_MANIFEST_CONFIG_KEY]?: SubagentResumeManifest;
};

/** Use the same message/Command codec as LangGraph checkpoints. */
const serializer = new MemorySaver().serde;

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function isWaitingToolCall(value: unknown): value is WaitingToolCall {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    value.id.length > 0 &&
    typeof value.name === 'string' &&
    isRecord(value.args) &&
    (value.turn == null || Number.isSafeInteger(value.turn)) &&
    isRecord(value.request) &&
    (value.state == null || typeof value.state === 'string') &&
    Number.isSafeInteger(value.round) &&
    typeof value.approved === 'boolean' &&
    (value.template == null || isRecord(value.template)) &&
    (value.unresolved == null || Array.isArray(value.unresolved))
  );
}

function isToolInputPause(value: unknown): value is ToolInputPause {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    value.id.length > 0 &&
    Array.isArray(value.calls) &&
    value.calls.length > 0 &&
    value.calls.every(isWaitingToolCall) &&
    Array.isArray(value.contexts) &&
    value.contexts.every((context) => typeof context === 'string') &&
    Array.isArray(value.injected) &&
    value.injected.every((message) => isBaseMessage(message))
  );
}

/** A command is saved as a plain object, which `isCommand` rejects since LangGraph 1.7. */
function isSavedCommand(value: unknown): value is Command {
  return isCommand(value) || (isRecord(value) && value.lg_name === 'Command');
}

function bindLegacyReplayOwner(
  owner: string,
  configurable: Record<string, unknown>
): string {
  let identity: unknown;
  try {
    identity = JSON.parse(owner);
  } catch {
    return owner;
  }
  if (!Array.isArray(identity) || identity.length !== 3) {
    return owner;
  }
  return JSON.stringify([
    ...identity,
    typeof configurable.user_id === 'string' ? configurable.user_id : '',
    typeof configurable.thread_id === 'string' ? configurable.thread_id : '',
  ]);
}

function bindLegacyReplayState(
  state: ToolBatchReplayState | undefined,
  configurable: Record<string, unknown>
): ToolBatchReplayState | undefined {
  if (state == null) return undefined;
  return {
    ...state,
    approvalOwner:
      state.approvalOwner == null
        ? undefined
        : bindLegacyReplayOwner(state.approvalOwner, configurable),
    records: state.records.map((record) => ({
      ...record,
      owner: bindLegacyReplayOwner(record.owner, configurable),
    })),
  };
}

/** The only host-to-runtime entry point for checkpoint-owned tool replay state. */
export function restoreToolReplayConfig(
  configurable: Record<string, unknown>,
  interruptId: string | undefined,
  payload: unknown
): void {
  delete configurable[TOOL_BATCH_REPLAY_KEY];
  delete configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
  delete configurable[TOOL_PENDING_APPROVAL_KEY];
  const state = bindLegacyReplayState(
    getToolBatchReplayState(payload),
    configurable
  );
  const publicPayload = getPublicToolInterruptPayload(payload);
  const review = createToolApprovalReviewEvidence(
    interruptId,
    publicPayload,
    state?.approvalOwner
  );
  if (
    isToolApprovalInterrupt(publicPayload) &&
    (review == null || (state != null && state.approvalOwner == null))
  ) {
    throw new Error('Invalid tool approval checkpoint');
  }
  if (state != null) {
    configurable[TOOL_BATCH_REPLAY_KEY] = {
      ...state,
      interruptId,
      questionCallId: isAskUserQuestionInterrupt(publicPayload)
        ? publicPayload.tool_call_id
        : undefined,
    };
  }
  if (review != null) {
    configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY] = review;
    configurable[TOOL_PENDING_APPROVAL_KEY] = {
      ...review,
      value: payload,
    } satisfies CheckpointPendingApproval;
  }
}

/** Several child proposals can carry the same parent's checkpointed batch. */
function mergeParentReplayConfig(
  left: ToolReplayConfig,
  right: ToolReplayConfig
): ToolReplayConfig {
  const leftState = left[TOOL_BATCH_REPLAY_KEY];
  const rightState = right[TOOL_BATCH_REPLAY_KEY];
  const records = new Map<string, ToolBatchReplayRecord>();
  for (const record of [
    ...(leftState?.records ?? []),
    ...(rightState?.records ?? []),
  ]) {
    const key = JSON.stringify([record.owner, record.batch]);
    const previous = records.get(key);
    if (
      previous != null &&
      stableStringify(previous) !== stableStringify(record)
    ) {
      throw new Error('Conflicting parent tool replay checkpoint records');
    }
    records.set(key, record);
  }
  const manifest = left[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY];
  const other = right[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY];
  const executions = new Map<
    string,
    SubagentResumeManifest['executions'][number]
  >();
  for (const execution of [
    ...(manifest?.executions ?? []),
    ...(other?.executions ?? []),
  ]) {
    const key = JSON.stringify([
      execution.parentToolCallId,
      execution.childRunId,
    ]);
    const previous = executions.get(key);
    if (
      previous != null &&
      stableStringify(previous) !== stableStringify(execution)
    ) {
      throw new Error('Conflicting parent subagent checkpoint manifests');
    }
    executions.set(key, execution);
  }
  const review =
    left[TOOL_APPROVAL_REVIEW_CONFIG_KEY] ??
    right[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
  return {
    [TOOL_APPROVAL_REVIEW_CONFIG_KEY]: review,
    [TOOL_BATCH_REPLAY_KEY]: {
      ...(leftState ?? rightState),
      version: 1,
      records: [...records.values()],
      approvalOwner: review?.owner,
      interruptId:
        review?.interruptId ??
        leftState?.interruptId ??
        rightState?.interruptId,
    },
    [SUBAGENT_RESUME_MANIFEST_CONFIG_KEY]:
      executions.size === 0
        ? undefined
        : { version: 1, executions: [...executions.values()] },
  };
}

/** Restore each checkpointed interrupt without sharing member authorization. */
export function restoreToolReplayConfigs(
  configurable: NonNullable<RunnableConfig['configurable']>,
  interrupts: readonly Interrupt[],
  sourceScope: string,
  destinationScope: string,
  destinationThreadId: string,
  resumedInterruptIds: ReadonlySet<string>
): void {
  delete configurable[TOOL_REPLAY_CONFIGS_KEY];
  delete configurable[TOOL_PENDING_APPROVAL_KEY];
  const configs = new Map<string, ToolReplayConfig>();
  const parents = new Map<string, ToolReplayConfig>();
  let first: ToolReplayConfig | undefined;
  for (const pending of interrupts) {
    const restored: ToolReplayConfig &
      NonNullable<RunnableConfig['configurable']> = {
        user_id: configurable.user_id,
        thread_id: configurable.thread_id,
      };
    restoreToolReplayConfig(restored, pending.id, pending.value);
    rebindToolBatchReplayScope(
      restored,
      sourceScope,
      destinationScope,
      destinationThreadId
    );
    const replay = restored[TOOL_BATCH_REPLAY_KEY];
    const review = restored[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
    const resumed = pending.id != null && resumedInterruptIds.has(pending.id);
    const payload = stripRunStepResumeState(pending.value);
    const manifest =
      requireValidSubagentResumeManifest(payload) ??
      requireValidSubagentResumeManifest(stripToolBatchReplayState(payload));
    const evidence: ToolReplayConfig = {
      [TOOL_PENDING_APPROVAL_KEY]: getCheckpointPendingApproval({
        configurable: restored,
      }),
      [SUBAGENT_RESUME_MANIFEST_CONFIG_KEY]: manifest,
      [TOOL_BATCH_REPLAY_KEY]:
        resumed || replay == null
          ? replay
          : { ...replay, approvalOwner: undefined },
      [TOOL_APPROVAL_REVIEW_CONFIG_KEY]: resumed ? review : undefined,
    };
    if (resumed) first ??= evidence;
    const childScopes = new Set<string>();
    const executions = [...(manifest?.executions ?? [])];
    while (executions.length > 0) {
      const execution = executions.pop()!;
      if (execution.descendant == null) {
        childScopes.add(execution.approvalExecutionScope);
      } else executions.push(...execution.descendant.executions);
    }
    const memberRecords =
      manifest == null
        ? (replay?.records ?? [])
        : (replay?.records ?? []).filter((record) => {
          const identity: unknown = JSON.parse(record.owner);
          return Array.isArray(identity) && childScopes.has(identity[0]);
        });
    const owner = review?.owner ?? replay?.approvalOwner;
    if (owner == null && memberRecords.length === 0)
      configs.set('', {
        [TOOL_PENDING_APPROVAL_KEY]: undefined,
        [SUBAGENT_RESUME_MANIFEST_CONFIG_KEY]: undefined,
        [TOOL_BATCH_REPLAY_KEY]: undefined,
        [TOOL_APPROVAL_REVIEW_CONFIG_KEY]: undefined,
      });
    const owners =
      owner == null
        ? new Set(memberRecords.map((record) => record.owner))
        : new Set([owner]);
    for (const owner of owners) {
      if (configs.has(owner)) {
        throw new Error('Ambiguous tool replay checkpoint owner');
      }
      configs.set(owner, evidence);
    }
    if (manifest != null) {
      for (const record of replay?.records ?? []) {
        if (owners.has(record.owner)) continue;
        const previous = parents.get(record.owner);
        parents.set(
          record.owner,
          previous == null
            ? evidence
            : mergeParentReplayConfig(previous, evidence)
        );
      }
    }
  }
  for (const [owner, evidence] of parents) {
    if (!configs.has(owner)) configs.set(owner, evidence);
  }
  delete configurable[TOOL_BATCH_REPLAY_KEY];
  delete configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
  Object.assign(configurable, first);
  if (
    first != null &&
    first[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY] === undefined
  ) {
    delete configurable[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY];
  }
  if (configs.size > 1) configurable[TOOL_REPLAY_CONFIGS_KEY] = configs;
}

export function matchesToolReplayBatch(
  saved: string,
  current: string | undefined,
  messageId?: string
): boolean {
  if (saved === current) return true;
  if (messageId == null || messageId === '') return false;
  const identity: unknown = JSON.parse(saved);
  return Array.isArray(identity) && identity[1] === messageId;
}

/** Select a member's evidence before the unchanged owner/proposal safeguards. */
export function getToolReplayConfig(
  config: RunnableConfig,
  owner: string,
  batch?: string,
  messageId?: string
): RunnableConfig {
  const candidate = config.configurable?.[TOOL_REPLAY_CONFIGS_KEY];
  if (!(candidate instanceof Map)) return config;
  const configs = candidate as ReadonlyMap<string, ToolReplayConfig>;
  let evidence = configs.get(owner);
  if (evidence == null && configs.has('')) {
    const identity: unknown = JSON.parse(owner);
    if (Array.isArray(identity)) {
      const execution = JSON.stringify(
        identity.map((part, index) => (index === 2 ? '' : part))
      );
      for (const key of configs.keys()) {
        if (key === '') continue;
        const sibling: unknown = JSON.parse(key);
        if (
          Array.isArray(sibling) &&
          execution ===
            JSON.stringify(
              sibling.map((part, index) => (index === 2 ? '' : part))
            )
        ) {
          evidence = configs.get('');
          break;
        }
      }
    }
    if (evidence == null)
      throw new Error('Tool replay execution identity changed before resume');
  }
  if (evidence == null) {
    let hasApproval = false;
    let hasCheckpointBatch = false;
    for (const pending of configs.values()) {
      const replay = pending[TOOL_BATCH_REPLAY_KEY];
      hasApproval ||=
        pending[TOOL_PENDING_APPROVAL_KEY] != null ||
        pending[TOOL_APPROVAL_REVIEW_CONFIG_KEY] != null ||
        replay?.approvalOwner != null;
      hasCheckpointBatch ||=
        batch != null &&
        replay?.records.some((record) =>
          matchesToolReplayBatch(record.batch, batch, messageId)
        ) === true;
    }
    if (
      hasApproval &&
      (hasCheckpointBatch ||
        getToolReplayResumeStatus(config, undefined, false) !== 'stale')
    ) {
      throw new Error(
        'Tool approval execution owner changed before resume — failing closed'
      );
    }
  }
  const configurable: NonNullable<RunnableConfig['configurable']> = {
    ...config.configurable,
  };
  delete configurable[TOOL_REPLAY_CONFIGS_KEY];
  delete configurable[TOOL_PENDING_APPROVAL_KEY];
  delete configurable[TOOL_BATCH_REPLAY_KEY];
  delete configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
  delete configurable[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY];
  Object.assign(configurable, evidence);
  if (configurable[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY] === undefined) {
    delete configurable[SUBAGENT_RESUME_MANIFEST_CONFIG_KEY];
  }
  return { ...config, configurable };
}

/**
 * Resume maps identify the checkpointed interrupt, while the task scratchpad
 * identifies the node that can consume it. Config survives into later graph
 * steps, so the presence of replay evidence alone does not imply a resume.
 * A parent replaying a checkpointed child has no local resume value.
 */
export function getToolReplayResumeStatus(
  config: RunnableConfig,
  interruptId: string | undefined,
  isChildReplay: boolean
): ToolReplayResumeStatus {
  const resumeMap: unknown = config.configurable?.__pregel_resume_map;
  const scratchpad: unknown = config.configurable?.__pregel_scratchpad;
  if (!isRecord(scratchpad) || !Array.isArray(scratchpad.resume)) {
    return 'unverifiable';
  }
  /**
   * LangGraph supports both an interrupt-id resume map and a task-local
   * `nullResume` value. The latter is already scoped to the checkpoint task,
   * so it remains a supported, verifiable resume without a map entry.
   */
  if (scratchpad.nullResume !== undefined) {
    return 'active';
  }
  const hasResume = scratchpad.resume.length > 0;
  if (!isRecord(resumeMap)) {
    return hasResume ? 'unverifiable' : 'stale';
  }
  if (interruptId == null) {
    /** Legacy direct graph callers do not restore the ID into replay state. */
    if (!hasResume) return 'stale';
    return Object.keys(resumeMap).length === 1 ? 'active' : 'unverifiable';
  }
  if (!Object.prototype.hasOwnProperty.call(resumeMap, interruptId)) {
    return hasResume ? 'unverifiable' : 'stale';
  }
  if (isChildReplay) {
    return 'active';
  }
  return hasResume ? 'active' : 'stale';
}

export function getToolBatchReplayOwner(
  config: RunnableConfig,
  agentId: string
): string {
  return JSON.stringify([
    getToolBatchReplayScope(config),
    config.configurable?.[TOOL_APPROVAL_EXECUTION_SCOPE_CONFIG_KEY] == null
      ? (config.configurable?.checkpoint_ns ?? '')
      : '',
    agentId,
    typeof config.configurable?.user_id === 'string'
      ? config.configurable.user_id
      : '',
    typeof config.configurable?.thread_id === 'string'
      ? config.configurable.thread_id
      : '',
  ]);
}

/** Remove stale authorization while retaining only settled results for this batch. */
export function clearStaleToolApprovalConfig(
  configurable: Record<string, unknown>,
  owner: string,
  batch: string | undefined
): void {
  delete configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY];
  delete configurable[TOOL_PENDING_APPROVAL_KEY];
  delete configurable[TOOL_REPLAY_CONFIGS_KEY];
  const state = getToolBatchReplayState(configurable);
  const records =
    batch == null
      ? []
      : (state?.records.filter(
        (record) => record.owner === owner && record.batch === batch
      ) ?? []);
  if (state == null || records.length === 0) {
    delete configurable[TOOL_BATCH_REPLAY_KEY];
    return;
  }
  configurable[TOOL_BATCH_REPLAY_KEY] = {
    version: 1,
    records,
    wrappedPayload: state.wrappedPayload,
  } satisfies ToolBatchReplayState;
}

export function getToolBatchReplayScope(
  config: RunnableConfig
): string | undefined {
  const scope =
    config.configurable?.[TOOL_APPROVAL_EXECUTION_SCOPE_CONFIG_KEY] ??
    config.configurable?.thread_id;
  return typeof scope === 'string' && scope.length > 0 ? scope : undefined;
}

/** Foreign replay evidence may only transit a checkpoint-proven child path. */
export function isChildToolReplayOwner(
  config: RunnableConfig,
  owner: string,
  trustedParentCallIds: ReadonlySet<string>
): boolean {
  const manifest = requireValidSubagentResumeManifest(config.configurable);
  if (manifest == null || trustedParentCallIds.size === 0) return false;
  const identity: unknown = JSON.parse(owner);
  if (
    !Array.isArray(identity) ||
    (identity.length !== 3 && identity.length !== 5) ||
    identity[1] !== ''
  )
    return false;
  const pending = manifest.executions.filter((execution) =>
    trustedParentCallIds.has(execution.parentToolCallId)
  );
  while (pending.length > 0) {
    const execution = pending.pop()!;
    if (execution.approvalExecutionScope === identity[0]) return true;
    pending.push(...(execution.descendant?.executions ?? []));
  }
  return false;
}

/** Rebind only the checkpoint-proven source execution when a child fork is created. */
export function rebindToolBatchReplayScope(
  configurable: Record<string, unknown>,
  sourceScope: string,
  destinationScope: string,
  destinationThreadId?: string
): void {
  const rebind = (key: string): string => {
    const parts: unknown = JSON.parse(key);
    if (!Array.isArray(parts) || parts[0] !== sourceScope) {
      return key;
    }
    const rebound = [destinationScope, ...parts.slice(1)];
    if (rebound.length === 5 && destinationThreadId != null) {
      rebound[4] = destinationThreadId;
    }
    return JSON.stringify(rebound);
  };
  const config = { configurable };
  const review = getToolApprovalReviewEvidence(config);
  if (review?.owner != null) {
    configurable[TOOL_APPROVAL_REVIEW_CONFIG_KEY] = {
      ...review,
      owner: rebind(review.owner),
    };
  }
  const pending = getCheckpointPendingApproval(config);
  if (pending?.owner != null) {
    configurable[TOOL_PENDING_APPROVAL_KEY] = {
      ...pending,
      owner: rebind(pending.owner),
      value: rebindToolBatchReplayPayload(
        pending.value,
        sourceScope,
        destinationScope,
        destinationThreadId
      ),
    };
  }
  const state = getToolBatchReplayState(configurable);
  if (state != null) {
    configurable[TOOL_BATCH_REPLAY_KEY] = {
      ...state,
      approvalOwner:
        state.approvalOwner == null ? undefined : rebind(state.approvalOwner),
      records: state.records.map((record) => ({
        ...record,
        owner: rebind(record.owner),
        batch: rebind(record.batch),
      })),
    };
  }
}

/** A fork may be paused again before it consumes its pending interrupt. */
export function rebindToolBatchReplayPayload(
  payload: unknown,
  sourceScope: string,
  destinationScope: string,
  destinationThreadId?: string
): unknown {
  const state = getToolBatchReplayState(payload);
  const value = stripRunStepResumeState(payload);
  if (state == null || !isRecord(value)) {
    return payload;
  }
  const configurable = { [TOOL_BATCH_REPLAY_KEY]: state };
  rebindToolBatchReplayScope(
    configurable,
    sourceScope,
    destinationScope,
    destinationThreadId
  );
  const rebound = {
    ...value,
    [TOOL_BATCH_REPLAY_KEY]: configurable[TOOL_BATCH_REPLAY_KEY],
  };
  const runStepState = getRunStepResumeState(payload);
  return runStepState == null
    ? rebound
    : attachRunStepResumeState(rebound, runStepState);
}

export function getToolBatchReplayState(
  payload: unknown
): ToolBatchReplayState | undefined {
  const value = stripRunStepResumeState(payload);
  if (
    value == null ||
    typeof value !== 'object' ||
    !(TOOL_BATCH_REPLAY_KEY in value)
  ) {
    return undefined;
  }
  const candidate: unknown = value[TOOL_BATCH_REPLAY_KEY];
  if (candidate === undefined) {
    return undefined;
  }
  const state = candidate as Partial<ToolBatchReplayState> | null;
  if (
    state?.version !== 1 ||
    (state.wrappedPayload != null &&
      typeof state.wrappedPayload !== 'boolean') ||
    (state.approvalOwner != null && typeof state.approvalOwner !== 'string') ||
    (state.interruptId != null && typeof state.interruptId !== 'string') ||
    !Array.isArray(state.records) ||
    state.records.some((value: unknown) => {
      if (value == null || typeof value !== 'object') {
        return true;
      }
      const record = value as Partial<ToolBatchReplayRecord>;
      return (
        typeof record.owner !== 'string' ||
        typeof record.batch !== 'string' ||
        typeof record.encoding !== 'string' ||
        typeof record.data !== 'string' ||
        (record.direct != null &&
          (!Number.isSafeInteger(record.direct.consumed) ||
            record.direct.consumed < 0 ||
            (record.direct.next != null &&
              (!Number.isSafeInteger(record.direct.next) ||
                record.direct.next < record.direct.consumed)) ||
            (record.direct.deferred != null &&
              (!Array.isArray(record.direct.deferred) ||
                !record.direct.deferred.every(
                  (key) => typeof key === 'string'
                ))) ||
            (record.direct.call != null &&
              typeof record.direct.call !== 'string'))) ||
        (record.turnState != null &&
          !isToolNodeResumeState(record.turnState)) ||
        (record.referenceState != null &&
          !isToolOutputReferenceState(record.referenceState))
      );
    })
  ) {
    throw new Error('Invalid tool batch replay checkpoint');
  }
  return structuredClone(state as ToolBatchReplayState);
}

export function stripToolBatchReplayState(payload: unknown): unknown {
  if (
    payload == null ||
    typeof payload !== 'object' ||
    !(TOOL_BATCH_REPLAY_KEY in payload)
  ) {
    return payload;
  }
  const state = getToolBatchReplayState(payload);
  const { [TOOL_BATCH_REPLAY_KEY]: _state, ...publicPayload } = payload;
  if (
    state?.wrappedPayload === true &&
    TOOL_BATCH_PAYLOAD_KEY in publicPayload
  ) {
    return publicPayload[TOOL_BATCH_PAYLOAD_KEY];
  }
  return publicPayload;
}

/** Decode outer execution metadata before shape-sensitive child wrappers. */
export function getPublicToolInterruptPayload(payload: unknown): unknown {
  return stripSubagentResumeManifest(
    stripToolBatchReplayState(stripRunStepResumeState(payload))
  );
}

export async function attachToolBatchReplayState(
  payload: unknown,
  owner: string,
  batches: ReadonlyMap<string, ReadonlyMap<string, object>>,
  turnState?: SubagentToolNodeResumeState,
  referenceState?: ToolOutputReferenceState,
  direct?: DirectResume
): Promise<unknown> {
  const publicPayload = stripRunStepResumeState(payload);
  const previous = getToolBatchReplayState(publicPayload);
  const records =
    previous?.records.filter((record) => record.owner !== owner) ?? [];
  for (const [batch, results] of batches) {
    const [encoding, bytes] = await serializer.dumpsTyped([...results]);
    records.push({
      owner,
      batch,
      encoding,
      data: Buffer.from(bytes).toString('base64'),
      ...(direct == null ? {} : { direct }),
      ...(turnState == null ? {} : { turnState }),
      ...(referenceState == null ? {} : { referenceState }),
    });
  }
  const approvalOwner =
    previous?.approvalOwner ??
    (isToolApprovalInterrupt(publicPayload) ? owner : undefined);
  if (records.length === 0 && approvalOwner == null) {
    return payload;
  }
  const inline =
    isRecord(publicPayload) &&
    Object.getPrototypeOf(publicPayload) === Object.prototype;
  const result = {
    ...(inline
      ? publicPayload
      : {
        [TOOL_BATCH_WRAPPER_KEY]: 1,
        [TOOL_BATCH_PAYLOAD_KEY]: publicPayload,
      }),
    [TOOL_BATCH_REPLAY_KEY]: {
      version: 1,
      approvalOwner,
      records,
      wrappedPayload: previous?.wrappedPayload ?? !inline,
    } satisfies ToolBatchReplayState,
  };
  const runStepState = getRunStepResumeState(payload);
  return runStepState == null
    ? result
    : attachRunStepResumeState(result, runStepState);
}

export async function restoreToolBatchReplayState(
  config: RunnableConfig,
  owner: string
): Promise<
  Array<{
    batch: string;
    results: Array<[string, SettledToolBatchResult]>;
    pause?: ToolInputPause;
    direct?: DirectResume;
    turnState?: SubagentToolNodeResumeState;
    referenceState?: ToolOutputReferenceState;
  }>
> {
  const state = getToolBatchReplayState(config.configurable);
  if (state == null) {
    return [];
  }
  return Promise.all(
    state.records
      .filter((record) => record.owner === owner)
      .map(async (record) => {
        const values: unknown = await serializer.loadsTyped(
          record.encoding,
          Buffer.from(record.data, 'base64')
        );
        if (!Array.isArray(values)) {
          throw new Error('Invalid settled tool batch results');
        }
        const paused = values.findIndex(
          (entry: unknown) =>
            Array.isArray(entry) && entry[0] === TOOL_INPUT_PAUSE_KEY
        );
        const pause: unknown =
          paused < 0 ? undefined : values.splice(paused, 1)[0][1];
        if (paused >= 0 && !isToolInputPause(pause)) {
          throw new Error('Invalid tool input pause');
        }
        const seen = new Set<string>();
        const results = values.map(
          (entry: unknown): [string, SettledToolBatchResult] => {
            if (
              !Array.isArray(entry) ||
              entry.length !== 2 ||
              typeof entry[0] !== 'string' ||
              seen.has(entry[0])
            ) {
              throw new Error('Invalid settled tool batch results');
            }
            const result = entry[1] as Partial<SettledToolBatchResult> | null;
            const codeSessionBaseline: unknown = (
              result as { codeSessionBaseline?: unknown } | null
            )?.codeSessionBaseline;
            const baselineNames = Array.isArray(codeSessionBaseline)
              ? codeSessionBaseline.map((pair) =>
                Array.isArray(pair) ? pair[0] : undefined
              )
              : [];
            if (
              result == null ||
              (!isBaseMessage(result.output) &&
                !isSavedCommand(result.output)) ||
              !Array.isArray(result.additionalContexts) ||
              result.additionalContexts.some(
                (context) => typeof context !== 'string'
              ) ||
              (result.completionHandled != null &&
                typeof result.completionHandled !== 'boolean') ||
              (result.referenceContent != null &&
                typeof result.referenceContent !== 'string') ||
              (result.batchEntry != null && !isRecord(result.batchEntry)) ||
              (result.turn != null &&
                (!Number.isSafeInteger(result.turn) || result.turn < 0)) ||
              !isRecord(result.proposal) ||
              typeof result.proposal.name !== 'string' ||
              result.proposal.name.length === 0 ||
              !isRecord(result.proposal.args) ||
              (result.resolvedArgs != null && !isRecord(result.resolvedArgs)) ||
              (codeSessionBaseline != null &&
                (!Array.isArray(codeSessionBaseline) ||
                  codeSessionBaseline.some(
                    (pair) =>
                      !Array.isArray(pair) ||
                      pair.length !== 2 ||
                      typeof pair[0] !== 'string' ||
                      pair[0].length === 0 ||
                      typeof pair[1] !== 'string' ||
                      pair[1].length === 0
                  ) ||
                  new Set(baselineNames).size !== baselineNames.length))
            ) {
              throw new Error('Invalid settled tool batch results');
            }
            seen.add(entry[0]);
            const output = isSavedCommand(result.output)
              ? new Command({
                update: result.output.update,
                goto: result.output.goto,
                graph: result.output.graph,
                resume: result.output.resume,
              })
              : result.output;
            return [
              entry[0],
              {
                ...result,
                proposal: result.proposal,
                output,
                additionalContexts: result.additionalContexts,
              },
            ];
          }
        );
        return {
          batch: record.batch,
          direct: record.direct,
          results,
          pause: isToolInputPause(pause) ? pause : undefined,
          turnState: record.turnState,
          referenceState: record.referenceState,
        };
      })
  );
}
