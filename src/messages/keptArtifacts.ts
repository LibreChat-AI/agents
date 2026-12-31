import {
  AIMessage,
  BaseMessage,
  ToolMessage,
  AIMessageChunk,
} from '@langchain/core/messages';
import type * as t from '@/types';
import {
  cloneToolMessageWithContent,
  getToolContentCharLength,
} from '@/utils/toolContent';
import { isImageContentBlock } from './vision';

/** What a request shows of one kept artifact. */
export interface KeptArtifact {
  view: 'full' | 'preview' | 'gone';
  /** Whether a model step has already been sent this artifact. */
  seen: boolean;
  /** Whether the host supplied something smaller to show in its place. */
  hasPreview: boolean;
}

/** The decision for every kept artifact, by {@link getKeptArtifactKey}, oldest first. */
export type KeptArtifacts = ReadonlyMap<string, KeptArtifact>;

type ArtifactContent = string | t.MessageContentComplex[];

interface ArtifactFields {
  content?: ArtifactContent;
  keep?: t.ArtifactKeep;
}

interface WindowEntry {
  images: number;
  chars: number;
  artifact: KeptArtifact;
}

/** Clones of a message keep both ids, so a pruned copy finds the decision made for the original. */
export function getKeptArtifactKey(message: ToolMessage): string {
  return `${message.id ?? ''}:${message.tool_call_id}`;
}

function getArtifactFields(message: ToolMessage): ArtifactFields | undefined {
  const artifact = message.artifact as ArtifactFields | null | undefined;
  return artifact != null && typeof artifact === 'object'
    ? artifact
    : undefined;
}

/** What the artifact contributes to a request in the given view. */
export function getArtifactViewContent(
  message: ToolMessage,
  view: KeptArtifact['view']
): ArtifactContent | undefined {
  const artifact = getArtifactFields(message);
  const content =
    view === 'preview' ? artifact?.keep?.preview : artifact?.content;
  return view === 'gone' || content == null || content.length === 0
    ? undefined
    : content;
}

function measure(content: ArtifactContent): { images: number; chars: number } {
  const images =
    typeof content === 'string'
      ? 0
      : content.filter(isImageContentBlock).length;
  return { images, chars: getToolContentCharLength(content) };
}

function getViewAfter({ hasPreview }: KeptArtifact): KeptArtifact['view'] {
  return hasPreview ? 'preview' : 'gone';
}

/** The decisions with the oldest previews gone that exceed the limit. */
function limitPreviews(
  kept: Map<string, KeptArtifact>,
  limits: t.KeepArtifactsConfig
): KeptArtifacts {
  let surplus = -Math.max(0, Math.floor(limits.previews));
  for (const { view } of kept.values()) {
    surplus += view === 'preview' ? 1 : 0;
  }
  for (const [key, artifact] of kept) {
    if (surplus <= 0) {
      break;
    }
    if (artifact.view === 'preview') {
      kept.set(key, { ...artifact, view: 'gone' });
      surplus -= 1;
    }
  }
  return kept;
}

/**
 * Decides which kept artifacts a request shows in full, which only by their
 * preview, and which not at all. The same decision serves the request and a
 * host that trims a stored state, so both agree.
 *
 * The messages are replayed step by step, as the requests were sent. An
 * artifact no model step has seen stays in full whatever its size. When the
 * others exceed a limit, the oldest `dropAtOnce` leave together: every
 * departure rewrites the cached prefix from that point on, so they are rare.
 * A state already trimmed by this rule gives the same answer again.
 */
export function resolveKeptArtifacts(
  messages: readonly BaseMessage[],
  limits: t.KeepArtifactsConfig
): KeptArtifacts {
  const kept = new Map<string, KeptArtifact>();
  const window: WindowEntry[] = [];
  const dropAtOnce = Math.max(1, Math.floor(limits.dropAtOnce));
  let images = 0;
  let chars = 0;

  const settle = (): void => {
    while (
      (images > limits.images || chars > limits.chars) &&
      window.length > 0 &&
      window[0].artifact.seen
    ) {
      const seen = window.findIndex((entry) => !entry.artifact.seen);
      const leaving = Math.min(dropAtOnce, seen === -1 ? window.length : seen);
      for (const entry of window.splice(0, leaving)) {
        images -= entry.images;
        chars -= entry.chars;
        entry.artifact.view = getViewAfter(entry.artifact);
      }
    }
  };

  for (const message of messages) {
    if (message instanceof AIMessage || message instanceof AIMessageChunk) {
      settle();
      for (let i = window.length - 1; i >= 0; i--) {
        if (window[i].artifact.seen) {
          break;
        }
        window[i].artifact.seen = true;
      }
      continue;
    }
    if (
      !(message instanceof ToolMessage) ||
      getArtifactFields(message)?.keep == null
    ) {
      continue;
    }
    const content = getArtifactViewContent(message, 'full');
    const artifact: KeptArtifact = {
      view: 'full',
      seen: content == null,
      hasPreview: getArtifactViewContent(message, 'preview') != null,
    };
    kept.set(getKeptArtifactKey(message), artifact);
    if (content == null) {
      artifact.view = getViewAfter(artifact);
      continue;
    }
    const size = measure(content);
    images += size.images;
    chars += size.chars;
    window.push({ ...size, artifact });
  }
  settle();
  return limitPreviews(kept, limits);
}

/**
 * The next smaller decision for a request that does not fit: the oldest
 * `dropAtOnce` artifacts still in full leave. `undefined` once only artifacts
 * of the newest step are left in full.
 */
export function shrinkKeptArtifacts(
  kept: KeptArtifacts,
  limits: t.KeepArtifactsConfig
): KeptArtifacts | undefined {
  let remaining = Math.max(1, Math.floor(limits.dropAtOnce));
  let shrunk: Map<string, KeptArtifact> | undefined;
  for (const [key, artifact] of kept) {
    if (remaining === 0) {
      break;
    }
    if (artifact.view !== 'full' || !artifact.seen) {
      continue;
    }
    shrunk ??= new Map(kept);
    shrunk.set(key, { ...artifact, view: getViewAfter(artifact) });
    remaining -= 1;
  }
  return shrunk && limitPreviews(shrunk, limits);
}

/** Whether a request repeats anything an earlier one already showed. */
export function repeatsArtifacts(kept: KeptArtifacts | undefined): boolean {
  for (const artifact of kept?.values() ?? []) {
    if (artifact.seen && artifact.view !== 'gone') {
      return true;
    }
  }
  return false;
}

/**
 * Removes from messages what no later request would show, for a host that
 * stores the state of a paused run. An artifact that has left keeps its
 * preview only. Returns the same array when nothing changes, and never
 * modifies the messages it is given.
 */
export function dropExpiredArtifacts(
  messages: BaseMessage[],
  limits: t.KeepArtifactsConfig
): BaseMessage[] {
  const kept = resolveKeptArtifacts(messages, limits);
  if (kept.size === 0) {
    return messages;
  }
  let trimmed: BaseMessage[] | undefined;
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    if (!(message instanceof ToolMessage)) {
      continue;
    }
    const artifact = kept.get(getKeptArtifactKey(message));
    const isGone = artifact?.view === 'gone' && artifact.hasPreview;
    if (
      artifact == null ||
      artifact.view === 'full' ||
      (getArtifactViewContent(message, 'full') == null && !isGone)
    ) {
      continue;
    }
    trimmed ??= [...messages];
    trimmed[i] = cloneToolMessageWithContent(message, message.content, {
      ...message.artifact,
      content: [],
      ...(isGone && { keep: {} }),
    });
  }
  return trimmed ?? messages;
}
