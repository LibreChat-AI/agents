import { randomUUID } from 'node:crypto';
import type {
  RuntimeJournal,
  RuntimeJournalLease,
  RuntimeJournalState,
  RuntimeJournalResult,
  RuntimeJournalFailure,
  RuntimeJournalSession,
} from './journal';
import { createRuntimeRecovery } from './server';

const identity = {
  runtimeId: 'recovery-test',
  agentId: 'agent',
  userId: 'user',
  tenantId: 'tenant',
  runId: 'run',
  conversationId: 'thread',
};
const limits = {
  maxDisconnectMs: 5000,
  maxFrameBytes: 10000,
  maxBufferedBytes: 20000,
};

interface Entry {
  scope: string;
  started: boolean;
  frames: string[];
  acknowledged: number;
  state: RuntimeJournalState;
  lease: RuntimeJournalLease;
}
const ok = <T>(value: T): RuntimeJournalResult<T> => ({ ok: true, value });
const fail = (code: RuntimeJournalFailure): RuntimeJournalResult<never> => ({
  ok: false,
  error: { code },
});

/** Follows the journal contract in process memory, so two recoveries can share one store. */
function memoryJournal(): RuntimeJournal & {
  expire(sessionId: string): void;
  loseOwner(sessionId: string): void;
} {
  const entries = new Map<string, Entry>();
  const abandoned = new Set<string>();
  const use = <T>(
    session: RuntimeJournalSession,
    lease: RuntimeJournalLease | undefined,
    action: (entry: Entry) => RuntimeJournalResult<T>
  ): RuntimeJournalResult<T> => {
    const entry = entries.get(session.sessionId);
    if (!entry) return fail('missing');
    if (entry.scope !== session.scope) return fail('scope_mismatch');
    if (
      lease &&
      (lease.owner !== entry.lease.owner || lease.epoch !== entry.lease.epoch)
    )
      return fail('fenced');
    return action(entry);
  };
  return {
    leaseMs: 3000,
    maxBatchFrames: 10,
    expire: (sessionId): void => void entries.delete(sessionId),
    loseOwner: (sessionId): void => void abandoned.add(sessionId),
    purge: async (session) =>
      use(session, undefined, () => {
        entries.delete(session.sessionId);
        return ok(null);
      }),
    create: async (session, owner) => {
      if (entries.has(session.sessionId)) return fail('already_exists');
      const lease = { owner, epoch: 1 };
      entries.set(session.sessionId, {
        scope: session.scope,
        started: false,
        frames: [],
        acknowledged: 0,
        state: 'open',
        lease,
      });
      return ok(lease);
    },
    claim: async (session, owner) =>
      use(session, undefined, (entry) => {
        if (entry.state !== 'open') return fail('closed');
        if (!abandoned.delete(session.sessionId)) return fail('fenced');
        entry.lease = { owner, epoch: entry.lease.epoch + 1 };
        return ok({ ...entry.lease, started: entry.started });
      }),
    renew: async (session, lease) => use(session, lease, () => ok(null)),
    markStarted: async (session, lease) =>
      use(session, lease, (entry) => {
        const first = !entry.started;
        entry.started = true;
        return ok({ first });
      }),
    append: async (session, lease, _batchId, payloads, terminal) =>
      use(session, lease, (entry) => {
        if (entry.state !== 'open') return fail('closed');
        const first = entry.frames.length + 1;
        entry.frames.push(...payloads);
        entry.state = terminal ?? entry.state;
        return ok({ first, last: entry.frames.length });
      }),
    acknowledge: async (session, lease, sequence) =>
      use(session, lease, (entry) => {
        entry.acknowledged = Math.max(entry.acknowledged, sequence);
        return ok({ acknowledged: entry.acknowledged });
      }),
    read: async (session, after, limit) =>
      use(session, undefined, (entry) =>
        ok({
          state: entry.state,
          started: entry.started,
          head: entry.frames.length,
          acknowledged: entry.acknowledged,
          frames: entry.frames
            .slice(after, after + limit)
            .map((payload, index) => ({
              sequence: after + index + 1,
              payload,
            })),
        })
      ),
    finish: async (session, lease, state) =>
      use(session, lease, (entry) => {
        entry.state = state;
        return ok(null);
      }),
  };
}

it('binds reattachment to caller, agent, thread and generation and never recreates an expired session', async () => {
  const journal = memoryJournal();
  const recovery = createRuntimeRecovery({ ...limits, journal });
  const claim = {
    sessionId: randomUUID(),
    after: 0,
    resume: false,
    generation: 'generation',
  };
  try {
    const session = await recovery.prepare(identity, 'thread', claim);
    for (const other of [
      { ...identity, userId: 'other' },
      { ...identity, agentId: 'other' },
      { ...identity, tenantId: 'other' },
    ])
      await expect(
        recovery.prepare(other, 'thread', { ...claim, resume: true })
      ).rejects.toThrow('identity mismatch');
    await expect(recovery.prepare(identity, 'other', claim)).rejects.toThrow(
      'identity mismatch'
    );
    await expect(
      recovery.prepare(identity, 'thread', { ...claim, generation: 'other' })
    ).rejects.toThrow('identity mismatch');
    session.dispose();
    journal.expire(claim.sessionId);
    await expect(
      recovery.prepare(identity, 'thread', { ...claim, resume: true })
    ).rejects.toThrow('unavailable');
  } finally {
    recovery.close();
  }
});

it('fails a started execution after owner loss instead of invoking its factory again', async () => {
  const journal = memoryJournal();
  const claim = { sessionId: randomUUID(), after: 0, resume: false };
  const previous = createRuntimeRecovery({ ...limits, journal });
  const session = await previous.prepare(identity, 'thread', claim);
  expect(session.needsEngine).toBe(true);
  await session.begin();
  previous.close();
  journal.loseOwner(claim.sessionId);
  const next = createRuntimeRecovery({ ...limits, journal });
  try {
    const restored = await next.prepare(identity, 'thread', {
      ...claim,
      resume: true,
    });
    expect(restored.needsEngine).toBe(false);
    await expect(restored.begin()).rejects.toThrow('already started');
  } finally {
    next.close();
  }
});

it('serializes terminal replay admission and cannot evict a replacement session', async () => {
  const recovery = createRuntimeRecovery({
    ...limits,
    journal: memoryJournal(),
    ownerId: 'worker-a',
  });
  const claim = { sessionId: randomUUID(), after: 0, resume: false };
  const replay = { ...claim, resume: true };
  try {
    const first = await recovery.prepare(identity, 'thread', claim);
    await first.begin();
    await first.complete('completed');
    first.dispose();
    const [a, b] = await Promise.all([
      recovery.prepare(identity, 'thread', replay),
      recovery.prepare(identity, 'thread', replay),
    ]);
    expect(a).toBe(b);
    await expect(
      recovery.prepare({ ...identity, userId: 'foreign' }, 'thread', claim)
    ).rejects.toThrow('identity');
    await expect(
      recovery.prepare(identity, 'thread', { ...claim, ownerId: 'worker-b' })
    ).rejects.toThrow('owner');
    a.dispose();
    const replacement = await recovery.prepare(identity, 'thread', replay);
    a.dispose();
    expect(await recovery.prepare(identity, 'thread', claim)).toBe(replacement);
    recovery.close();
    await expect(recovery.prepare(identity, 'thread', claim)).rejects.toThrow(
      'closed'
    );
  } finally {
    recovery.close();
  }
});

it('does not publish a session admitted concurrently with shutdown', async () => {
  const journal = memoryJournal();
  let release!: () => void;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const read = journal.read.bind(journal);
  journal.read = async (...args): ReturnType<RuntimeJournal['read']> => {
    await held;
    return read(...args);
  };
  const recovery = createRuntimeRecovery({ ...limits, journal });
  const admission = recovery.prepare(identity, 'thread', {
    sessionId: randomUUID(),
    after: 0,
    resume: false,
  });
  recovery.close();
  release();
  await expect(admission).rejects.toThrow('closed');
});
