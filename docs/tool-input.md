# Tools that ask for input

A tool the host runs may need an answer from a person before it can finish. The
host says so on an **error** result:

```ts
batch.resolve([
  {
    toolCallId: call.id,
    status: 'error',
    content: '',
    errorKind: 'environment',
    errorMessage: 'The calendar asked a question and nobody can answer here.',
    inputRequired: {
      request: { message: 'Which calendar?', schema },
      state: 'opaque value of the host',
    },
  },
]);
```

Where the run can pause, it raises one `tool_input` interrupt for all waiting
calls of the batch. The host resumes with one answer per call:

```ts
const payload = run.getInterrupt()?.payload;
if (isToolInputInterrupt(payload)) {
  await run.resume(
    { type: 'tool_input', id: payload.id, answers: { [toolCallId]: answer } },
    config
  );
}
```

The waiting calls then reach `ON_TOOL_EXECUTE` again, with the arguments they
were first sent with and `inputResponse: { answer, state, round }`.

- **Where a run cannot pause.** Then the result is what it says: an error, and
  the model reads `errorMessage`. This is so without `humanInTheLoop.enabled`, in
  background children, without a stable `thread_id`, for tools called from code,
  for a call sent to the node on its own (`Send`), for tools selected by
  `toolResultProtection`, whose questions are not inspected, and in versions that
  do not know `inputRequired`. So `errorMessage` must say that nobody could answer.
- **Finished calls** of the same batch are saved with the pause, with their
  hooks' context. They are not run again and are reported as completed once.
  `PostToolBatch` fires once, for the whole batch, when nothing waits any more.
- **Asking again.** The answered call may return `inputRequired` once more. After
  `humanInTheLoop.maxToolInputRounds` answers (default 5) it fails instead, and
  the model is told that it did not finish.
- **`request` and `state`.** `request` is published with the pause. `state` stays
  in the checkpoint and is not part of `getInterrupt()`. If the host returned
  none, `inputResponse` has none.
- **Answers.** A declined question is an answer; the host decides what the tool
  gets to see. A call without an answer fails and is not sent. A resume value
  with another `id` answers nothing: the run pauses again.
- **Rules.** `PreToolUse` hooks judge the call again before it is sent again. A
  denial wins. A rewrite must lead to the same arguments, since the tool asked
  about one exact call. An approval a person gave for these arguments still
  holds; if a hook wants one that nobody gave, the call is blocked. The
  `PermissionDenied` hooks then get the `state` of the question as `inputState`,
  so the host can end what it kept open.
- **Side effects.** A tool that asks has ended its first call. The host sends it a
  second time only with the answer, and must use `state` or the protocol of the
  tool to continue the same work. The limits of
  [approval replay](./tool-approval-replay.md) apply: a process that dies between
  an effect and its checkpoint leaves the outcome open. Do not resume such a
  pause with an older version of this package; it refuses the saved record.
