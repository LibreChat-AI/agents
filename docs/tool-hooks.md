# Hooks for tool calls

The hooks of a run see every call of its tools, whoever starts the call.

## Calls made by a program

A program can call tools from inside its code. Each of these calls has the same
hooks as a call of the model:

- **`PreToolUse`** judges it before it runs. A denial reaches the program as an
  error. So does `ask`, since nobody can be asked while a program runs.
- **`PermissionDenied`** follows a call that was refused. As for a call of the
  model, it only observes: nothing waits for it, and its answer is not used.
- **`PostToolUse`** follows a result and may replace it with `updatedOutput`,
  which is what the program gets. **`PostToolUseFailure`** follows an error.
- **`additionalContext`** of the other hooks goes to the model together with the
  result of the program, each text once.

`toolUseId` is the id of the call inside the program.

## Calls of a remote worker

With `@librechat/agents/runtime` the agent runs in a worker, and the tools and
hooks of the host stay with the host. The host decides about each call itself:

- It compares a call with what its own `PreToolUse` hooks answered for this id,
  tool and arguments. When they have not judged the call in this form, they do
  so before it runs.
- A denied call never reaches the tool. A hook that fails counts as a denial.
- A call that needs an approval runs only with the person's answer to that call,
  and one answer allows one call. After an edit it runs with the edited arguments.
- When a hook or a person writes a reference such as `{{tool0turn0}}` into the
  arguments, the worker fills in the earlier result. The host fills in a shell
  script itself and compares it whole. In other arguments it compares everything
  around the reference. `PreToolUse` hooks with `final: true` see the filled-in
  arguments, so rules for code in a language other than bash belong in such a hook.
- A question from a tool has to come from a tool that ran on the host, in the words of that tool.

A refused call returns to the worker as an error, reaches the `PermissionDenied`
hooks, and is passed to `remote.onError`.

Pass the payload of the pause as `resumeState.pause` when a run continues. The
host then also compares the arguments with those the person was shown. Without
it, only the decision is checked.

These rules cover the tools of the host. Tools that a worker brings along run in
the worker, out of the host's reach.
