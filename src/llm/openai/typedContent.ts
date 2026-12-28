import type { OpenAIClient } from '@langchain/openai';

type Chunk = OpenAIClient.Chat.Completions.ChatCompletionChunk;
type Completion = OpenAIClient.Chat.Completions.ChatCompletion;
type Choice = Chunk['choices'][number];
type Delta = Choice['delta'] & { reasoning_content?: string };
/** Usage-only chunks carry no choice, Azure content-filter chunks no delta. */
type StreamChoice = Omit<Choice, 'delta'> & { delta?: Delta };
type Message = Completion['choices'][number]['message'] & {
  reasoning_content?: string;
};
type TextPart = { type: 'text'; text?: string };
/**
 * Mistral reasoning models send Chat Completions `content` as a list of typed
 * parts instead of a string: `thinking` parts, each holding a list of `text`
 * parts, carry the reasoning, and `text` parts carry the answer. Other part
 * types are read as neither.
 */
type ContentPart = TextPart | { type: 'thinking'; thinking?: TextPart[] };
type TypedText = { text: string; reasoning: string };
type ResponseFormat = NonNullable<
  OpenAIClient.Chat.Completions.ChatCompletionCreateParams['response_format']
> & {
  /** Read by the SDK's `parse()` in place of `JSON.parse`. */
  $parseRaw?: (content: string) => object | null;
};

function readTypedContent(content: ContentPart[]): TypedText {
  let text = '';
  let reasoning = '';
  for (const part of content) {
    if (part.type === 'text' && typeof part.text === 'string') {
      text += part.text;
      continue;
    }
    if (part.type !== 'thinking' || !Array.isArray(part.thinking)) {
      continue;
    }
    for (const thought of part.thinking) {
      if (typeof thought.text === 'string') {
        reasoning += thought.text;
      }
    }
  }
  return { text, reasoning };
}

/**
 * Rewrites a streamed chunk whose `delta.content` is a typed list as string
 * content with the reasoning in `reasoning_content`, or returns `undefined`
 * when the content is not a list. The chunk that closes the reasoning also
 * opens the answer or a tool call, so it splits in two: the reasoning first,
 * then the rest of the delta.
 */
export function splitTypedDeltaContent(chunk: Chunk): Chunk[] | undefined {
  const choice = chunk.choices[0] as StreamChoice | undefined;
  const delta = choice?.delta;
  const content: unknown = delta?.content;
  if (choice == null || delta == null || !Array.isArray(content)) {
    return undefined;
  }
  const { text, reasoning } = readTypedContent(content);
  const rest: Delta = { ...delta, content: text };
  const others = chunk.choices.slice(1);
  const continues = text !== '' || (rest.tool_calls?.length ?? 0) > 0;
  if (reasoning === '' || !continues) {
    if (reasoning !== '') {
      rest.reasoning_content = reasoning;
    }
    return [{ ...chunk, choices: [{ ...choice, delta: rest }, ...others] }];
  }
  const thought: Delta = { content: '', reasoning_content: reasoning };
  if (rest.role != null) {
    thought.role = rest.role;
  }
  return [
    {
      ...chunk,
      choices: [
        { ...choice, delta: thought, finish_reason: null, logprobs: null },
      ],
    },
    { ...chunk, choices: [{ ...choice, delta: rest }, ...others] },
  ];
}

function flattenMessage(message: Message | undefined): Message | undefined {
  const content: unknown = message?.content;
  if (message == null || !Array.isArray(content)) {
    return undefined;
  }
  const { text, reasoning } = readTypedContent(content);
  const flat: Message = { ...message, content: text };
  if (reasoning !== '') {
    flat.reasoning_content = reasoning;
  }
  return flat;
}

/** Rewrites the typed `message.content` lists of a non-streamed completion. */
export function flattenTypedMessageContent(completion: Completion): Completion {
  if (!Array.isArray(completion.choices)) {
    return completion;
  }
  let choices: Completion['choices'] | undefined;
  for (let i = 0; i < completion.choices.length; i++) {
    const choice = completion.choices[i];
    const message = flattenMessage(choice.message);
    if (message == null) {
      continue;
    }
    choices ??= [...completion.choices];
    choices[i] = { ...choice, message };
  }
  return choices == null ? completion : { ...completion, choices };
}

/**
 * Lets the SDK's `parse()` read a typed `message.content` list. It parses the
 * reply to a `json_schema` request before `flattenTypedMessageContent` can
 * rewrite it, and `JSON.parse` rejects a list. Without answer text the result
 * is `null`, as it is for an empty string.
 */
export function acceptTypedJsonContent<
  T extends { response_format?: ResponseFormat | null },
>(request: T): T {
  const format = request.response_format;
  if (format?.type !== 'json_schema') {
    return request;
  }
  const parse = format.$parseRaw ?? JSON.parse;
  const $parseRaw = (content: string | ContentPart[]): object | null => {
    if (!Array.isArray(content)) {
      return parse(content);
    }
    const { text } = readTypedContent(content);
    return text === '' ? null : parse(text);
  };
  return { ...request, response_format: { ...format, $parseRaw } };
}
