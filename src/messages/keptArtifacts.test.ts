import {
  AIMessage,
  ToolMessage,
  HumanMessage,
  AIMessageChunk,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  resolveKeptArtifacts,
  dropExpiredArtifacts,
  getKeptArtifactKey,
  shrinkKeptArtifacts,
  repeatsArtifacts,
} from './keptArtifacts';
import {
  projectAnthropicArtifactContent,
  projectArtifactPayload,
  projectKeptArtifacts,
} from './core';

const LIMITS: t.KeepArtifactsConfig = {
  images: 4,
  chars: 10_000,
  dropAtOnce: 2,
  previews: 16,
};

const image = (url: string): t.MessageContentComplex => ({
  type: 'image_url',
  image_url: { url },
});

interface Picture {
  chars?: number;
  preview?: boolean;
  keep?: boolean;
}

function picture(name: string, options: Picture = {}): ToolMessage {
  const { chars = 100, preview = true, keep = true } = options;
  return new ToolMessage({
    id: `result-${name}`,
    tool_call_id: `call-${name}`,
    name: 'read_file',
    content: `Image: ${name}`,
    artifact: {
      content: [image(`data:full-${name},`.padEnd(chars, 'x'))],
      ...(keep && {
        keep: preview ? { preview: [image(`data:small-${name}`)] } : {},
      }),
    },
  });
}

/** A model step that reads the pictures, and their results. */
function step(...pictures: ToolMessage[]): BaseMessage[] {
  return [
    new AIMessageChunk({
      content: '',
      tool_calls: pictures.map((result) => ({
        id: result.tool_call_id,
        name: 'read_file',
        args: {},
        type: 'tool_call' as const,
      })),
    }),
    ...pictures,
  ];
}

const steps = (count: number, options?: Picture): BaseMessage[] =>
  Array.from({ length: count }, (_, i) =>
    step(picture(String(i + 1), options))
  ).flat();

const views = (
  messages: BaseMessage[],
  limits: t.KeepArtifactsConfig = LIMITS
): string[] =>
  [...resolveKeptArtifacts(messages, limits).values()].map(({ view }) => view);

/** The start of every image URL in the order a provider reads them. */
const shown = (messages: BaseMessage[]): string[] =>
  messages.flatMap((message) =>
    Array.isArray(message.content)
      ? (message.content as t.MessageContentComplex[])
        .filter((block) => block.type === 'image_url')
        .map((block) => {
          const { image_url: value } = block as {
              image_url: { url: string };
            };
          return value.url.split(/[:,]/)[1].replace(/x+$/, '');
        })
      : []
  );

describe('resolveKeptArtifacts', () => {
  it('keeps four and lets the oldest two leave for the fifth', () => {
    expect(views(steps(4))).toEqual(['full', 'full', 'full', 'full']);
    expect(views(steps(5))).toEqual([
      'preview',
      'preview',
      'full',
      'full',
      'full',
    ]);
    expect(views(steps(6)).slice(2)).toEqual(['full', 'full', 'full', 'full']);
    expect(views(steps(7)).slice(2, 4)).toEqual(['preview', 'preview']);
  });

  it('shows every picture of the newest step once, and trims afterwards', () => {
    const six = step(...['1', '2', '3', '4', '5', '6'].map((n) => picture(n)));
    expect(views(six)).toEqual(Array(6).fill('full'));
    expect(views([...six, new AIMessage('Looked.')])).toEqual([
      'preview',
      'preview',
      ...Array(4).fill('full'),
    ]);
  });

  it('counts characters, also for one picture above the limit', () => {
    const large = { chars: 4_000 };
    expect(views(steps(2, large))).toEqual(['full', 'full']);
    expect(views(steps(3, large))).toEqual(['preview', 'preview', 'full']);
    const huge = step(picture('1', { chars: 20_000 }));
    expect(views(huge)).toEqual(['full']);
    expect(views([...huge, new AIMessage('Looked.')])).toEqual(['preview']);
  });

  it('holds at most the configured number of previews', () => {
    const all = views(steps(30));
    expect(all.filter((view) => view === 'preview')).toHaveLength(16);
    expect(all.lastIndexOf('gone')).toBeLessThan(all.indexOf('preview'));
    expect(all.filter((view) => view === 'full')).toHaveLength(4);
  });

  it('leaves artifacts without the mark alone', () => {
    expect(resolveKeptArtifacts(steps(3, { keep: false }), LIMITS).size).toBe(
      0
    );
  });

  it('ends for limits that nothing can meet', () => {
    const none = { images: 0, chars: 0, dropAtOnce: 0, previews: 0 };
    expect(views(steps(3), none)).toEqual(['gone', 'gone', 'full']);
  });
});

describe('shrinkKeptArtifacts', () => {
  it('lets the oldest leave until only the newest step is in full', () => {
    const first = resolveKeptArtifacts(steps(4), LIMITS);
    const second = shrinkKeptArtifacts(first, LIMITS);
    expect([...(second?.values() ?? [])].map(({ view }) => view)).toEqual([
      'preview',
      'preview',
      'full',
      'full',
    ]);
    const third = second && shrinkKeptArtifacts(second, LIMITS);
    expect([...(third?.values() ?? [])].map(({ view }) => view)).toEqual([
      'preview',
      'preview',
      'preview',
      'full',
    ]);
    expect(third && shrinkKeptArtifacts(third, LIMITS)).toBeUndefined();
  });

  it('knows whether a request repeats a picture', () => {
    expect(repeatsArtifacts(resolveKeptArtifacts(steps(1), LIMITS))).toBe(
      false
    );
    expect(repeatsArtifacts(resolveKeptArtifacts(steps(2), LIMITS))).toBe(true);
    expect(repeatsArtifacts(undefined)).toBe(false);
  });
});

describe('dropExpiredArtifacts', () => {
  it('stores exactly what later requests show, at every point of a run', () => {
    const whole = steps(24);
    for (let end = 1; end <= whole.length; end++) {
      const stored = dropExpiredArtifacts(whole.slice(0, end), LIMITS);
      for (let later = end; later <= whole.length; later++) {
        const rest = whole.slice(end, later);
        const continued = [...stored, ...rest];
        const uninterrupted = [...whole.slice(0, end), ...rest];
        const project = (messages: BaseMessage[]): string[] =>
          shown(
            projectKeptArtifacts(
              messages,
              resolveKeptArtifacts(messages, LIMITS),
              'tool'
            )
          );
        expect(project(continued)).toEqual(project(uninterrupted));
      }
    }
  });

  it('bounds the stored pictures and does not change the given messages', () => {
    const messages = steps(30);
    const stored = dropExpiredArtifacts(messages, LIMITS);
    const count = (list: BaseMessage[], key: 'content' | 'preview'): number =>
      list.filter((message) => {
        const artifact = (message as ToolMessage).artifact as
          | { content: unknown[]; keep?: t.ArtifactKeep }
          | undefined;
        const value =
          key === 'content' ? artifact?.content : artifact?.keep?.preview;
        return (value?.length ?? 0) > 0;
      }).length;
    expect(count(stored, 'content')).toBe(4);
    expect(count(stored, 'preview')).toBe(20);
    expect(count(messages, 'content')).toBe(30);
    expect(dropExpiredArtifacts(stored, LIMITS)).toBe(stored);
    expect(
      stored.map((message) => (message as ToolMessage).tool_call_id)
    ).toEqual(messages.map((message) => (message as ToolMessage).tool_call_id));
  });

  it('returns the same array when nothing leaves', () => {
    const messages = steps(2);
    expect(dropExpiredArtifacts(messages, LIMITS)).toBe(messages);
    const unmarked = steps(9, { keep: false });
    expect(dropExpiredArtifacts(unmarked, LIMITS)).toBe(unmarked);
  });
});

describe('projectKeptArtifacts', () => {
  const project = (
    messages: BaseMessage[],
    placement: 'tool' | 'user'
  ): BaseMessage[] =>
    projectKeptArtifacts(
      messages,
      resolveKeptArtifacts(messages, LIMITS),
      placement
    );

  it.each([
    ['tool', projectAnthropicArtifactContent],
    ['user', projectArtifactPayload],
  ] as const)(
    'sends the first step as before (%s)',
    (placement, projectNewest) => {
      const messages = [
        new HumanMessage('Compare them.'),
        ...step(picture('1'), picture('mcp', { keep: false })),
      ];
      const before = projectNewest(messages);
      const after = project(messages, placement);
      expect(after.map(({ content }) => content)).toEqual(
        before.map(({ content }) => content)
      );
    }
  );

  it.each(['tool', 'user'] as const)(
    'only appends while nothing leaves (%s)',
    (placement) => {
      let previous: BaseMessage[] = [];
      for (let count = 1; count <= 4; count++) {
        const next = project(steps(count), placement);
        expect(
          next.slice(0, previous.length).map(({ content }) => content)
        ).toEqual(previous.map(({ content }) => content));
        previous = next;
      }
      expect(shown(previous)).toEqual(['full-1', 'full-2', 'full-3', 'full-4']);
    }
  );

  it.each(['tool', 'user'] as const)(
    'shows a preview for what has left (%s)',
    (placement) => {
      expect(shown(project(steps(5), placement))).toEqual([
        'small-1',
        'small-2',
        'full-3',
        'full-4',
        'full-5',
      ]);
    }
  );

  it('puts a user message behind the results of its own step', () => {
    const types = project(steps(2), 'user').map((message) => message.getType());
    expect(types).toEqual(['ai', 'tool', 'human', 'ai', 'tool', 'human']);
  });

  it('shows an unmarked artifact in the newest step only', () => {
    const messages = [
      ...step(picture('mcp-1', { keep: false })),
      ...step(picture('1')),
      ...step(picture('mcp-2', { keep: false })),
    ];
    expect(shown(project(messages, 'tool'))).toEqual(['full-1', 'full-mcp-2']);
    expect(shown(project(messages, 'user'))).toEqual(['full-1', 'full-mcp-2']);
  });

  it('keeps pictures when a user message follows the results', () => {
    const messages = [...steps(2), new HumanMessage('Look at the header.')];
    expect(shown(project(messages, 'tool'))).toEqual(['full-1', 'full-2']);
    expect(project(messages, 'user').at(-1)?.content).toBe(
      'Look at the header.'
    );
  });

  it('leaves a picture without a preview as its text', () => {
    const messages = steps(5, { preview: false });
    const projected = project(messages, 'user');
    expect(shown(projected)).toEqual(['full-3', 'full-4', 'full-5']);
    expect(projected[1].content).toBe('Image: 1');
    expect(getKeptArtifactKey(projected[1] as ToolMessage)).toBe(
      'result-1:call-1'
    );
  });
});
