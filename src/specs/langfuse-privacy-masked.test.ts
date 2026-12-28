import { trace, ROOT_CONTEXT } from '@opentelemetry/api';
import { LangfuseOtelSpanAttributes } from '@langfuse/tracing';
import { BasicTracerProvider } from '@opentelemetry/sdk-trace-base';
import type {
  ReadableSpan,
  Span,
  SpanExporter,
} from '@opentelemetry/sdk-trace-base';
import type { ExportResult } from '@opentelemetry/core';
import type { Attributes } from '@opentelemetry/api';
import type * as t from '@/types';
import { createLangfuseSpanProcessor } from '@/langfuseToolOutputTracing';
import { getLangfuseSpanProcessorParams } from '@/langfuseSpanRegistry';
import { withLangfuseRuntimeScope } from '@/langfuseRuntimeScope';
import { resolveLangfuseConfig } from '@/langfuseConfig';

class InMemoryExporter implements SpanExporter {
  readonly exportedSpans: ReadableSpan[] = [];

  export(
    spans: ReadableSpan[],
    resultCallback: (result: ExportResult) => void
  ): void {
    this.exportedSpans.push(...spans);
    resultCallback({ code: 0 });
  }

  shutdown(): Promise<void> {
    return Promise.resolve();
  }
}

const A = LangfuseOtelSpanAttributes;
const SECRET = /SECRET-\w+|4111\d{12}/g;

/** Stands in for a host's detector: it hides every marker and nothing else. */
const hide: t.LangfuseTextMask = (text) => text.replace(SECRET, '[masked]');

type ExportOptions = {
  name?: string;
  recordException?: Error;
  statusMessage?: string;
  traceAttributes?: Record<string, string>;
  events?: string[];
};

/**
 * Drives the redacting wrapper around the real `LangfuseSpanProcessor` (no
 * `@langfuse/otel` mocks). The span starts inside the run's scope, which is
 * where a span finds the mask of the run that owns it, and under a parent,
 * because a root's input and output are reduced to the conversation first.
 */
async function exportSpan(
  privacy: t.LangfusePrivacyConfig,
  attributes: Attributes,
  options: ExportOptions = {}
): Promise<ReadableSpan> {
  const exporter = new InMemoryExporter();
  const langfuse: t.LangfuseConfig = {
    publicKey: 'pk-masked',
    secretKey: 'sk-masked',
    baseUrl: 'https://langfuse.masked',
    librechatTraceAttributes: options.traceAttributes,
    privacy,
  };
  const params = getLangfuseSpanProcessorParams(langfuse);
  if (params == null) {
    throw new Error(
      'expected span processor params for configured credentials'
    );
  }
  const processor = createLangfuseSpanProcessor(
    { ...params, exporter, shouldExportSpan: () => true },
    langfuse
  );
  const provider = new BasicTracerProvider({ spanProcessors: [processor] });
  const tracer = provider.getTracer('privacy-masked-test');
  const span = withLangfuseRuntimeScope({ langfuse }, () => {
    const parent = tracer.startSpan('parent');
    const child = tracer.startSpan(
      options.name ?? 'lookup',
      undefined,
      trace.setSpan(ROOT_CONTEXT, parent)
    ) as Span;
    parent.end();
    return child;
  });
  span.setAttributes({ ...options.traceAttributes, ...attributes });
  for (const event of options.events ?? []) {
    span.addEvent(event, { note: 'SECRET-event' });
  }
  if (options.recordException != null) {
    span.recordException(options.recordException);
  }
  if (options.statusMessage != null) {
    span.setStatus({ code: 2, message: options.statusMessage });
  }
  span.end();
  await processor.forceFlush();
  await provider.shutdown();
  const exported = exporter.exportedSpans.find(
    (candidate) => candidate.spanContext().spanId === span.spanContext().spanId
  );
  if (exported == null) {
    throw new Error('expected the span to be exported');
  }
  return exported;
}

function wire(span: ReadableSpan): string {
  return JSON.stringify({
    name: span.name,
    status: span.status,
    attributes: span.attributes,
    events: span.events.map((event) => [event.name, event.attributes]),
    links: span.links.map((link) => link.attributes),
  });
}

describe('Langfuse masked privacy', () => {
  it('masks text in every content attribute and keeps the rest readable @scenario:masked-content-readable', async () => {
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify([
          { role: 'user', content: 'My key is SECRET-input, thanks' },
          { role: 'system', content: 'Follow SECRET-instructions closely' },
        ]),
        [A.OBSERVATION_OUTPUT]: JSON.stringify('Stored SECRET-output\nfor you'),
        [A.TRACE_INPUT]: JSON.stringify('quoted SECRET-traceinput'),
        [A.TRACE_OUTPUT]: JSON.stringify({ answer: 'SECRET-traceoutput' }),
        [A.OBSERVATION_METADATA]: JSON.stringify({
          messageId: 'run-1',
          note: 'SECRET-metadata',
        }),
        [A.TRACE_METADATA]: JSON.stringify({ agentName: 'SECRET-agent' }),
        [`${A.OBSERVATION_METADATA}.customerNote`]: 'SECRET-flat',
        [`${A.TRACE_METADATA}.SECRET-flatkey`]: JSON.stringify('kept value'),
        [A.OBSERVATION_MODEL_PARAMETERS]: JSON.stringify({
          stop: ['SECRET-stop'],
          temperature: 0.7,
        }),
        [A.OBSERVATION_SKILLS_AVAILABLE]: JSON.stringify([
          { name: 'SECRET-skill' },
        ]),
        [A.OBSERVATION_PROMPT_NAME]: 'SECRET-prompt',
        [A.TRACE_NAME]: 'SECRET-trace',
      },
      { name: 'SECRET-tool' }
    );

    expect(wire(span)).not.toContain('SECRET-');
    expect(span.name).toBe('[masked]');
    expect(span.attributes[A.OBSERVATION_INPUT]).toBe(
      JSON.stringify([
        { role: 'user', content: 'My key is [masked], thanks' },
        { role: 'system', content: 'Follow [masked] closely' },
      ])
    );
    expect(span.attributes[A.OBSERVATION_OUTPUT]).toBe(
      JSON.stringify('Stored [masked]\nfor you')
    );
    expect(span.attributes[A.OBSERVATION_METADATA]).toBe(
      JSON.stringify({ messageId: 'run-1', note: '[masked]' })
    );
    expect(span.attributes[`${A.OBSERVATION_METADATA}.customerNote`]).toBe(
      '[masked]'
    );
    expect(span.attributes[`${A.TRACE_METADATA}.[masked]`]).toBe(
      JSON.stringify('kept value')
    );
    expect(span.attributes[A.OBSERVATION_MODEL_PARAMETERS]).toBe(
      JSON.stringify({ stop: ['[masked]'], temperature: 0.7 })
    );
  });

  it('masks object keys, numbers, and JSON held inside a string @scenario:masked-nested-positions', async () => {
    const args =
      '{"note":"SECRET\\u002descaped","items":[{"id":"SECRET-deep"}]}';
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify({
          'SECRET-key': 'value',
          card: 4111111111111111,
          count: 3,
          tool_calls: [{ function: { name: 'lookup', arguments: args } }],
        }),
      }
    );

    expect(wire(span)).not.toContain('SECRET');
    expect(wire(span)).not.toContain('4111111111111111');
    expect(JSON.parse(String(span.attributes[A.OBSERVATION_INPUT]))).toEqual({
      '[masked]': 'value',
      card: '[masked]',
      count: 3,
      tool_calls: [
        {
          function: {
            name: 'lookup',
            arguments: JSON.stringify({
              note: '[masked]',
              items: [{ id: '[masked]' }],
            }),
          },
        },
      ],
    });
  });

  it('replaces what no text scan can read @scenario:masked-unscannable-replaced', async () => {
    const image = `data:image/png;base64,${'iVBORw0KGgo'.repeat(40)}`;
    const bytes = 'QUJD'.repeat(64);
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide, redactionText: '[private]' },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'user',
            content: [
              { type: 'text', text: 'What is in this picture?' },
              { type: 'image_url', image_url: { url: image } },
              { type: 'file', file: { filename: 'SECRET-name.pdf' } },
              { inlineData: { mimeType: 'image/png', data: 'QUJD' } },
              { type: 'text', text: `inline ${image} here` },
              { type: 'text', text: bytes },
              { type: 'text', text: `attached ${bytes} above` },
            ],
          },
        ]),
        [A.OBSERVATION_STATUS_MESSAGE]: 'Invalid user value SECRET-status',
      },
      {
        statusMessage: 'upstream rejected SECRET-otel',
        recordException: new Error('tool failed with SECRET-exception'),
        events: ['tool-progress'],
      }
    );

    const exported = wire(span);
    expect(exported).not.toContain('SECRET-');
    expect(exported).not.toContain('iVBORw0KGgo');
    expect(exported).not.toContain('QUJD');
    expect(JSON.parse(String(span.attributes[A.OBSERVATION_INPUT]))).toEqual([
      {
        role: 'user',
        content: [
          { type: 'text', text: 'What is in this picture?' },
          { type: 'image_url', data: '[private]' },
          { type: 'file', data: '[private]' },
          { inlineData: '[private]' },
          { type: 'text', text: 'inline [private] here' },
          { type: 'text', text: '[private]' },
          { type: 'text', text: 'attached [private] above' },
        ],
      },
    ]);
    expect(span.attributes[A.OBSERVATION_STATUS_MESSAGE]).toBe('[private]');
    expect(span.status).toEqual({ code: 2, message: '[private]' });
    expect(span.events.map((event) => event.name)).toEqual(['exception']);
    expect(span.events[0].attributes).toEqual({
      'exception.type': 'Error',
      'exception.message': '[private]',
      'exception.stacktrace': '[private]',
    });
  });

  it('replaces a data URI to its end, whatever its payload is encoded as @scenario:masked-unscannable-replaced', async () => {
    const encoded = [
      'data:text/plain,contact:alice%40example.com;ref=a/b?c#d',
      'data:,alice%40example.com',
      'data:text/plain;name=contact%20details,alice%40example.com',
      'data:text/plain;name="contact details, alice";charset=utf-8,alice%40example.com',
      'DATA:TEXT/PLAIN;x=%41;y=1/2?3#4,alice%40example.com',
      'data:text/html;charset=utf-8,%3Cp%3E!$&\'()*+',
      'data:application/json;base64,eyJlbWFpbCI6ImFsaWNlQGV4YW1wbGUuY29tIn0=',
    ];
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide, redactionText: '[private]' },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify(
          encoded.map((uri) => `see ${uri} then read on`)
        ),
        [A.OBSERVATION_OUTPUT]:
          'metadata: none, data: 12 rows, the data:image tag and "data:" alone',
      }
    );

    expect(wire(span)).not.toContain('alice');
    expect(JSON.parse(String(span.attributes[A.OBSERVATION_INPUT]))).toEqual(
      encoded.map(() => 'see [private] then read on')
    );
    expect(span.attributes[A.OBSERVATION_OUTPUT]).toBe(
      'metadata: none, data: 12 rows, the data:image tag and "data:" alone'
    );
  });

  it('removes an attribute it does not classify and keeps operational ones @scenario:masked-closed-world', async () => {
    const kept = [
      A.TRACE_USER_ID,
      A.TRACE_SESSION_ID,
      A.TRACE_PUBLIC,
      A.TRACE_COMPAT_USER_ID,
      A.TRACE_COMPAT_SESSION_ID,
      A.OBSERVATION_TYPE,
      A.OBSERVATION_LEVEL,
      A.OBSERVATION_COMPLETION_START_TIME,
      A.OBSERVATION_MODEL,
      A.OBSERVATION_USAGE_DETAILS,
      A.OBSERVATION_COST_DETAILS,
      A.OBSERVATION_PROMPT_VERSION,
      A.ENVIRONMENT,
      A.RELEASE,
      A.VERSION,
      A.AS_ROOT,
      A.IS_APP_ROOT,
    ];
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide },
      {
        ...Object.fromEntries(
          Object.values(A).map((name) => [name, `SECRET-${name.length}`])
        ),
        [A.TRACE_TAGS]: ['SECRET-tag'],
        'gen_ai.prompt': 'SECRET-unclassified',
      },
      { traceAttributes: { 'librechat.tenant': 'SECRET-host' } }
    );

    const leaked = Object.keys(span.attributes).filter(
      (name) =>
        JSON.stringify(span.attributes[name]).includes('SECRET-') &&
        !kept.includes(name as (typeof kept)[number])
    );
    expect(leaked.sort()).toEqual([A.TRACE_TAGS, 'librechat.tenant'].sort());
    expect(span.attributes['gen_ai.prompt']).toBeUndefined();
    expect(
      Object.keys(span.attributes).filter((name) =>
        name.startsWith('langfuse.experiment.')
      )
    ).toEqual([]);
    for (const name of kept) {
      expect(span.attributes[name]).toBe(`SECRET-${name.length}`);
    }
  });

  it('does not let a host attribute name exempt content from the scan @scenario:masked-closed-world', async () => {
    const span = await exportSpan(
      { mode: 'masked', mask: () => hide },
      { [A.OBSERVATION_OUTPUT]: 'answer with SECRET-output' },
      { traceAttributes: { [A.OBSERVATION_OUTPUT]: 'host' } }
    );

    expect(span.attributes[A.OBSERVATION_OUTPUT]).toBe('answer with [masked]');
  });

  it('replaces a value the mask fails on and keeps masking the others @scenario:masked-fails-closed', async () => {
    const failing: t.LangfuseTextMask = (text) => {
      if (text.includes('explode')) {
        throw new Error('detector failed');
      }
      return text.includes('wrong-type')
        ? (42 as unknown as string)
        : Promise.resolve(hide(text));
    };
    const span = await exportSpan(
      { mode: 'masked', mask: () => failing },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify({
          a: 'explode SECRET-a',
          b: 'wrong-type SECRET-b',
          c: 'fine SECRET-c',
        }),
      }
    );

    expect(JSON.parse(String(span.attributes[A.OBSERVATION_INPUT]))).toEqual({
      a: '[CONTENT REDACTED]',
      b: '[CONTENT REDACTED]',
      c: 'fine [masked]',
    });
  });

  it('exports no content when the run supplies no mask @scenario:masked-fails-closed', async () => {
    const attributes = {
      [A.OBSERVATION_INPUT]: 'prompt with SECRET-input',
      [A.OBSERVATION_METADATA]: JSON.stringify({ note: 'SECRET-note' }),
    };
    const missing = await exportSpan({ mode: 'masked' }, attributes);
    const throwing = await exportSpan(
      {
        mode: 'masked',
        mask: () => {
          throw new Error('no detector');
        },
      },
      attributes
    );

    for (const span of [missing, throwing]) {
      expect(wire(span)).not.toContain('SECRET-');
      expect(span.attributes[A.OBSERVATION_INPUT]).toBe('[CONTENT REDACTED]');
    }
  });

  it('closes every scanned position when there is no mask to scan with @scenario:masked-fails-closed', async () => {
    const attributes = {
      [A.OBSERVATION_INPUT]: 'prompt with SECRET-input',
      [A.OBSERVATION_PROMPT_NAME]: 'SECRET-prompt',
      [A.TRACE_NAME]: 'SECRET-trace',
      [`${A.OBSERVATION_METADATA}.SECRET-key`]: 'SECRET-flat',
      [A.OBSERVATION_MODEL]: 'model-a',
      'librechat.unknown': 'SECRET-unclassified',
      'librechat.host': 'host-value',
    };
    const options: ExportOptions = {
      name: 'tool SECRET-name',
      events: ['SECRET-event-name'],
      recordException: Object.assign(new Error('SECRET-message'), {
        name: 'SECRET-type',
      }),
      statusMessage: 'SECRET-status',
      traceAttributes: { 'librechat.host': 'host-value' },
    };
    const missing = await exportSpan({ mode: 'masked' }, attributes, options);
    const throwing = await exportSpan(
      {
        mode: 'masked',
        mask: () => {
          throw new Error('no detector');
        },
      },
      attributes,
      options
    );

    for (const span of [missing, throwing]) {
      expect(wire(span)).not.toContain('SECRET-');
      expect(span.name).toBe('[CONTENT REDACTED]');
      expect(span.attributes[A.OBSERVATION_MODEL]).toBe('model-a');
      expect(span.attributes['librechat.host']).toBe('host-value');
    }
  });

  it('asks for one mask per span, parent and child, so a host can bound each @scenario:masked-per-span', async () => {
    const mask = jest.fn(() => hide);
    await exportSpan(
      { mode: 'masked', mask },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify(['one', 'two', 'three']),
        [A.OBSERVATION_OUTPUT]: 'four',
      }
    );

    expect(mask).toHaveBeenCalledTimes(2);
  });

  it('masks a repeated short value once per span @scenario:masked-per-span', async () => {
    const seen: string[] = [];
    const counting: t.LangfuseTextMask = (text) => {
      seen.push(text);
      return text;
    };
    await exportSpan(
      { mode: 'masked', mask: () => counting },
      {
        [A.OBSERVATION_INPUT]: JSON.stringify(
          Array.from({ length: 50 }, () => ({ role: 'user', content: 'hi' }))
        ),
      }
    );

    expect(seen.sort()).toEqual([
      'content',
      'hi',
      'lookup',
      'parent',
      'role',
      'user',
    ]);
  });

  it('keeps media upload off, since media cannot be scanned @scenario:masked-unscannable-replaced', () => {
    const params = getLangfuseSpanProcessorParams({
      publicKey: 'pk-masked',
      secretKey: 'sk-masked',
      mediaUploadEnabled: true,
      privacy: { mode: 'masked', mask: () => hide },
    });

    expect(params?.mediaUploadEnabled).toBe(false);
  });

  it('keeps the mask and the suppression override run-level @scenario:masked-run-level', () => {
    const run: t.LangfuseConfig = {
      publicKey: 'pk-run',
      secretKey: 'sk-run',
      privacy: { mode: 'masked', mask: () => hide },
    };
    const overlay: t.LangfuseConfig = {
      publicKey: 'pk-agent',
      secretKey: 'sk-agent',
      ignoreSuppression: true,
      privacy: { mode: 'full' },
    };

    const resolved = resolveLangfuseConfig(run, overlay);
    expect(resolved?.privacy).toBe(run.privacy);
    expect(resolved?.ignoreSuppression).toBeUndefined();
    expect(resolveLangfuseConfig(undefined, overlay)?.ignoreSuppression).toBe(
      undefined
    );
    expect(
      resolveLangfuseConfig({ ...run, ignoreSuppression: true }, overlay)
        ?.ignoreSuppression
    ).toBe(true);
  });
});
