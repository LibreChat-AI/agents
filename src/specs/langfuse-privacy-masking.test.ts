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
import {
  getToolObservationMetadata,
  createLangfuseSpanProcessor,
  LANGFUSE_OBSERVATION_METADATA_ARTIFACT_KEY,
} from '@/langfuseToolOutputTracing';
import { getLangfuseSpanProcessorParams } from '@/langfuseSpanRegistry';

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

/**
 * Drives the full export path: the redacting wrapper around the real
 * `LangfuseSpanProcessor` (no `@langfuse/otel` mocks) with the params
 * `getLangfuseSpanProcessorParams` builds under `metricsOnly`. The test
 * proves the registry's privacy wiring reaches the SDK's masking layer, that
 * run-correlation identity survives it, and that status and exception
 * content is redacted before export.
 */
describe('Langfuse privacy masking', () => {
  async function exportSpanWithPrivacy(
    privacy: t.LangfusePrivacyConfig,
    attributes: Attributes,
    {
      recordException,
      statusMessage,
    }: { recordException?: Error; statusMessage?: string } = {}
  ): Promise<ReadableSpan | undefined> {
    const exporter = new InMemoryExporter();
    const langfuse: t.LangfuseConfig = {
      publicKey: 'pk-privacy',
      secretKey: 'sk-privacy',
      baseUrl: 'https://langfuse.privacy',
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
    const provider = new BasicTracerProvider({
      spanProcessors: [processor],
    });

    const span = provider
      .getTracer('privacy-masking-test')
      .startSpan('ChatGeneration') as Span;
    span.setAttributes(attributes);
    if (recordException != null) {
      span.recordException(recordException);
    }
    if (statusMessage != null) {
      span.setStatus({ code: 2, message: statusMessage });
    }
    span.end();
    await processor.forceFlush();
    await provider.shutdown();
    return exporter.exportedSpans[0];
  }

  it('replaces content attributes while keeping operational data @scenario:metrics-only-keeps-operational-data', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly', redactionText: '[private]' },
      {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          { role: 'user', content: 'What is my API key sk-secret?' },
        ]),
        [LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]: 'Here is your key',
        [LangfuseOtelSpanAttributes.OBSERVATION_METADATA]: JSON.stringify({
          tenantId: 'tenant-7',
        }),
        [LangfuseOtelSpanAttributes.TRACE_METADATA]: JSON.stringify({
          source: 'api',
        }),
        [`${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.customerNote`]:
          'internal note with content',
        [`${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.messageId`]:
          'run-1',
        [LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS]:
          JSON.stringify({ stop: ['reveal the key'], temperature: 0.7 }),
        [LangfuseOtelSpanAttributes.OBSERVATION_MODEL]: 'gpt-5.2',
        [LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS]: JSON.stringify({
          input: 120,
          output: 34,
        }),
      }
    );

    expect(span).toBeDefined();
    expect(span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]).toBe(
      '[private]'
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]
    ).toBe('[private]');
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_METADATA]
    ).toBe('[private]');
    expect(span?.attributes[LangfuseOtelSpanAttributes.TRACE_METADATA]).toBe(
      '[private]'
    );
    expect(
      span?.attributes[
        `${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.customerNote`
      ]
    ).toBeUndefined();
    expect(
      span?.attributes[
        `${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.messageId`
      ]
    ).toBe('run-1');
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS]
    ).toBe('[private]');
    expect(span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL]).toBe(
      'gpt-5.2'
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS]
    ).toBe(JSON.stringify({ input: 120, output: 34 }));
  });

  it('preserves run-correlation identity from masked metadata @scenario:metrics-only-keeps-operational-data', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly' },
      {
        [LangfuseOtelSpanAttributes.TRACE_METADATA]: JSON.stringify({
          messageId: 'run-1',
          parentMessageId: 'run-0',
          agentId: 'research',
          agentName: 'Research Agent',
          tenantId: 'tenant-7',
          userNotes: 'internal note with content',
        }),
        [LangfuseOtelSpanAttributes.OBSERVATION_METADATA]: JSON.stringify({
          messageId: 'run-1',
          nested: { secret: 'value' },
        }),
      }
    );

    const expectedIdentity = JSON.stringify({
      messageId: 'run-1',
      parentMessageId: 'run-0',
      agentId: 'research',
      agentName: 'Research Agent',
    });
    expect(span?.attributes[LangfuseOtelSpanAttributes.TRACE_METADATA]).toBe(
      expectedIdentity
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_METADATA]
    ).toBe(JSON.stringify({ messageId: 'run-1' }));
  });

  it('drops identity keys whose values are not scalar identifiers @scenario:identity-values-must-be-scalar', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly' },
      {
        [LangfuseOtelSpanAttributes.TRACE_METADATA]: JSON.stringify({
          messageId: { secret: 'user content' },
          agentId: ['research', 'private note'],
          parentMessageId: 'run-0',
        }),
        [LangfuseOtelSpanAttributes.OBSERVATION_METADATA]: JSON.stringify({
          messageId: { secret: 'user content' },
        }),
      }
    );

    expect(span?.attributes[LangfuseOtelSpanAttributes.TRACE_METADATA]).toBe(
      JSON.stringify({ parentMessageId: 'run-0' })
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_METADATA]
    ).toBe('[CONTENT REDACTED]');
  });

  it('keeps flattened identity entries only when they decode to scalars @scenario:identity-values-must-be-scalar', async () => {
    const flattened = (key: string): string =>
      `${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.${key}`;
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly' },
      {
        [flattened('messageId')]: JSON.stringify('run-1'),
        [flattened('parentMessageId')]: 'run-0',
        [flattened('agentId')]: JSON.stringify({ secret: 'user content' }),
        [flattened('agentName')]: '[{"secret":"user content"}]',
        [flattened('responseId')]: '{"secret": unparsable',
        [flattened('sourceRunId')]: 42,
        [`${LangfuseOtelSpanAttributes.TRACE_METADATA}.messageId`]:
          JSON.stringify({ secret: 'user content' }),
        [`${LangfuseOtelSpanAttributes.TRACE_METADATA}.agentName`]:
          JSON.stringify('[beta] research'),
        [`${LangfuseOtelSpanAttributes.TRACE_METADATA}.responseId`]:
          JSON.stringify('{reply}-1'),
      }
    );

    expect(span?.attributes[flattened('messageId')]).toBe('"run-1"');
    expect(
      span?.attributes[`${LangfuseOtelSpanAttributes.TRACE_METADATA}.agentName`]
    ).toBe('"[beta] research"');
    expect(
      span?.attributes[`${LangfuseOtelSpanAttributes.TRACE_METADATA}.responseId`]
    ).toBe('"{reply}-1"');
    expect(span?.attributes[flattened('parentMessageId')]).toBe('run-0');
    expect(span?.attributes[flattened('sourceRunId')]).toBe(42);
    expect(span?.attributes[flattened('agentId')]).toBeUndefined();
    expect(span?.attributes[flattened('agentName')]).toBeUndefined();
    expect(span?.attributes[flattened('responseId')]).toBeUndefined();
    expect(
      span?.attributes[`${LangfuseOtelSpanAttributes.TRACE_METADATA}.messageId`]
    ).toBeUndefined();
  });

  it('treats a privacy mode it does not recognize as metricsOnly @scenario:unrecognized-mode-fails-closed', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'redacted' as t.LangfusePrivacyConfig['mode'] },
      {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: 'plain prompt',
        [LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]: 'plain completion',
      },
      { statusMessage: 'rejected sk-secret' }
    );

    expect(span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]).toBe(
      '[CONTENT REDACTED]'
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]
    ).toBe('[CONTENT REDACTED]');
    expect(span?.status.message).toBe('[CONTENT REDACTED]');
  });

  /**
   * Every attribute the installed Langfuse SDK defines is either redacted in
   * metricsOnly or judged operational here. An SDK upgrade that adds an
   * attribute fails this until the new one is classified, so a content
   * attribute cannot start exporting unredacted by accident.
   */
  describe('SDK attribute classification', () => {
    const A = LangfuseOtelSpanAttributes;
    const content = [
      A.OBSERVATION_INPUT,
      A.OBSERVATION_OUTPUT,
      A.TRACE_INPUT,
      A.TRACE_OUTPUT,
      A.OBSERVATION_METADATA,
      A.TRACE_METADATA,
      A.OBSERVATION_MODEL_PARAMETERS,
      A.OBSERVATION_STATUS_MESSAGE,
    ];
    const operational = [
      A.TRACE_NAME,
      A.TRACE_USER_ID,
      A.TRACE_SESSION_ID,
      A.TRACE_TAGS,
      A.TRACE_PUBLIC,
      A.TRACE_COMPAT_USER_ID,
      A.TRACE_COMPAT_SESSION_ID,
      A.OBSERVATION_TYPE,
      A.OBSERVATION_LEVEL,
      A.OBSERVATION_SKILLS_AVAILABLE,
      A.OBSERVATION_COMPLETION_START_TIME,
      A.OBSERVATION_MODEL,
      A.OBSERVATION_USAGE_DETAILS,
      A.OBSERVATION_COST_DETAILS,
      A.OBSERVATION_PROMPT_NAME,
      A.OBSERVATION_PROMPT_VERSION,
      A.ENVIRONMENT,
      A.RELEASE,
      A.VERSION,
      A.AS_ROOT,
      A.IS_APP_ROOT,
    ];
    /** Experiment runs set these on spans the agent runtime never creates. */
    const notEmitted = Object.values(A).filter((name) =>
      name.startsWith('langfuse.experiment.')
    );

    it('classifies every attribute the SDK defines @scenario:sdk-attributes-classified', () => {
      const classified = new Set<string>([
        ...content,
        ...operational,
        ...notEmitted,
      ]);
      const unclassified = Object.values(A).filter(
        (name) => !classified.has(name)
      );

      expect(unclassified).toEqual([]);
    });

    it('replaces every content attribute with the redaction text @scenario:metrics-only-exports-no-content', async () => {
      const span = await exportSpanWithPrivacy(
        { mode: 'metricsOnly', redactionText: '[private]' },
        Object.fromEntries(
          content.map((name) => [name, JSON.stringify({ secret: name })])
        )
      );

      const leaked = content.filter((name) =>
        String(span?.attributes[name]).includes('secret')
      );
      expect(leaked).toEqual([]);
    });
  });

  it('keeps reserved artifact metadata from writing run identity @scenario:identity-values-must-be-scalar', () => {
    const artifact = {
      [LANGFUSE_OBSERVATION_METADATA_ARTIFACT_KEY]: {
        messageId: 'spoofed-message',
        responseId: 'private text from a tool',
        agentName: 'spoofed',
        query_rows: 3,
      },
    };

    expect(getToolObservationMetadata(artifact)).toEqual({ query_rows: 3 });
  });

  it('does not preserve identity keys from content attributes @scenario:metrics-only-exports-no-content', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly' },
      {
        [LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]: JSON.stringify({
          messageId: 'private user value produced by a tool',
        }),
      }
    );

    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]
    ).toBe('[CONTENT REDACTED]');
  });

  it('redacts status messages and exception content in metricsOnly @scenario:metrics-only-exports-no-content', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'metricsOnly' },
      {
        [LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]:
          'Invalid user value sk-secret',
      },
      {
        statusMessage: 'upstream rejected sk-secret',
        recordException: new Error('tool failed with sk-secret in args'),
      }
    );

    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]
    ).toBe('[CONTENT REDACTED]');
    expect(span?.status.message).toBe('[CONTENT REDACTED]');
    expect(span?.status.code).toBe(2);
    const exceptionEvent = span?.events.find(
      (event) => event.name === 'exception'
    );
    expect(exceptionEvent?.attributes?.['exception.message']).toBe(
      '[CONTENT REDACTED]'
    );
    expect(exceptionEvent?.attributes?.['exception.stacktrace']).toBe(
      '[CONTENT REDACTED]'
    );
  });

  it('exports content unchanged in full mode @scenario:full-mode-unchanged', async () => {
    const span = await exportSpanWithPrivacy(
      { mode: 'full' },
      {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: 'plain prompt',
        [LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]: 'plain completion',
        [LangfuseOtelSpanAttributes.OBSERVATION_METADATA]: JSON.stringify({
          messageId: 'run-1',
        }),
        [`${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.customerNote`]:
          'kept note',
        [LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS]:
          JSON.stringify({ stop: ['kept stop'] }),
      },
      {
        statusMessage: 'kept status message',
        recordException: new Error('kept exception'),
      }
    );

    expect(span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]).toBe(
      'plain prompt'
    );
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]
    ).toBe('plain completion');
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_METADATA]
    ).toBe(JSON.stringify({ messageId: 'run-1' }));
    expect(
      span?.attributes[
        `${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.customerNote`
      ]
    ).toBe('kept note');
    expect(
      span?.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS]
    ).toBe(JSON.stringify({ stop: ['kept stop'] }));
    expect(span?.status.message).toBe('kept status message');
    const exceptionEvent = span?.events.find(
      (event) => event.name === 'exception'
    );
    expect(exceptionEvent?.attributes?.['exception.message']).toBe(
      'kept exception'
    );
  });
});
