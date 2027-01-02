/**
 * Pins `OPENAI_BASE_URL` off custom endpoints for tests asserting first-party
 * OpenAI message shapes even when CI exports a proxy URL, restoring the
 * original value after the suite finishes.
 */
export function pinFirstPartyOpenAIEnv(): void {
  const original = process.env.OPENAI_BASE_URL;

  beforeAll(() => {
    delete process.env.OPENAI_BASE_URL;
  });

  beforeEach(() => {
    delete process.env.OPENAI_BASE_URL;
  });

  afterAll(() => {
    if (original === undefined) {
      delete process.env.OPENAI_BASE_URL;
    } else {
      process.env.OPENAI_BASE_URL = original;
    }
  });
}
