function pinEnvVarUnset(name: string): void {
  const original = process.env[name];

  beforeAll(() => {
    delete process.env[name];
  });

  beforeEach(() => {
    delete process.env[name];
  });

  afterAll(() => {
    if (original === undefined) {
      delete process.env[name];
    } else {
      process.env[name] = original;
    }
  });
}

/**
 * Pins `OPENAI_BASE_URL` off custom endpoints for tests asserting first-party
 * OpenAI message shapes even when CI exports a proxy URL, restoring the
 * original value after the suite finishes.
 */
export function pinFirstPartyOpenAIEnv(): void {
  pinEnvVarUnset('OPENAI_BASE_URL');
}

/**
 * Pins `ANTHROPIC_BASE_URL` off custom endpoints for tests asserting
 * first-party Anthropic message shapes even when CI exports a proxy URL,
 * restoring the original value after the suite finishes.
 */
export function pinFirstPartyAnthropicEnv(): void {
  pinEnvVarUnset('ANTHROPIC_BASE_URL');
}
