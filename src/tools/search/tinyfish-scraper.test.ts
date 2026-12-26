import axios from 'axios';
import { createTinyFishScraper } from './tinyfish-scraper';

jest.mock('axios');
const mockedAxios = axios as jest.Mocked<typeof axios>;

/** Shape from the TinyFish Fetch API reference (POST https://api.fetch.tinyfish.ai). */
const sampleResponse = {
  data: {
    results: [
      {
        url: 'https://example.com',
        final_url: 'https://example.com/',
        title: 'Example Domain',
        description: 'An example page.',
        language: 'en',
        author: null,
        published_date: null,
        text: '# Example Domain\n\nThis domain is for use in documentation examples.',
        latency_ms: 120,
        format: 'markdown',
      },
    ],
    errors: [],
  },
};

describe('TinyFish scraper', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    delete process.env.TINYFISH_API_KEY;
    delete process.env.TINYFISH_FETCH_URL;
  });

  it('reports a missing API key without calling the API', async () => {
    const scraper = createTinyFishScraper();
    const [url, response] = await scraper.scrapeUrl('https://example.com');

    expect(url).toBe('https://example.com');
    expect(response).toEqual({
      success: false,
      error: 'TINYFISH_API_KEY is not set',
    });
    expect(mockedAxios.post).not.toHaveBeenCalled();
  });

  it('returns an error for empty URLs without calling the API', async () => {
    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const [url, response] = await scraper.scrapeUrl('   ');

    expect(url).toBe('   ');
    expect(response.success).toBe(false);
    expect(mockedAxios.post).not.toHaveBeenCalled();
  });

  it('posts markdown fetches with the X-API-Key header and a per-URL timeout', async () => {
    mockedAxios.post.mockResolvedValueOnce(sampleResponse);

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const [, response] = await scraper.scrapeUrl('https://example.com');

    expect(mockedAxios.post).toHaveBeenCalledWith(
      'https://api.fetch.tinyfish.ai',
      {
        urls: ['https://example.com'],
        format: 'markdown',
        per_url_timeout_ms: 28000,
      },
      expect.objectContaining({
        headers: expect.objectContaining({ 'X-API-Key': 'secret-key' }),
        timeout: 30000,
      })
    );
    expect(response.success).toBe(true);
    expect(response.data?.content).toContain('# Example Domain');
  });

  it('reads the key and URL from the environment', async () => {
    process.env.TINYFISH_API_KEY = 'env-key';
    process.env.TINYFISH_FETCH_URL = 'https://fetch.internal.test';
    mockedAxios.post.mockResolvedValueOnce(sampleResponse);

    const scraper = createTinyFishScraper();
    await scraper.scrapeUrl('https://example.com');

    expect(mockedAxios.post).toHaveBeenCalledWith(
      'https://fetch.internal.test',
      expect.any(Object),
      expect.objectContaining({
        headers: expect.objectContaining({ 'X-API-Key': 'env-key' }),
      })
    );
  });

  it('passes ttl and caps the per-URL timeout at the API maximum', async () => {
    mockedAxios.post.mockResolvedValueOnce(sampleResponse);

    const scraper = createTinyFishScraper({
      apiKey: 'secret-key',
      ttl: 0,
      timeout: 200000,
    });
    await scraper.scrapeUrl('https://example.com');

    expect(mockedAxios.post).toHaveBeenCalledWith(
      expect.any(String),
      {
        urls: ['https://example.com'],
        format: 'markdown',
        ttl: 0,
        per_url_timeout_ms: 110000,
      },
      expect.objectContaining({ timeout: 200000 })
    );
  });

  it('omits the per-URL timeout when the timeout is disabled', async () => {
    mockedAxios.post.mockResolvedValueOnce(sampleResponse);

    const scraper = createTinyFishScraper({ apiKey: 'secret-key', timeout: 0 });
    await scraper.scrapeUrl('https://example.com');

    expect(mockedAxios.post).toHaveBeenCalledWith(
      expect.any(String),
      { urls: ['https://example.com'], format: 'markdown' },
      expect.any(Object)
    );
  });

  it('maps per-URL errors without failing the rest of the batch', async () => {
    mockedAxios.post.mockResolvedValueOnce({
      data: {
        results: [sampleResponse.data.results[0]],
        errors: [
          { url: 'https://blocked.test/page', error: 'bot_blocked' },
          {
            url: 'https://missing.test/',
            error: 'page_not_found',
            status: 404,
          },
        ],
        request_id: '8f14e45f-ceea-467a-9575-e7d5f3a1b2c4',
      },
    });

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const results = await scraper.scrapeUrls([
      'https://example.com',
      'https://blocked.test/page',
      'https://missing.test/',
    ]);

    expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    expect(results.map(([url]) => url)).toEqual([
      'https://example.com',
      'https://blocked.test/page',
      'https://missing.test/',
    ]);
    expect(results[0][1].success).toBe(true);
    expect(results[1][1]).toEqual({
      success: false,
      error: 'TinyFish Fetch error: bot_blocked',
    });
    expect(results[2][1]).toEqual({
      success: false,
      error: 'TinyFish Fetch error: page_not_found (HTTP 404)',
    });
  });

  it('matches results whose URL differs only by a trailing slash or fragment', async () => {
    mockedAxios.post.mockResolvedValueOnce({
      data: {
        results: [
          {
            ...sampleResponse.data.results[0],
            url: 'https://example.com/docs/',
          },
        ],
        errors: [],
      },
    });

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const [, response] = await scraper.scrapeUrl(
      'https://example.com/docs#intro'
    );

    expect(response.success).toBe(true);
  });

  it('splits more than 10 URLs into batches the API accepts', async () => {
    mockedAxios.post.mockImplementation(async (_url, body) => {
      const { urls } = body as { urls: string[] };
      return {
        data: {
          results: urls.map((url) => ({ url, text: `content of ${url}` })),
          errors: [],
        },
      };
    });

    const urls = Array.from(
      { length: 12 },
      (_, i) => `https://example.com/${i}`
    );
    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const results = await scraper.scrapeUrls(urls);

    expect(mockedAxios.post).toHaveBeenCalledTimes(2);
    const batchSizes = mockedAxios.post.mock.calls.map(
      ([, body]) => (body as { urls: string[] }).urls.length
    );
    expect(batchSizes).toEqual([10, 2]);
    expect(results).toHaveLength(12);
    expect(results.every(([, response]) => response.success)).toBe(true);
  });

  it('reports failure when Fetch returns no text', async () => {
    mockedAxios.post.mockResolvedValueOnce({
      data: { results: [{ url: 'https://x.test', text: null }], errors: [] },
    });

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const [, response] = await scraper.scrapeUrl('https://x.test');

    expect(response.success).toBe(false);
    expect(response.error).toMatch(/no content/i);
  });

  it('reports failure for every URL when the request throws', async () => {
    mockedAxios.post.mockRejectedValueOnce(new Error('network down'));

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const results = await scraper.scrapeUrls([
      'https://a.test',
      'https://b.test',
    ]);

    expect(results).toHaveLength(2);
    for (const [, response] of results) {
      expect(response.success).toBe(false);
      expect(response.error).toBe(
        'TinyFish Fetch API request failed: network down'
      );
    }
  });

  it('extracts content and metadata from a successful response', async () => {
    mockedAxios.post.mockResolvedValueOnce(sampleResponse);

    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const [, response] = await scraper.scrapeUrl('https://example.com');

    const [content, references] = scraper.extractContent(response);
    expect(content).toContain('# Example Domain');
    expect(references).toBeUndefined();
    expect(scraper.extractMetadata(response)).toEqual({
      title: 'Example Domain',
      description: 'An example page.',
      language: 'en',
      url: 'https://example.com/',
    });
  });

  it('returns empty content and metadata for a failed response', () => {
    const scraper = createTinyFishScraper({ apiKey: 'secret-key' });
    const failed = { success: false, error: 'boom' };

    expect(scraper.extractContent(failed)).toEqual(['', undefined]);
    expect(scraper.extractMetadata(failed)).toEqual({});
  });
});
