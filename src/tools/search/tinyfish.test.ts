import axios from 'axios';
import { createSearchAPI } from './search';
import { createSearchTool } from './tool';
import { DATE_RANGE } from './schema';

jest.mock('axios');
const mockedAxios = axios as jest.Mocked<typeof axios>;

/** Shape from the TinyFish Search OpenAPI spec (GET https://api.search.tinyfish.ai). */
const sampleResponse = {
  data: {
    query: 'typescript',
    results: [
      {
        position: 1,
        site_name: 'example.com',
        title: 'TypeScript Best Practices 2026',
        snippet: 'A comprehensive guide to TypeScript.',
        url: 'https://example.com/ts',
      },
      {
        position: 2,
        site_name: 'example.org',
        title: 'Second result',
        snippet: 'Another snippet.',
        url: 'https://example.org/second',
        date: '2026-01-15',
      },
    ],
    total_results: 2,
    page: 0,
  },
};

const newsResponse = {
  data: {
    query: 'typescript',
    results: [
      {
        position: 1,
        site_name: 'news.example.com',
        title: 'TypeScript 7 released',
        snippet: 'The release notes.',
        url: 'https://news.example.com/ts7',
        date: '2026-12-01',
        publisher: 'Example News',
      },
    ],
    total_results: 1,
    page: 0,
  },
};

describe('TinyFish search API', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    delete process.env.TINYFISH_API_KEY;
    delete process.env.TINYFISH_SEARCH_URL;
  });

  it('requires an API key', () => {
    expect(() => createSearchAPI({ searchProvider: 'tinyfish' })).toThrow(
      'TINYFISH_API_KEY is required for TinyFish Search API'
    );
  });

  it('reads the API key from TINYFISH_API_KEY', async () => {
    process.env.TINYFISH_API_KEY = 'env-key';
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({ searchProvider: 'tinyfish' });
    await searchAPI.getSources({ query: 'typescript' });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      'https://api.search.tinyfish.ai',
      expect.objectContaining({
        headers: { 'X-API-Key': 'env-key' },
      })
    );
  });

  it('returns an error for empty queries without calling the API', async () => {
    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    const result = await searchAPI.getSources({ query: '   ' });

    expect(result).toEqual({ success: false, error: 'Query cannot be empty' });
    expect(mockedAxios.get).not.toHaveBeenCalled();
  });

  it('sends a GET with the query and X-API-Key header', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    const result = await searchAPI.getSources({ query: 'typescript' });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      'https://api.search.tinyfish.ai',
      expect.objectContaining({
        params: { query: 'typescript' },
        headers: { 'X-API-Key': 'secret-key' },
        timeout: 15000,
      })
    );
    expect(result.success).toBe(true);
  });

  it('honors a custom search URL', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
      tinyfishSearchUrl: 'https://search.internal.test',
    });
    await searchAPI.getSources({ query: 'typescript' });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      'https://search.internal.test',
      expect.any(Object)
    );
  });

  it('maps results into organic sources', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    const result = await searchAPI.getSources({ query: 'typescript' });

    expect(result.data?.organic).toEqual([
      {
        position: 1,
        title: 'TypeScript Best Practices 2026',
        link: 'https://example.com/ts',
        snippet: 'A comprehensive guide to TypeScript.',
        date: undefined,
      },
      {
        position: 2,
        title: 'Second result',
        link: 'https://example.org/second',
        snippet: 'Another snippet.',
        date: '2026-01-15',
      },
    ]);
    expect(result.data?.topStories).toEqual([]);
  });

  it('maps date ranges to recency_minutes and country codes to location', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    await searchAPI.getSources({
      query: 'typescript',
      date: DATE_RANGE.PAST_WEEK,
      country: 'uk',
    });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({
        params: { query: 'typescript', location: 'GB', recency_minutes: 10080 },
      })
    );
  });

  it('drops malformed country codes instead of sending them', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    await searchAPI.getSources({ query: 'typescript', country: 'germany' });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ params: { query: 'typescript' } })
    );
  });

  it('applies configured options and limits results client-side', async () => {
    mockedAxios.get.mockResolvedValueOnce(sampleResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
      tinyfishSearchOptions: {
        maxResults: 1,
        language: 'de',
        location: 'DE',
        includeDomains: ['github.com', 'arxiv.org'],
        excludeDomains: ['pinterest.com'],
        timeout: 5000,
      },
    });
    const result = await searchAPI.getSources({ query: 'typescript' });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({
        params: {
          query: 'typescript',
          location: 'DE',
          language: 'de',
          include_domains: 'github.com,arxiv.org',
          exclude_domains: 'pinterest.com',
        },
        timeout: 5000,
      })
    );
    expect(result.data?.organic).toHaveLength(1);
  });

  it('runs news sub-searches with domain_type=news and returns news results', async () => {
    mockedAxios.get.mockResolvedValueOnce(newsResponse);

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'secret-key',
    });
    const result = await searchAPI.getSources({
      query: 'typescript',
      type: 'news',
    });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({
        params: { query: 'typescript', domain_type: 'news' },
      })
    );
    expect(result.data?.organic).toEqual([]);
    expect(result.data?.news).toEqual([
      {
        title: 'TypeScript 7 released',
        link: 'https://news.example.com/ts7',
        snippet: 'The release notes.',
        date: '2026-12-01',
        source: 'Example News',
        imageUrl: undefined,
        position: 1,
      },
    ]);
  });

  it('surfaces request failures as a structured error', async () => {
    mockedAxios.get.mockRejectedValueOnce(
      new Error('Request failed with status code 401')
    );

    const searchAPI = createSearchAPI({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'bad-key',
    });
    const result = await searchAPI.getSources({ query: 'typescript' });

    expect(result.success).toBe(false);
    expect(result.error).toBe(
      'TinyFish Search API request failed: Request failed with status code 401'
    );
  });
});

describe('TinyFish search tool wiring', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    delete process.env.TINYFISH_API_KEY;
  });

  it('exposes the country field to the model', () => {
    const searchTool = createSearchTool({
      searchProvider: 'tinyfish',
      tinyfishApiKey: 'k',
      scraperProvider: 'tinyfish',
      rerankerType: 'none',
    });
    const schema = searchTool.schema as { properties: Record<string, unknown> };
    expect(schema.properties.country).toBeDefined();
  });

  it('runs web and news searches but skips image and video sub-searches, then scrapes with Fetch', async () => {
    mockedAxios.get.mockImplementation(async (_url, config) => {
      const params = (config?.params ?? {}) as Record<string, unknown>;
      return params.domain_type === 'news' ? newsResponse : sampleResponse;
    });
    mockedAxios.post.mockResolvedValue({
      data: {
        results: [
          {
            url: 'https://example.com/ts',
            final_url: 'https://example.com/ts',
            title: 'TypeScript Best Practices 2026',
            text: '# TypeScript\n\nUse strict mode.',
            format: 'markdown',
          },
        ],
        errors: [],
      },
    });

    const searchTool = createSearchTool({
      searchProvider: 'tinyfish',
      scraperProvider: 'tinyfish',
      tinyfishApiKey: 'k',
      topResults: 1,
      rerankerType: 'none',
    });

    await searchTool.invoke({
      query: 'typescript',
      images: true,
      news: true,
      videos: true,
    });

    const searchCalls = mockedAxios.get.mock.calls.filter(([url]) =>
      (url as string).includes('api.search.tinyfish.ai')
    );
    expect(searchCalls).toHaveLength(2);
    const fetchCalls = mockedAxios.post.mock.calls.filter(([url]) =>
      (url as string).includes('api.fetch.tinyfish.ai')
    );
    expect(fetchCalls.length).toBeGreaterThan(0);
    expect(fetchCalls[0][2]?.headers).toEqual(
      expect.objectContaining({ 'X-API-Key': 'k' })
    );
  });
});
