import axios from 'axios';
import { createLogger } from 'winston';
import type { Logger } from './types';
import { createSerpApiScraper } from './serpapi-scraper';
import { createSerpApiAPI } from './serpapi-search';
import { DATE_RANGE } from './schema';

jest.mock('axios');
const mockedAxios = axios as jest.Mocked<typeof axios>;
const actualAxios = jest.requireActual<typeof axios>('axios');

const apiKey = 'test-key';
const endpoint = 'https://serpapi.com/search.json';
const url = 'https://example.com';
const markdown = '# Example\n\nPage content.';
const logger: Logger = Object.assign(createLogger({ silent: true }), {
  debug: jest.fn(),
  info: jest.fn(),
  warn: jest.fn(),
  error: jest.fn(),
});

function httpError(status: number, headers: Record<string, string> = {}) {
  const error = new Error(`Request failed with status code ${status}`);
  return Object.assign(error, {
    isAxiosError: true,
    response: { status, headers },
  });
}

beforeEach(() => {
  jest.clearAllMocks();
  mockedAxios.get.mockReset();
  mockedAxios.isAxiosError.mockImplementation(actualAxios.isAxiosError);
  jest.replaceProperty(process, 'env', { ...process.env });
  delete process.env.SERPAPI_API_KEY;
  delete process.env.SERPAPI_API_URL;
  delete process.env.SERPAPI_ENGINE;
});

afterEach(() => {
  jest.restoreAllMocks();
});

describe('SerpApi search', () => {
  it.each([undefined, '  '])(
    'rejects a missing or blank key (%p)',
    async (key) => {
      const result = await createSerpApiAPI(key).getSources({
        query: 'coffee',
      });

      expect(result).toEqual({
        success: false,
        error: 'SERPAPI_API_KEY is not set.',
      });
      expect(mockedAxios.get).not.toHaveBeenCalled();
    }
  );

  it('maps Google Light results and only keeps the requested number of usable organic links', async () => {
    const sitelink = { title: 'History', link: `${url}/history` };
    mockedAxios.get.mockResolvedValueOnce({
      data: {
        organic_results: [
          { title: 'Missing link' },
          {
            title: 'Coffee',
            link: url,
            snippet: 'Brewed coffee',
            position: 2,
            sitelinks: { inline: [sitelink] },
          },
          { title: 'Another page', link: `${url}/another` },
        ],
        top_stories: [
          {
            title: 'Top stories',
            stories: [
              {
                title: 'Article',
                link: `${url}/article`,
                source: 'Example News',
                date: '1 day ago',
                thumbnail: `${url}/article.jpg`,
              },
            ],
          },
        ],
        news_results: [
          {
            title: 'News',
            link: `${url}/news`,
            source: { name: 'Example News' },
            snippet: 'News item',
            position: 1,
          },
        ],
        images_results: [
          {
            title: 'Beans',
            link: `${url}/beans`,
            original: `${url}/beans.jpg`,
            original_width: 640,
            thumbnail: `${url}/beans-thumb.jpg`,
          },
        ],
        videos_results: [
          {
            title: 'Brew guide',
            link: `${url}/brew`,
            thumbnail: `${url}/brew.jpg`,
            duration: '3:09',
            channel: 'Example Roaster',
          },
        ],
        related_questions: [
          {
            question: 'How is coffee brewed?',
            snippet: 'It depends.',
            link: `${url}/how`,
          },
        ],
        related_searches: [{ query: 'coffee beans' }],
        knowledge_graph: {
          title: 'Coffee',
          image: `${url}/coffee.png`,
          description: 'A drink brewed from roasted beans.',
          source: { name: 'Example', link: url },
        },
        answer_box: {
          title: 'Coffee',
          snippet: 'A brewed drink',
          snippet_highlighted_words: ['brewed'],
          link: url,
        },
      },
    });
    const api = createSerpApiAPI(apiKey, undefined, { hl: 'en', gl: 'us' });
    const result = await api.getSources({
      query: 'coffee',
      country: 'GB',
      date: DATE_RANGE.PAST_WEEK,
      safeSearch: 2,
      numResults: 1,
    });

    expect(mockedAxios.get).toHaveBeenCalledTimes(1);
    expect(mockedAxios.get).toHaveBeenCalledWith(
      endpoint,
      expect.objectContaining({
        params: {
          engine: 'google_light',
          q: 'coffee',
          api_key: apiKey,
          gl: 'gb',
          hl: 'en',
          as_qdr: 'w',
          safe: 'active',
        },
      })
    );
    expect(result).toMatchObject({
      success: true,
      data: {
        organic: [
          {
            title: 'Coffee',
            link: url,
            snippet: 'Brewed coffee',
            position: 2,
            sitelinks: [sitelink],
          },
        ],
        topStories: [
          {
            title: 'Article',
            link: `${url}/article`,
            source: 'Example News',
            date: '1 day ago',
            imageUrl: `${url}/article.jpg`,
          },
        ],
        news: [
          {
            title: 'News',
            link: `${url}/news`,
            source: 'Example News',
            snippet: 'News item',
            position: 1,
          },
        ],
        images: [
          {
            title: 'Beans',
            link: `${url}/beans`,
            imageUrl: `${url}/beans.jpg`,
            imageWidth: 640,
            thumbnailUrl: `${url}/beans-thumb.jpg`,
          },
        ],
        videos: [
          {
            title: 'Brew guide',
            link: `${url}/brew`,
            imageUrl: `${url}/brew.jpg`,
            duration: '3:09',
            channel: 'Example Roaster',
          },
        ],
        peopleAlsoAsk: [
          {
            question: 'How is coffee brewed?',
            snippet: 'It depends.',
            link: `${url}/how`,
          },
        ],
        relatedSearches: [{ query: 'coffee beans' }],
        knowledgeGraph: {
          title: 'Coffee',
          imageUrl: `${url}/coffee.png`,
          description: 'A drink brewed from roasted beans.',
          descriptionSource: 'Example',
          descriptionLink: url,
        },
        answerBox: {
          title: 'Coffee',
          snippet: 'A brewed drink',
          snippetHighlighted: ['brewed'],
          link: url,
        },
      },
    });
  });

  it('uses Search Index settings with safe search and without a date filter', async () => {
    process.env.SERPAPI_API_KEY = apiKey;
    process.env.SERPAPI_API_URL = `${url}/search`;
    process.env.SERPAPI_ENGINE = 'search_index';
    mockedAxios.get.mockResolvedValueOnce({
      data: {
        organic_results: [
          {
            title: 'Coffee',
            link: url,
            snippet: 'Brewed coffee',
            published_date: '2026-01-01',
          },
        ],
      },
    });
    const api = createSerpApiAPI(undefined, undefined, {
      gl: 'DE',
      maxResults: 150,
    });
    const result = await api.getSources({
      query: 'coffee',
      date: DATE_RANGE.PAST_24_HOURS,
      safeSearch: 2,
    });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      `${url}/search`,
      expect.objectContaining({
        params: {
          engine: 'search_index',
          q: 'coffee',
          api_key: apiKey,
          gl: 'de',
          num: 100,
          safe: 'active',
        },
      })
    );
    expect(result.data?.organic).toEqual([
      {
        title: 'Coffee',
        link: url,
        snippet: 'Brewed coffee',
        date: '2026-01-01',
      },
    ]);
  });

  it.each([
    {
      engine: 'google',
      safeSearch: 0,
      as_qdr: 'h',
      safeParams: { safe: 'off' },
    },
    { engine: 'google_light', safeSearch: 1, as_qdr: 'd', safeParams: {} },
  ] as const)(
    'maps past-hour and safe search for $engine',
    async ({ engine, safeSearch, as_qdr, safeParams }) => {
      mockedAxios.get.mockResolvedValueOnce({ data: {} });
      const api = createSerpApiAPI(apiKey, undefined, { engine });
      await api.getSources({
        query: 'coffee',
        date: DATE_RANGE.PAST_HOUR,
        safeSearch,
      });

      expect(mockedAxios.get).toHaveBeenCalledWith(
        endpoint,
        expect.objectContaining({
          params: {
            engine,
            q: 'coffee',
            api_key: apiKey,
            as_qdr,
            ...safeParams,
          },
        })
      );
    }
  );

  it('does not issue extra requests for missing media in an untyped search', async () => {
    mockedAxios.get.mockResolvedValueOnce({
      data: { organic_results: [{ link: url }] },
    });
    const api = createSerpApiAPI(apiKey, undefined, { engine: 'search_index' });
    const result = await api.getSources({
      query: 'coffee',
      images: true,
      videos: true,
      news: true,
    });

    expect(mockedAxios.get).toHaveBeenCalledTimes(1);
    const [[, config]] = mockedAxios.get.mock.calls;
    const params = (config?.params ?? {}) as Record<string, unknown>;
    expect(params.engine).toBe('search_index');
    expect(result.data?.organic).toEqual([{ link: url }]);
  });

  it.each([
    {
      type: 'images',
      engine: 'google_images_light',
      body: {
        images_results: [
          { original: 'x-raw-image://id', thumbnail: `${url}/image` },
        ],
      },
      expected: [{ imageUrl: `${url}/image` }],
    },
    {
      type: 'videos',
      engine: 'google_videos_light',
      body: { video_results: [{ link: `${url}/video` }] },
      expected: [{ link: `${url}/video` }],
    },
    {
      type: 'news',
      engine: 'google_news_light',
      body: { top_stories: [{ stories: [{ link: `${url}/news` }] }] },
      expected: [{ link: `${url}/news` }],
    },
  ] as const)(
    'routes a typed $type search directly to its native engine',
    async ({ type, engine, body, expected }) => {
      mockedAxios.get.mockResolvedValueOnce({ data: body });
      const api = createSerpApiAPI(apiKey, undefined, {
        engine: 'search_index',
      });
      const result = await api.getSources({ query: 'coffee', type });

      expect(mockedAxios.get).toHaveBeenCalledTimes(1);
      expect(mockedAxios.get).toHaveBeenCalledWith(
        endpoint,
        expect.objectContaining({
          params: { engine, q: 'coffee', api_key: apiKey },
        })
      );
      expect(result.data?.[type]).toMatchObject(expected);
    }
  );

  const emptyMessage = 'Google hasn\'t returned any results for this query.';
  it.each([
    { organic_results_state: 'Fully empty', error: emptyMessage },
    { search_information: { organic_results_state: 'Fully empty' } },
    { search_metadata: { status: 'Success' }, error: emptyMessage },
  ])('treats genuine empty responses as success (%j)', async (data) => {
    mockedAxios.get.mockResolvedValueOnce({ data });

    expect(
      await createSerpApiAPI(apiKey).getSources({ query: 'coffee' })
    ).toEqual({
      success: true,
      data: { organic: [] },
    });
  });

  it.each([
    [
      {
        search_metadata: { status: 'Error' },
        organic_results_state: 'Fully empty',
      },
      'SerpApi search failed.',
    ],
    [
      { error: 'Invalid engine', organic_results_state: 'Fully empty' },
      'Invalid engine',
    ],
    [{ error: emptyMessage }, emptyMessage],
  ])('preserves HTTP 200 API failures (%j)', async (data, error) => {
    mockedAxios.get.mockResolvedValueOnce({ data });

    expect(
      await createSerpApiAPI(apiKey).getSources({ query: 'coffee' })
    ).toEqual({
      success: false,
      error,
    });
  });
});

describe('SerpApi Extract', () => {
  it('warns and skips requests when the API key is missing', async () => {
    const scraper = createSerpApiScraper({ logger });
    const [, result] = await scraper.scrapeUrl(url);

    expect(logger.warn).toHaveBeenCalledWith(
      'SERPAPI_API_KEY is not set. Scraping will not work.'
    );
    expect(result).toEqual({
      success: false,
      error: 'SERPAPI_API_KEY is not set.',
    });
    expect(mockedAxios.get).not.toHaveBeenCalled();
  });

  it('uses the configured Extract URL and per-call tag filters to get JSON', async () => {
    process.env.SERPAPI_API_KEY = apiKey;
    mockedAxios.get.mockResolvedValueOnce({ data: { markdown } });
    const scraper = createSerpApiScraper({
      apiUrl: `${url}/extract`,
      includeTags: ['main'],
      excludeTags: ['aside', 'footer'],
      logger,
    });
    const [requestedUrl, result] = await scraper.scrapeUrl(url, {
      includeTags: ['p', 'h1'],
    });

    expect(mockedAxios.get).toHaveBeenCalledWith(
      `${url}/extract`,
      expect.objectContaining({
        params: {
          engine: 'extract',
          url,
          api_key: apiKey,
          include_tags: 'p,h1',
          exclude_tags: 'aside,footer',
        },
      })
    );
    expect(requestedUrl).toBe(url);
    expect(result).toEqual({ success: true, data: { content: markdown, url } });
    expect(scraper.extractContent(result)).toEqual([markdown, undefined]);
    expect(scraper.extractMetadata(result)).toEqual({ url });
  });

  it('uses the final URL and page information from a JSON Extract response', async () => {
    const finalUrl = `${url}/final`;
    const page = {
      title: 'Example',
      language: 'en',
    };
    mockedAxios.get.mockResolvedValueOnce({
      data: {
        markdown,
        search_metadata: { status: 'Success' },
        page_information: { ...page, final_url: finalUrl },
      },
    });
    const scraper = createSerpApiScraper({ apiKey, logger });
    const [, result] = await scraper.scrapeUrl(url);

    expect(result).toEqual({
      success: true,
      data: { content: markdown, ...page, url: finalUrl },
    });
    expect(scraper.extractContent(result)).toEqual([markdown, undefined]);
    expect(scraper.extractMetadata(result)).toEqual({ ...page, url: finalUrl });
  });

  it('reports responses without content as failures', async () => {
    mockedAxios.get.mockResolvedValueOnce({ data: { markdown: '  \n' } });
    const scraper = createSerpApiScraper({ apiKey, logger });
    const [, result] = await scraper.scrapeUrl(url);

    expect(result).toEqual({
      success: false,
      error: 'SerpApi Extract returned no content.',
    });
    expect(scraper.extractContent(result)).toEqual(['', undefined]);
  });

  it('keeps each requested URL paired with its own batch result', async () => {
    const missing = `${url}/missing`;
    mockedAxios.get
      .mockResolvedValueOnce({ data: { markdown } })
      .mockResolvedValueOnce({ data: { error: 'Page not found' } });
    const scraper = createSerpApiScraper({ apiKey, logger });
    const results = await scraper.scrapeUrls([url, missing]);

    expect(results).toEqual([
      [url, { success: true, data: { content: markdown, url } }],
      [missing, { success: false, error: 'Page not found' }],
    ]);
  });

  describe('rate limiting', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    it('retries a 429 and gives the next attempt only the remaining timeout', async () => {
      mockedAxios.get
        .mockRejectedValueOnce(httpError(429, { 'retry-after': '1' }))
        .mockResolvedValueOnce({ data: { markdown } });
      const scraper = createSerpApiScraper({ apiKey, logger, timeout: 5000 });
      const pending = scraper.scrapeUrl(url);

      await jest.advanceTimersByTimeAsync(999);
      expect(mockedAxios.get).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(1);
      const [, result] = await pending;

      expect(
        mockedAxios.get.mock.calls.map(([, config]) => config?.timeout)
      ).toEqual([5000, 4000]);
      expect(scraper.extractContent(result)).toEqual([markdown, undefined]);
    });

    it('skips a retry when Retry-After would exceed the deadline', async () => {
      mockedAxios.get.mockRejectedValueOnce(
        httpError(429, { 'retry-after': '3' })
      );
      const scraper = createSerpApiScraper({ apiKey, logger });
      const pending = scraper.scrapeUrl(url, { timeout: 2500 });
      await jest.runAllTimersAsync();
      const [, result] = await pending;

      expect(result).toMatchObject({
        success: false,
        error: expect.stringContaining('429'),
      });
      expect(mockedAxios.get).toHaveBeenCalledTimes(1);
    });

    it('gives up after two retries even when the deadline allows more', async () => {
      mockedAxios.get.mockRejectedValue(httpError(429));
      const scraper = createSerpApiScraper({ apiKey, logger });
      const pending = scraper.scrapeUrl(url);
      await jest.runAllTimersAsync();
      const [, result] = await pending;

      expect(result).toMatchObject({
        success: false,
        error: expect.stringContaining('429'),
      });
      expect(mockedAxios.get).toHaveBeenCalledTimes(3);
    });
  });
});

describe('SerpApi credential redaction', () => {
  const key = 'sentinel/key+value';
  const encodedKey = encodeURIComponent(key);
  const params = new URLSearchParams({ api_key: key, q: 'coffee' });
  const details = `key ${key}; URL ${endpoint}?${params}; encoded key ${encodedKey}`;

  it.each(['HTTP 401', 'network failure', 'HTTP 200 API error'])(
    'redacts keys from %s for search and Extract',
    async (kind) => {
      if (kind === 'HTTP 200 API error') {
        mockedAxios.get.mockResolvedValue({
          data: { error: `${kind}: ${details}` },
        });
      } else {
        const error = kind === 'HTTP 401' ? httpError(401) : new Error();
        error.message = `${kind}: ${details}`;
        error.cause = new Error(`Unredacted nested cause ${key}`);
        mockedAxios.get.mockRejectedValue(error);
      }
      const search = await createSerpApiAPI(key).getSources({
        query: 'coffee',
      });
      const [, scrape] = await createSerpApiScraper({
        apiKey: key,
        logger,
      }).scrapeUrl(url);

      for (const result of [search, scrape]) {
        expect(result).toMatchObject({
          success: false,
          error: expect.stringContaining(kind),
        });
        expect(result.error).toContain('key [REDACTED];');
        expect(result.error).toContain('api_key=[REDACTED]&q=coffee');
        expect(result.error).toContain('encoded key [REDACTED]');
        expect(JSON.stringify(result)).not.toContain(key);
        expect(JSON.stringify(result)).not.toContain(encodedKey);
      }
      const logs = JSON.stringify([
        jest.mocked(logger.debug).mock.calls,
        jest.mocked(logger.error).mock.calls,
      ]);
      expect(logs).not.toContain(key);
      expect(logs).not.toContain(encodedKey);
    }
  );
});
