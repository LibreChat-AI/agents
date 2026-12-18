import axios from 'axios';
import type * as t from './types';
import { createDefaultLogger } from './utils';

const DEFAULT_TINYFISH_SCRAPE_TIMEOUT = 30000;
const TINYFISH_DEFAULT_FETCH_URL = 'https://api.fetch.tinyfish.ai';

/** TinyFish Fetch accepts at most 10 URLs per request. */
const MAX_BATCH_SIZE = 10;

/** `per_url_timeout_ms` must be between 1 and 110000. */
const MAX_PER_URL_TIMEOUT_MS = 110000;

/** Time left for TinyFish to report a per-URL timeout in `errors[]` before the
 * HTTP request itself times out, so one slow page fails alone instead of
 * failing the whole batch. */
const PER_URL_TIMEOUT_HEADROOM_MS = 2000;

const getPerUrlTimeout = (timeout: number): number | undefined => {
  if (timeout <= 0) {
    return undefined;
  }
  const budget =
    timeout > PER_URL_TIMEOUT_HEADROOM_MS * 2
      ? timeout - PER_URL_TIMEOUT_HEADROOM_MS
      : timeout;
  return Math.min(Math.max(1, Math.floor(budget)), MAX_PER_URL_TIMEOUT_MS);
};

const normalizeUrlKey = (url: string): string => {
  try {
    const parsedUrl = new URL(url);
    parsedUrl.hash = '';
    if (parsedUrl.pathname.length > 1) {
      parsedUrl.pathname = parsedUrl.pathname.replace(/\/+$/, '');
    }
    return parsedUrl.toString();
  } catch {
    return url;
  }
};

const setByUrl = <T extends { url: string }>(
  map: Map<string, T>,
  entry: T
): void => {
  map.set(entry.url, entry);
  const normalizedUrl = normalizeUrlKey(entry.url);
  if (!map.has(normalizedUrl)) {
    map.set(normalizedUrl, entry);
  }
};

const getByUrl = <T>(map: Map<string, T>, url: string): T | undefined =>
  map.get(url) ?? map.get(normalizeUrlKey(url));

const nonEmpty = (value?: string | null): string | undefined =>
  value != null && value !== '' ? value : undefined;

const describeFetchError = (error: t.TinyFishFetchError): string =>
  error.status != null
    ? `TinyFish Fetch error: ${error.error} (HTTP ${error.status})`
    : `TinyFish Fetch error: ${error.error}`;

export class TinyFishScraper implements t.BaseScraper {
  private apiKey: string;
  private apiUrl: string;
  private timeout: number;
  private ttl: number | undefined;
  private logger: t.Logger;
  private httpAgent?: t.HttpAgent;
  private httpsAgent?: t.HttpsAgent;

  constructor(config: t.TinyFishScraperConfig = {}) {
    this.apiKey = config.apiKey ?? process.env.TINYFISH_API_KEY ?? '';
    this.apiUrl =
      config.apiUrl ??
      process.env.TINYFISH_FETCH_URL ??
      TINYFISH_DEFAULT_FETCH_URL;
    this.timeout = config.timeout ?? DEFAULT_TINYFISH_SCRAPE_TIMEOUT;
    this.ttl = config.ttl;
    this.httpAgent = config.httpAgent;
    this.httpsAgent = config.httpsAgent;
    this.logger = config.logger || createDefaultLogger();

    if (!this.apiKey) {
      this.logger.warn('TINYFISH_API_KEY is not set. Scraping will not work.');
    }
  }

  async scrapeUrl(
    url: string,
    options: t.TinyFishScrapeOptions = {}
  ): Promise<[string, t.TinyFishScrapeResponse]> {
    const results = await this.scrapeUrls([url], options);
    return results[0];
  }

  async scrapeUrls(
    urls: string[],
    options: t.TinyFishScrapeOptions = {}
  ): Promise<Array<[string, t.TinyFishScrapeResponse]>> {
    if (!this.apiKey) {
      return urls.map((url) => [
        url,
        { success: false, error: 'TINYFISH_API_KEY is not set' },
      ]);
    }

    const results = new Map<string, t.TinyFishScrapeResponse>();
    const toFetch: string[] = [];
    for (const url of urls) {
      if (!url || !url.trim()) {
        results.set(url, { success: false, error: 'URL cannot be empty' });
      } else if (!toFetch.includes(url)) {
        toFetch.push(url);
      }
    }

    const batches: string[][] = [];
    for (let i = 0; i < toFetch.length; i += MAX_BATCH_SIZE) {
      batches.push(toFetch.slice(i, i + MAX_BATCH_SIZE));
    }

    /** Each batch carries its own deadline, so batches run concurrently. */
    const batchResults = await Promise.all(
      batches.map((batch) => this.fetchBatch(batch, options))
    );
    for (const batch of batchResults) {
      for (const [url, response] of batch) {
        results.set(url, response);
      }
    }

    return urls.map((url) => [
      url,
      results.get(url) ?? {
        success: false,
        error: 'URL not found in TinyFish Fetch response',
      },
    ]);
  }

  private async fetchBatch(
    urls: string[],
    options: t.TinyFishScrapeOptions
  ): Promise<Array<[string, t.TinyFishScrapeResponse]>> {
    try {
      const timeout = options.timeout ?? this.timeout;
      const ttl = options.ttl ?? this.ttl;
      const payload: t.TinyFishFetchPayload = { urls, format: 'markdown' };
      if (ttl != null) {
        payload.ttl = ttl;
      }
      const perUrlTimeout = getPerUrlTimeout(timeout);
      if (perUrlTimeout != null) {
        payload.per_url_timeout_ms = perUrlTimeout;
      }

      const response = await axios.post<t.TinyFishFetchResponse>(
        this.apiUrl,
        payload,
        {
          headers: {
            'X-API-Key': this.apiKey,
            'Content-Type': 'application/json',
          },
          timeout,
          httpAgent: this.httpAgent,
          httpsAgent: this.httpsAgent,
        }
      );

      const successMap = new Map<string, t.TinyFishFetchResult>();
      const errorMap = new Map<string, t.TinyFishFetchError>();
      for (const result of response.data.results ?? []) {
        setByUrl(successMap, result);
      }
      for (const error of response.data.errors ?? []) {
        setByUrl(errorMap, error);
      }

      return urls.map((url): [string, t.TinyFishScrapeResponse] => {
        const result = getByUrl(successMap, url);
        if (result != null) {
          if (typeof result.text !== 'string' || result.text === '') {
            return [
              url,
              { success: false, error: 'TinyFish Fetch returned no content' },
            ];
          }
          return [
            url,
            {
              success: true,
              data: {
                content: result.text,
                title: nonEmpty(result.title),
                description: nonEmpty(result.description),
                language: nonEmpty(result.language),
                author: nonEmpty(result.author),
                publishedDate: nonEmpty(result.published_date),
                url: nonEmpty(result.final_url) ?? result.url,
              },
            },
          ];
        }

        const error = getByUrl(errorMap, url);
        return [
          url,
          {
            success: false,
            error:
              error != null
                ? describeFetchError(error)
                : 'URL not found in TinyFish Fetch response',
          },
        ];
      });
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : String(error);
      return urls.map((url) => [
        url,
        {
          success: false,
          error: `TinyFish Fetch API request failed: ${errorMessage}`,
        },
      ]);
    }
  }

  extractContent(
    response: t.TinyFishScrapeResponse
  ): [string, undefined | t.References] {
    if (!response.success || !response.data) {
      return ['', undefined];
    }
    /** Fetch returns clean markdown; link and image arrays are opt-in on the
     * API and not requested here, so there are no structured references. */
    return [response.data.content, undefined];
  }

  extractMetadata(response: t.TinyFishScrapeResponse): t.GenericScrapeMetadata {
    if (!response.success || !response.data) {
      return {};
    }
    const { title, description, language, author, publishedDate, url } =
      response.data;
    const metadata: t.GenericScrapeMetadata = {};
    if (title != null) {
      metadata.title = title;
    }
    if (description != null) {
      metadata.description = description;
    }
    if (language != null) {
      metadata.language = language;
    }
    if (author != null) {
      metadata.author = author;
    }
    if (publishedDate != null) {
      metadata.publishedTime = publishedDate;
    }
    if (url != null) {
      metadata.url = url;
    }
    return metadata;
  }
}

export const createTinyFishScraper = (
  config: t.TinyFishScraperConfig = {}
): TinyFishScraper => {
  return new TinyFishScraper(config);
};
