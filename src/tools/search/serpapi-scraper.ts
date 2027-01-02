import axios from 'axios';
import type { SerpApiResponse } from './serpapi-search';
import type * as t from './types';
import {
  redactSerpApiError,
  SERPAPI_API_URL,
  SERPAPI_TIMEOUT,
} from './serpapi-search';
import { createDefaultLogger } from './utils';

const MAX_RATE_LIMIT_RETRIES = 2;
const DEFAULT_RETRY_DELAY_MS = 1000;
const MAX_RETRY_DELAY_MS = 3000;

interface ExtractResponse extends SerpApiResponse {
  markdown?: string;
  page_information?: { title?: string; final_url?: string; language?: string };
}

type ExtractFetchResult =
  | { ok: true; data: ExtractResponse }
  | { ok: false; error: string };

function getRetryDelayMs(error: unknown): number | undefined {
  if (!axios.isAxiosError(error) || error.response?.status !== 429) {
    return undefined;
  }
  const retryAfterSeconds = Number(error.response.headers['retry-after']);
  return Number.isFinite(retryAfterSeconds) && retryAfterSeconds >= 0
    ? Math.min(retryAfterSeconds * 1000, MAX_RETRY_DELAY_MS)
    : DEFAULT_RETRY_DELAY_MS;
}

export class SerpApiScraper implements t.BaseScraper {
  private apiKey: string;
  private apiUrl: string;
  private timeout: number;
  private includeTags?: string[];
  private excludeTags?: string[];
  private logger: t.Logger;
  private httpAgent?: t.HttpAgent;
  private httpsAgent?: t.HttpsAgent;

  constructor(config: t.SerpApiScraperConfig = {}) {
    this.apiKey = config.apiKey ?? process.env.SERPAPI_API_KEY ?? '';
    this.apiUrl =
      config.apiUrl ?? process.env.SERPAPI_API_URL ?? SERPAPI_API_URL;
    this.timeout = config.timeout ?? SERPAPI_TIMEOUT;
    this.includeTags = config.includeTags;
    this.excludeTags = config.excludeTags;
    this.logger = config.logger ?? createDefaultLogger();
    this.httpAgent = config.httpAgent;
    this.httpsAgent = config.httpsAgent;
    if (this.apiKey.trim() === '') {
      this.logger.warn('SERPAPI_API_KEY is not set. Scraping will not work.');
    }
  }

  private async fetchPage(
    params: Record<string, string>,
    timeout: number
  ): Promise<ExtractFetchResult> {
    const deadline = timeout > 0 ? Date.now() + timeout : Infinity;
    for (let attempt = 0; ; attempt++) {
      try {
        const { data } = await axios.get<ExtractResponse>(this.apiUrl, {
          params,
          timeout:
            deadline === Infinity ? 0 : Math.max(1, deadline - Date.now()),
          httpAgent: this.httpAgent,
          httpsAgent: this.httpsAgent,
        });
        return { ok: true, data };
      } catch (error) {
        const delayMs = getRetryDelayMs(error);
        if (
          delayMs != null &&
          attempt < MAX_RATE_LIMIT_RETRIES &&
          Date.now() + delayMs < deadline
        ) {
          this.logger.debug(
            `SerpApi Extract rate limited (429), retrying in ${delayMs} ms`
          );
          const { promise, resolve } = Promise.withResolvers<void>();
          setTimeout(resolve, delayMs);
          await promise;
          if (Date.now() < deadline) {
            continue;
          }
        }
        const message = error instanceof Error ? error.message : String(error);
        return {
          ok: false,
          error: `SerpApi Extract request failed: ${redactSerpApiError(message, params.api_key)}`,
        };
      }
    }
  }

  async scrapeUrl(
    url: string,
    options: t.SerpApiScrapeOptions = {}
  ): Promise<[string, t.SerpApiScrapeResponse]> {
    const apiKey = this.apiKey;
    if (apiKey.trim() === '') {
      return [url, { success: false, error: 'SERPAPI_API_KEY is not set.' }];
    }
    if (url.trim() === '') {
      return [url, { success: false, error: 'URL cannot be empty' }];
    }

    const params: Record<string, string> = {
      engine: 'extract',
      url,
      api_key: apiKey,
    };
    const includeTags = options.includeTags ?? this.includeTags;
    const excludeTags = options.excludeTags ?? this.excludeTags;
    if (includeTags != null && includeTags.length > 0) {
      params.include_tags = includeTags.join(',');
    }
    if (excludeTags != null && excludeTags.length > 0) {
      params.exclude_tags = excludeTags.join(',');
    }

    const result = await this.fetchPage(
      params,
      options.timeout ?? this.timeout
    );
    if (!result.ok) {
      return [url, { success: false, error: result.error }];
    }
    const {
      markdown,
      page_information: page,
      search_metadata,
      error,
    } = result.data;
    const upstreamError = error?.trim() ?? '';
    if (search_metadata?.status === 'Error' || upstreamError !== '') {
      return [
        url,
        {
          success: false,
          error: redactSerpApiError(
            upstreamError === '' ? 'SerpApi Extract failed.' : upstreamError,
            apiKey
          ),
        },
      ];
    }
    if (markdown == null || markdown.trim() === '') {
      return [
        url,
        { success: false, error: 'SerpApi Extract returned no content.' },
      ];
    }
    return [
      url,
      {
        success: true,
        data: {
          content: markdown,
          title: page?.title,
          url: page?.final_url ?? url,
          language: page?.language,
        },
      },
    ];
  }

  async scrapeUrls(
    urls: string[],
    options: t.SerpApiScrapeOptions = {}
  ): Promise<Array<[string, t.SerpApiScrapeResponse]>> {
    return Promise.all(urls.map((url) => this.scrapeUrl(url, options)));
  }

  extractContent(
    response: t.SerpApiScrapeResponse
  ): [string, undefined | t.References] {
    return [response.success ? (response.data?.content ?? '') : '', undefined];
  }

  extractMetadata(response: t.SerpApiScrapeResponse): t.GenericScrapeMetadata {
    if (!response.success || response.data == null) {
      return {};
    }
    const { title, url, language } = response.data;
    return { title, url, language };
  }
}

export const createSerpApiScraper = (
  config: t.SerpApiScraperConfig = {}
): SerpApiScraper => new SerpApiScraper(config);
