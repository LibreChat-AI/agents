import axios from 'axios';
import type * as t from './types';
import { DATE_RANGE } from './schema';

const DEFAULT_TINYFISH_TIMEOUT = 15000;
const TINYFISH_DEFAULT_SEARCH_URL = 'https://api.search.tinyfish.ai';

/** TinyFish returns one page of ranked results per request and has no
 * result-count parameter, so the count is applied client-side. */
const TINYFISH_MAX_RESULTS = 20;

/** `recency_minutes` accepts 1..5,256,000. A month is taken as 30 days and a
 * year as 365, matching what the other providers' relative ranges mean. */
const TINYFISH_RECENCY_MINUTES: Record<DATE_RANGE, number> = {
  [DATE_RANGE.PAST_HOUR]: 60,
  [DATE_RANGE.PAST_24_HOURS]: 60 * 24,
  [DATE_RANGE.PAST_WEEK]: 60 * 24 * 7,
  [DATE_RANGE.PAST_MONTH]: 60 * 24 * 30,
  [DATE_RANGE.PAST_YEAR]: 60 * 24 * 365,
};

/** The tool schema asks the model for codes like "us" or "uk"; TinyFish takes
 * ISO 3166-1 alpha-2 country codes, where the United Kingdom is "GB". */
const TINYFISH_COUNTRY_ALIASES: Partial<Record<string, string>> = {
  UK: 'GB',
};

const normalizeTinyFishCountry = (country?: string): string | undefined => {
  if (country == null) {
    return undefined;
  }
  const code = country.trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(code)) {
    return undefined;
  }
  return TINYFISH_COUNTRY_ALIASES[code] ?? code;
};

const getHostname = (link: string): string => {
  try {
    return new URL(link).hostname;
  } catch {
    return link;
  }
};

export const createTinyFishAPI = (
  apiKey?: string,
  apiUrl?: string,
  options?: t.TinyFishSearchOptions
): {
  getSources: (params: t.GetSourcesParams) => Promise<t.SearchResult>;
} => {
  const config = {
    apiKey: apiKey ?? process.env.TINYFISH_API_KEY,
    apiUrl:
      apiUrl ?? process.env.TINYFISH_SEARCH_URL ?? TINYFISH_DEFAULT_SEARCH_URL,
    timeout: options?.timeout ?? DEFAULT_TINYFISH_TIMEOUT,
  };

  if (config.apiKey == null || config.apiKey === '') {
    throw new Error('TINYFISH_API_KEY is required for TinyFish Search API');
  }

  const headers = { 'X-API-Key': config.apiKey };

  const getSources = async ({
    query,
    date,
    country,
    numResults = 8,
    type,
    news,
  }: t.GetSourcesParams): Promise<t.SearchResult> => {
    if (!query.trim()) {
      return { success: false, error: 'Query cannot be empty' };
    }

    try {
      const isNews = news === true || type === 'news';
      const params: t.TinyFishSearchParams = { query };

      const location = normalizeTinyFishCountry(country ?? options?.location);
      if (location != null) {
        params.location = location;
      }
      if (options?.language != null && options.language !== '') {
        params.language = options.language;
      }
      if (
        options?.includeDomains != null &&
        options.includeDomains.length > 0
      ) {
        params.include_domains = options.includeDomains.join(',');
      }
      if (
        options?.excludeDomains != null &&
        options.excludeDomains.length > 0
      ) {
        params.exclude_domains = options.excludeDomains.join(',');
      }
      if (isNews) {
        params.domain_type = 'news';
      }
      if (date != null) {
        params.recency_minutes = TINYFISH_RECENCY_MINUTES[date];
      }

      const response = await axios.get<t.TinyFishSearchResponse>(
        config.apiUrl,
        {
          params,
          headers,
          timeout: config.timeout,
          httpAgent: options?.httpAgent,
          httpsAgent: options?.httpsAgent,
        }
      );

      const maxResults = Math.min(
        Math.max(1, options?.maxResults ?? numResults),
        TINYFISH_MAX_RESULTS
      );
      const rawResults = Array.isArray(response.data.results)
        ? response.data.results
          .filter((result) => result.url != null && result.url !== '')
          .slice(0, maxResults)
        : [];

      if (isNews) {
        const newsResults: t.NewsResult[] = rawResults.map((result, i) => ({
          title: result.title ?? '',
          link: result.url ?? '',
          snippet: result.snippet ?? '',
          date: result.date,
          source:
            result.publisher ??
            result.site_name ??
            getHostname(result.url ?? ''),
          imageUrl: result.thumbnail_url,
          position: result.position ?? i + 1,
        }));
        return {
          success: true,
          data: { organic: [], topStories: [], news: newsResults },
        };
      }

      const organic: t.OrganicResult[] = rawResults.map((result, i) => ({
        position: result.position ?? i + 1,
        title: result.title ?? '',
        link: result.url ?? '',
        snippet: result.snippet ?? '',
        date: result.date,
      }));

      return { success: true, data: { organic, topStories: [] } };
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : String(error);
      return {
        success: false,
        error: `TinyFish Search API request failed: ${errorMessage}`,
      };
    }
  };

  return { getSources };
};
