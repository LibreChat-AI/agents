import axios from 'axios';
import type * as t from './types';
import { DATE_RANGE } from './schema';

export const SERPAPI_API_URL = 'https://serpapi.com/search.json';
export const SERPAPI_TIMEOUT = 15000;

const MEDIA_ENGINES = {
  images: 'google_images_light',
  videos: 'google_videos_light',
  news: 'google_news_light',
};
type MediaType = keyof typeof MEDIA_ENGINES;

export interface SerpApiResponse {
  error?: string;
  search_metadata?: { status?: string };
}

interface SearchRow {
  title?: string;
  link?: string;
  snippet?: string;
  date?: string;
  published_date?: string;
  position?: number;
}

interface MediaRow extends SearchRow {
  source?: string | { name?: string };
  thumbnail?: string;
}

interface StoryRow extends MediaRow {
  stories?: MediaRow[];
}

interface SerpApiSearchResponse extends SerpApiResponse {
  organic_results_state?: string;
  search_information?: { organic_results_state?: string };
  organic_results?: Array<
    SearchRow & {
      sitelinks?: {
        inline?: t.OrganicResult['sitelinks'];
        expanded?: t.OrganicResult['sitelinks'];
      };
    }
  >;
  top_stories?: StoryRow[];
  news_results?: MediaRow[];
  images_results?: Array<
    MediaRow & {
      original?: string;
      original_width?: number;
      original_height?: number;
      thumbnail_width?: number;
      thumbnail_height?: number;
      domain?: string;
      google_url?: string;
    }
  >;
  video_results?: VideoRow[];
  videos_results?: VideoRow[];
  related_questions?: t.PeopleAlsoAskResult[];
  related_searches?: Array<{ query?: string; text?: string }>;
  knowledge_graph?: {
    title?: string;
    type?: string;
    image?: string;
    thumbnail?: string;
    description?: string;
    source?: { name?: string; link?: string };
    attributes?: Record<string, string>;
    website?: string;
  };
  answer_box?: SearchRow & {
    answer?: string;
    result?: string;
    source_link?: string;
    snippet_highlighted_words?: string[];
  };
}

interface VideoRow extends MediaRow {
  duration?: string;
  channel?: string;
}

export function redactSerpApiError(message: string, apiKey: string): string {
  return message
    .replaceAll(encodeURIComponent(apiKey.toWellFormed()), '[REDACTED]')
    .replaceAll(apiKey, '[REDACTED]')
    .replace(/(api_key=)[^&\s]+/gi, '$1[REDACTED]');
}

function getSource(row: MediaRow): string | undefined {
  return typeof row.source === 'string' ? row.source : row.source?.name;
}

function toNews(row: MediaRow): t.NewsResult {
  return {
    title: row.title,
    link: row.link,
    snippet: row.snippet,
    source: getSource(row),
    date: row.date ?? row.published_date,
    imageUrl: row.thumbnail,
    position: row.position,
  };
}

function mapResults(
  body: SerpApiSearchResponse,
  limit: number,
  type?: MediaType
): t.SearchResultData {
  const organic: t.OrganicResult[] = [];
  for (const row of body.organic_results ?? []) {
    if (row.link == null || row.link === '') {
      continue;
    }
    organic.push({
      title: row.title,
      link: row.link,
      snippet: row.snippet,
      position: row.position,
      date: row.date ?? row.published_date,
      sitelinks: row.sitelinks?.inline ?? row.sitelinks?.expanded,
    });
    if (organic.length >= limit) {
      break;
    }
  }

  const topStories: t.TopStoryResult[] = [];
  const news = body.news_results?.map(toNews) ?? [];
  for (const group of body.top_stories ?? []) {
    for (const row of group.stories ?? [group]) {
      if (row.link == null || row.link === '') {
        continue;
      }
      if (type === 'news') {
        news.push(toNews(row));
      } else {
        topStories.push({
          title: row.title,
          link: row.link,
          source: getSource(row),
          date: row.date ?? row.published_date,
          imageUrl: row.thumbnail,
        });
      }
    }
  }

  const images = body.images_results?.map(
    (row): t.ImageResult => ({
      title: row.title,
      link: row.link,
      imageUrl:
        row.original != null &&
        row.original !== '' &&
        !row.original.startsWith('x-raw-image://')
          ? row.original
          : row.thumbnail,
      imageWidth: row.original_width,
      imageHeight: row.original_height,
      thumbnailUrl: row.thumbnail,
      thumbnailWidth: row.thumbnail_width,
      thumbnailHeight: row.thumbnail_height,
      source: getSource(row),
      domain: row.domain,
      googleUrl: row.google_url,
      position: row.position,
    })
  );
  const videos = (body.video_results ?? body.videos_results)?.map(
    (row): t.VideoResult => ({
      title: row.title,
      link: row.link,
      snippet: row.snippet,
      imageUrl: row.thumbnail,
      duration: row.duration,
      source: getSource(row),
      channel: row.channel,
      date: row.date ?? row.published_date,
      position: row.position,
    })
  );
  const graph = body.knowledge_graph;
  const answer = body.answer_box;
  const relatedSearches: t.RelatedSearches = [];
  for (const row of body.related_searches ?? []) {
    const query = row.query ?? row.text;
    if (query != null && query !== '') {
      relatedSearches.push({ query });
    }
  }

  return {
    organic,
    topStories,
    news,
    images: images ?? [],
    videos: videos ?? [],
    peopleAlsoAsk: body.related_questions?.map(
      ({ question, snippet, title, link }) => ({
        question,
        snippet,
        title,
        link,
      })
    ),
    relatedSearches,
    knowledgeGraph: graph && {
      title: graph.title,
      type: graph.type,
      imageUrl: graph.image ?? graph.thumbnail,
      description: graph.description,
      descriptionSource: graph.source?.name,
      descriptionLink: graph.source?.link,
      attributes: graph.attributes,
      website: graph.website,
    },
    answerBox: answer && {
      title: answer.title,
      snippet: answer.snippet ?? answer.answer ?? answer.result,
      snippetHighlighted: answer.snippet_highlighted_words,
      link: answer.link ?? answer.source_link,
      date: answer.date,
    },
  };
}

export const createSerpApiAPI = (
  apiKey?: string,
  apiUrl?: string,
  options?: t.SerpApiSearchOptions
): {
  getSources: (params: t.GetSourcesParams) => Promise<t.SearchResult>;
} => {
  const resolvedKey = apiKey ?? process.env.SERPAPI_API_KEY;
  const resolvedUrl = apiUrl ?? process.env.SERPAPI_API_URL ?? SERPAPI_API_URL;
  const engine =
    options?.engine ?? process.env.SERPAPI_ENGINE ?? 'google_light';

  const getSources = async ({
    query,
    date,
    country,
    numResults = 8,
    safeSearch,
    type,
  }: t.GetSourcesParams): Promise<t.SearchResult> => {
    if (resolvedKey == null || resolvedKey.trim() === '') {
      return { success: false, error: 'SERPAPI_API_KEY is not set.' };
    }
    if (query.trim() === '') {
      return { success: false, error: 'Query cannot be empty' };
    }

    const limit = Math.min(Math.max(1, options?.maxResults ?? numResults), 100);
    const media = type === 'search' ? undefined : type;
    const selectedEngine = media == null ? engine : MEDIA_ENGINES[media];
    const gl = (
      country != null && country !== '' ? country : options?.gl
    )?.toLowerCase();
    const hl = options?.hl;
    const params: Record<string, string | number> = {
      engine: selectedEngine,
      q: query,
      api_key: resolvedKey,
    };
    if (gl != null && gl !== '') {
      params.gl = gl;
    }
    if (hl != null && hl !== '') {
      params.hl = hl;
    }
    if (selectedEngine === 'search_index') {
      params.num = limit;
    } else if (date != null) {
      params.as_qdr =
        selectedEngine === 'google_light' && date === DATE_RANGE.PAST_HOUR
          ? DATE_RANGE.PAST_24_HOURS
          : date;
    }
    if (safeSearch === 0) {
      params.safe = 'off';
    } else if (safeSearch === 2) {
      params.safe = 'active';
    }

    try {
      const { data } = await axios.get<SerpApiSearchResponse>(resolvedUrl, {
        params,
        timeout: options?.timeout ?? SERPAPI_TIMEOUT,
        httpAgent: options?.httpAgent,
        httpsAgent: options?.httpsAgent,
      });
      const status = data.search_metadata?.status;
      const upstreamError = data.error?.trim() ?? '';
      const emptyState =
        data.organic_results_state === 'Fully empty' ||
        data.search_information?.organic_results_state === 'Fully empty';
      const noResultsMessage = /hasn['’]t returned any results/i.test(
        upstreamError
      );
      if (
        status !== 'Error' &&
        ((emptyState && (upstreamError === '' || noResultsMessage)) ||
          (status === 'Success' && noResultsMessage))
      ) {
        return { success: true, data: { organic: [] } };
      }
      if (status === 'Error' || upstreamError !== '') {
        return {
          success: false,
          error: redactSerpApiError(
            upstreamError === '' ? 'SerpApi search failed.' : upstreamError,
            resolvedKey
          ),
        };
      }
      return { success: true, data: mapResults(data, limit, media) };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return {
        success: false,
        error: `SerpApi search request failed: ${redactSerpApiError(message, resolvedKey)}`,
      };
    }
  };

  return { getSources };
};
