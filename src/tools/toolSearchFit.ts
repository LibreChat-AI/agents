import type * as t from '@/types';
import { Constants } from '@/common';

/**
 * Splits one segment of letters and digits on case boundaries without
 * emitting artificial one-character acronym fragments.
 */
function splitCaseSegment(segment: string): string[] {
  const splitTokens = segment
    .replace(/([\p{Ll}\p{Nd}])(\p{Lu})/gu, '$1 $2')
    .replace(/(\p{Lu}+)(\p{Lu}\p{Ll})/gu, '$1 $2')
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);

  if (splitTokens.length < 2) return splitTokens;

  const mergedTokens: string[] = [];
  let prefix = '';
  for (const token of splitTokens) {
    if (token.length === 1) {
      prefix += token;
      continue;
    }
    mergedTokens.push(`${prefix}${token}`);
    prefix = '';
  }

  if (prefix && mergedTokens.length > 0) {
    mergedTokens[mergedTokens.length - 1] += prefix;
  }
  return mergedTokens.length > 0 ? mergedTokens : [prefix];
}

/** Latin letters and digits, or the letters of another script, with the marks on them. */
const WORD =
  /[\p{sc=Latin}\p{Nd}][\p{sc=Latin}\p{Nd}\p{M}]*|(?:(?!\p{sc=Latin})\p{L}\p{M}*)+/gu;

/**
 * Letters of Korean and of the scripts that put no spaces between words. They are in a group, so
 * that `split` returns them too: every second part is such a run.
 */
const UNSPACED_RUN =
  /((?:[\p{sc=Han}\p{scx=Hiragana}\p{scx=Katakana}\p{sc=Thai}\p{sc=Lao}\p{sc=Khmer}\p{sc=Myanmar}\p{sc=Hangul}](?<=\p{L})\p{M}*)+)/u;

/** Finds words with a dictionary, which is the same one for every locale. */
const WORD_SEGMENTER = new Intl.Segmenter(undefined, { granularity: 'word' });

/** Korean ties particles to its words, so a run with Hangul becomes pairs of syllables. */
function splitUnspacedRun(run: string): string[] {
  if (!/\p{sc=Hangul}/u.test(run)) {
    return Array.from(WORD_SEGMENTER.segment(run), ({ segment }) => segment);
  }
  const syllables = Array.from(run);
  if (syllables.length < 2) return syllables;
  return syllables.slice(1).map((syllable, i) => `${syllables[i]}${syllable}`);
}

/**
 * Tokenizes a string into lowercase words of any script for BM25.
 * Splits camelCase, underscores, and everything that is no letter or digit for consistent matching.
 * @param text - The text to tokenize
 * @returns Array of lowercase tokens
 */
export function tokenize(text: string): string[] {
  return text
    .normalize('NFC')
    .split(UNSPACED_RUN)
    .flatMap((part, i) =>
      i % 2 === 1
        ? splitUnspacedRun(part)
        : (part.match(WORD) ?? []).flatMap(splitCaseSegment)
    );
}

/** Words that say nothing about which tool is meant. */
const FILLER_WORDS = new Set(
  (
    'a all an and any are as at be but by can could do does every for from has have how i if in ' +
    'into is it its let lets like me my need new now of on one or our please so some something ' +
    'that the their them then there these this to tool tools up us use using want was we what ' +
    'when where which who why will with would you your'
  ).split(' ')
);

/** Verbs that many tools share; they tell two tools of one kind apart, not one kind from another. */
const COMMON_VERBS = new Set(
  (
    'add check create delete edit execute fetch find get list look make open read remove ' +
    'retrieve run save search see select set show update view write'
  ).split(' ')
);

/** How much a word counts next to a rare word of the task itself, which counts 1. */
const WORD_WEIGHT = { verb: 0.3, server: 0.3 } as const;
/** How much of a query word a hit in the description or the parameters covers; a name hit covers 1. */
const DETAIL_COVERAGE = 0.7;

/** The share of the query a tool has to cover to be loaded, unless the host sets another. */
export const DEFAULT_MIN_COVERAGE = 0.15;
/** From here on a match is good enough to load beside others, and without a warning. */
const GOOD_COVERAGE = 0.25;
/** How many tools a search names, counting a weak match that it loads. */
const MAX_NAMED = 3;

/** The shortest query word that matches the start of a longer one, as `repo` in `repository`. */
const MIN_PREFIX_LENGTH = 4;

const SUFFIXES = ['ation', 'ate', 'ing', 'ion', 'ed', 'or', 'er', 'e'] as const;

/** Reduces the forms of a word to one, so that `navigation` matches `navigate`. */
function stem(word: string): string {
  let base = word;
  if (base.length > 3) {
    if (base.endsWith('ies')) {
      base = `${base.slice(0, -3)}y`;
    } else if (/(?:ch|sh|ss|x)es$/.test(base)) {
      base = base.slice(0, -2);
    } else if (/[^su]s$/.test(base)) {
      base = base.slice(0, -1);
    }
  }
  for (const suffix of SUFFIXES) {
    if (base.endsWith(suffix) && base.length - suffix.length >= 3) {
      return base.slice(0, -suffix.length);
    }
  }
  return base;
}

const COMMON_VERB_STEMS = new Set(Array.from(COMMON_VERBS, stem));

const stems = (text: string): Set<string> => new Set(tokenize(text).map(stem));

interface QueryWord {
  word: string;
  stem: string;
}

/** The query's words without repeats and fillers; a query of fillers only keeps them. */
function readQueryWords(query: string): QueryWord[] {
  const tokens = tokenize(query);
  const telling = tokens.filter((token) => !FILLER_WORDS.has(token));
  const byStem = new Map<string, QueryWord>();
  for (const word of telling.length > 0 ? telling : tokens) {
    const key = stem(word);
    if (!byStem.has(key)) {
      byStem.set(key, { word, stem: key });
    }
  }
  return Array.from(byStem.values());
}

function matches(query: QueryWord, words: ReadonlySet<string>): boolean {
  if (words.has(query.stem)) return true;
  if (query.word.length < MIN_PREFIX_LENGTH) return false;
  for (const word of words) {
    if (word.startsWith(query.word)) return true;
  }
  return false;
}

/**
 * How much of the query each tool covers by itself, from 0 to 1. A ranking cannot tell: its best
 * hit is the best one even when no tool does what the query asks for.
 * Latin words and numbers also count without the rest of the query, and the better share holds: a
 * tool described in English cannot cover the words of another script.
 *
 * @param tools - The tools that were searched
 * @param query - The search query
 * @param fields - Which fields were searched
 * @returns One share per tool, in the order of `tools`
 */
export function getQueryCoverage(
  tools: readonly t.ToolMetadata[],
  query: string,
  fields: readonly string[]
): number[] {
  const inName = fields.includes('name');
  const inDescription = fields.includes('description');
  const inParameters = fields.includes('parameters');
  const documents = tools.map((tool) => {
    const delimiter = tool.name.indexOf(Constants.MCP_DELIMITER);
    const baseName =
      delimiter === -1 ? tool.name : tool.name.slice(0, delimiter);
    /** With `mcp` in front, which is part of how a server is named. */
    const serverName = tool.name.slice(baseName.length);
    const details = [
      inDescription ? tool.description : '',
      ...(inParameters ? Object.keys(tool.parameters?.properties ?? {}) : []),
    ];
    return {
      name: stems(inName ? baseName : ''),
      server: stems(inName ? serverName : ''),
      details: stems(details.join(' ')),
    };
  });

  const covered = new Array<number>(tools.length).fill(0);
  const coveredInLatin = new Array<number>(tools.length).fill(0);
  let total = 0;
  let totalInLatin = 0;
  for (const queryWord of readQueryWords(query)) {
    let count = 0;
    let namesServer = false;
    const shares: number[] = [];
    for (const { name, server, details } of documents) {
      const inServer = matches(queryWord, server);
      namesServer ||= inServer;
      let share = 0;
      if (inServer || matches(queryWord, name)) {
        share = 1;
      } else if (matches(queryWord, details)) {
        share = DETAIL_COVERAGE;
      }
      count += share > 0 ? 1 : 0;
      shares.push(share);
    }
    /** Rare among these tools counts more; a word that no tool has counts most. */
    let weight = Math.log(1 + (tools.length - count + 0.5) / (count + 0.5));
    if (COMMON_VERB_STEMS.has(queryWord.stem)) {
      weight *= WORD_WEIGHT.verb;
    } else if (namesServer) {
      weight *= WORD_WEIGHT.server;
    }
    const isLatin = /[\p{sc=Latin}\p{Nd}]/u.test(queryWord.word);
    total += weight;
    totalInLatin += isLatin ? weight : 0;
    shares.forEach((share, i) => {
      covered[i] += share * weight;
      coveredInLatin[i] += isLatin ? share * weight : 0;
    });
  }
  return covered.map((weight, i) =>
    Math.max(
      total > 0 ? weight / total : 0,
      totalInLatin > 0 ? coveredInLatin[i] / totalInLatin : 0
    )
  );
}

export interface ToolCandidate {
  name: string;
  coverage: number;
  /** Loaded whatever it covers, as a tool that the query names. */
  certain?: boolean;
}

export interface ToolSelection {
  /** Names of the tools to load, in the order of the candidates. */
  load: Set<string>;
  /** Set when no candidate is a good match. */
  fit?: 'weak' | 'none';
  /** The closest of the tools that are not loaded; empty when a good match is. */
  related: string[];
}

/** 2 for a good match, 1 for a weak one, 0 for one that is not loaded. */
export function gradeCandidate(
  { certain, coverage }: ToolCandidate,
  minCoverage: number = DEFAULT_MIN_COVERAGE
): 0 | 1 | 2 {
  if (certain === true || coverage >= Math.max(minCoverage, GOOD_COVERAGE)) {
    return 2;
  }
  return coverage >= minCoverage ? 1 : 0;
}

/**
 * Decides which of the ranked candidates to load: every good match; failing that the best weak one;
 * failing that none.
 *
 * @param candidates - The matches of a search, best first
 * @param others - Tools the search did not match, which can still be among the closest
 * @param minCoverage - The share of the query a tool has to cover to be loaded
 */
export function selectFitting(
  candidates: readonly ToolCandidate[],
  others: readonly ToolCandidate[],
  minCoverage: number = DEFAULT_MIN_COVERAGE
): ToolSelection {
  const load = new Set<string>();
  const rest: ToolCandidate[] = [];
  let best: ToolCandidate | undefined;
  for (const candidate of candidates) {
    const grade = gradeCandidate(candidate, minCoverage);
    if (grade === 2) {
      load.add(candidate.name);
    } else if (grade === 1 && best == null) {
      best = candidate;
    } else if (candidate.coverage > 0) {
      rest.push(candidate);
    }
  }
  if (load.size > 0) {
    return { load, related: [] };
  }
  if (best != null) {
    load.add(best.name);
  }
  for (const other of others) {
    if (other.coverage > 0) {
      rest.push(other);
    }
  }
  return {
    load,
    fit: best != null ? 'weak' : 'none',
    related: rest
      .sort((a, b) => b.coverage - a.coverage)
      .slice(0, best != null ? MAX_NAMED - 1 : MAX_NAMED)
      .map(({ name }) => name),
  };
}
