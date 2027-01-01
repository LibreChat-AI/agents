/** Longest a file search without ripgrep may take. */
export const SEARCH_LIMIT_MS = 5000;

export const SEARCH_LIMIT_NOTICE = `[results may be incomplete: the search stopped after ${SEARCH_LIMIT_MS / 1000} s. Narrow the path or glob, or simplify the pattern]`;
