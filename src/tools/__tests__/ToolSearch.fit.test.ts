import vm from 'node:vm';
import fetch from 'node-fetch';
import type * as t from '@/types';
import { createToolSearch, performLocalSearch } from '../ToolSearch';

jest.mock('node-fetch', () => ({
  __esModule: true,
  default: jest.fn(),
}));

/** Runs the search script that the remote mode sends to the sandbox. */
function runScript(code: string): string {
  const lines: string[] = [];
  vm.runInNewContext(code, {
    console: { log: (line: string): number => lines.push(line) },
  });
  return lines.join('\n');
}

const NAMES: ReadonlyArray<readonly [string, string]> = [
  ['create_issue_mcp_github', 'Open a new issue in a repository'],
  ['list_commits_mcp_github', 'List the commits of a branch'],
  ['get_file_contents_mcp_github', 'Read a file or directory of a repository'],
  ['merge_pull_request_mcp_github', 'Merge a pull request'],
  ['list_projects_mcp_linear', 'List the projects of the workspace'],
  ['list_issue_statuses_mcp_linear', 'List the statuses an issue can have'],
  ['create_attachment_mcp_linear', 'Attach a link to an issue'],
  ['get_team_mcp_linear', 'Read the details of a team'],
];
const BROWSER: ReadonlyArray<readonly [string, string]> = [
  ['browser_navigate_mcp_playwright', 'Open a URL'],
  ['browser_click_mcp_playwright', 'Click an element on the page'],
  ['browser_take_screenshot_mcp_playwright', 'Take a picture of the page'],
];

const createTools = (
  entries: ReadonlyArray<readonly [string, string]>
): t.ToolMetadata[] =>
  entries.map(([name, description]) => ({ name, description }));

const createRegistry = (
  entries: ReadonlyArray<readonly [string, string]>
): t.LCToolRegistry =>
  new Map(
    entries.map(([name, description]) => [
      name,
      { name, description, defer_loading: true },
    ])
  );

const search = (
  query: string,
  entries = NAMES,
  minCoverage?: number
): t.ToolSearchResponse =>
  performLocalSearch(
    createTools(entries),
    query,
    ['name', 'description'],
    5,
    minCoverage
  );

const loaded = (response: t.ToolSearchResponse): string[] =>
  response.tool_references.map(({ tool_name }) => tool_name);

interface Answer {
  found: number;
  result?: string;
  tools: Array<{ name: string }>;
  possibly_related?: { names: string[]; note: string };
}

async function ask(
  mode: t.ToolSearchMode,
  query: string,
  params: t.ToolSearchParams = {}
): Promise<{ answer: Answer; loads: string[]; raw: string }> {
  const [raw, artifact] = (await createToolSearch({
    mode,
    toolRegistry: createRegistry(NAMES),
    baseUrl: 'http://sandbox.test',
    ...params,
  }).func({ query })) as [string, t.ToolSearchArtifact];
  return {
    raw,
    answer: JSON.parse(raw) as Answer,
    loads: artifact.tool_references.map(({ tool_name }) => tool_name),
  };
}

beforeEach(() => {
  (fetch as unknown as jest.Mock).mockImplementation(
    async (_url: string, init: { body: string }) => ({
      ok: true,
      json: async () => ({
        stdout: runScript((JSON.parse(init.body) as { code: string }).code),
      }),
    })
  );
});

describe('performLocalSearch: a match has to be good on its own', () => {
  it.each([
    'browser navigate click screenshot',
    'open a web page in the browser and take a screenshot',
    'create_worktree remove_worktree',
    'send an email to the customer about the outage',
  ])('loads nothing when no tool does it: %s', (query) => {
    expect(loaded(search(query))).toEqual([]);
  });

  it.each([
    ['browser navigate click screenshot', 'browser_navigate_mcp_playwright'],
    [
      'open a web page in the browser and take a screenshot',
      'browser_take_screenshot_mcp_playwright',
    ],
    ['merge pull requests', 'merge_pull_request_mcp_github'],
    ['commits of the main branch', 'list_commits_mcp_github'],
    ['which statuses can an issue have', 'list_issue_statuses_mcp_linear'],
    ['read file contents from the repo', 'get_file_contents_mcp_github'],
  ])('still loads the tool that does it: %s', (query, name) => {
    expect(loaded(search(query, [...NAMES, ...BROWSER]))).toContain(name);
  });

  it.each([
    ['merge_pull_request_mcp_github', 'merge_pull_request_mcp_github'],
    ['merge_pull_request', 'merge_pull_request_mcp_github'],
    ['mergePullRequest', 'merge_pull_request_mcp_github'],
    ['get_te', 'get_team_mcp_linear'],
  ])('loads a tool the query names, whatever the limit: %s', (query, name) => {
    expect(loaded(search(query, NAMES, 1))[0]).toBe(name);
  });

  it('loads only the best of the weak matches and names others', () => {
    const query = 'attachment for a signed customer contract';
    const result = search(query);

    expect(result.weak_match).toBe(true);
    expect(loaded(result)).toEqual(['create_attachment_mcp_linear']);
    expect(result.possibly_related?.length ?? 0).toBeLessThanOrEqual(2);
  });

  it('names at most three of the closest when it loads none', () => {
    const result = search('issue tracker export spreadsheet monthly budget');

    expect(loaded(result)).toEqual([]);
    expect(result.weak_match).toBeUndefined();
    expect(result.possibly_related?.length).toBeGreaterThan(0);
    expect(result.possibly_related?.length).toBeLessThanOrEqual(3);
  });

  it('names a tool that only another form of the word matches', () => {
    const result = search('navigation', BROWSER);

    expect(result.possibly_related).toContain(
      'browser_navigate_mcp_playwright'
    );
  });

  it('names nothing beside a good match', () => {
    const result = search('merge pull request');

    expect(result.weak_match).toBeUndefined();
    expect(result.possibly_related).toBeUndefined();
  });

  it('lists every tool for an empty query', () => {
    expect(
      performLocalSearch(createTools(NAMES), '', ['name'], 50).tool_references
    ).toHaveLength(NAMES.length);
  });

  it('follows the limit the host sets', () => {
    const query = 'issue tracker export spreadsheet monthly budget';

    expect(loaded(search(query))).toEqual([]);
    expect(loaded(search(query, NAMES, 0)).length).toBeGreaterThan(1);
    expect(loaded(search('commits of the release branch'))).not.toEqual([]);
    expect(loaded(search('commits of the release branch', NAMES, 1))).toEqual(
      []
    );
  });
});

describe.each(['local', 'code_interpreter'] as const)(
  'createToolSearch answers in %s mode',
  (mode) => {
    /** The remote mode takes a regular expression, where a list of words is an alternation. */
    const words = (...list: string[]): string =>
      list.join(mode === 'local' ? ' ' : '|');

    it('says that no tool fits, loads none and names the closest', async () => {
      const { answer, loads, raw } = await ask(
        mode,
        words('issue', 'spreadsheet', 'budget', 'export', 'invoice')
      );

      expect(loads).toEqual([]);
      expect(answer.found).toBe(0);
      expect(answer.tools).toEqual([]);
      expect(answer.result).toContain('No tool fits');
      expect(answer.possibly_related?.names.length).toBeGreaterThan(0);
      expect(answer.possibly_related?.names.length).toBeLessThanOrEqual(3);
      expect(answer.possibly_related?.note).toContain('exact name');
      /** Hosts read older results by this form and load what they find. */
      expect(raw).not.toMatch(/^- \S+ \(score:/m);
    });

    it('loads one of the named tools when its exact name is searched', async () => {
      const { answer } = await ask(
        mode,
        words('issue', 'spreadsheet', 'budget', 'export', 'invoice')
      );
      const name = answer.possibly_related?.names[0] ?? '';

      expect((await ask(mode, name)).loads).toContain(name);
    });

    it('says that its only match is a weak one', async () => {
      const { answer, loads } = await ask(
        mode,
        words('attachment', 'contract', 'customer', 'signature')
      );

      expect(loads).toEqual(['create_attachment_mcp_linear']);
      expect(answer.found).toBe(1);
      expect(answer.result).toContain('weak match');
    });

    it('adds nothing to the answer for a good match', async () => {
      const { answer, loads } = await ask(mode, 'merge_pull_request');

      expect(loads).toContain('merge_pull_request_mcp_github');
      expect(answer.result).toBeUndefined();
      expect(answer.possibly_related).toBeUndefined();
    });

    it('passes the limit of the host on', async () => {
      const query = words(
        'issue',
        'spreadsheet',
        'budget',
        'export',
        'invoice'
      );

      expect(
        (await ask(mode, query, { minCoverage: 0 })).loads.length
      ).toBeGreaterThan(0);
    });
  }
);

describe('createToolSearch in code_interpreter mode', () => {
  it('keeps a match that only the syntax of the pattern explains', async () => {
    expect((await ask('code_interpreter', 'm[e]rge')).loads).toEqual([
      'merge_pull_request_mcp_github',
    ]);
    expect((await ask('code_interpreter', '\\bmerge\\b')).loads).toEqual([
      'merge_pull_request_mcp_github',
    ]);
  });

  it('names the closest tools when the pattern matches none', async () => {
    const { answer, loads } = await ask(
      'code_interpreter',
      'merging pull requests'
    );

    expect(loads).toEqual([]);
    expect(answer.possibly_related?.names).toContain(
      'merge_pull_request_mcp_github'
    );
  });
});

describe('createToolSearch with a tool that is already loaded', () => {
  it('does not call the answer weak or empty when the query names it', async () => {
    const registry = createRegistry(NAMES);
    registry.set('web_search', {
      name: 'web_search',
      description: 'Search the web',
      defer_loading: false,
    });
    const { answer, loads } = await ask('local', 'web_search', {
      toolRegistry: registry,
    });

    expect(answer.tools.map(({ name }) => name)).toEqual(['web_search']);
    expect(answer.result).toBeUndefined();
    expect(loads).toEqual([]);
  });
});
