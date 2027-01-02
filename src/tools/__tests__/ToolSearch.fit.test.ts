import vm from 'node:vm';
import fetch from 'node-fetch';
import type * as t from '@/types';
import { createToolSearch, performLocalSearch } from '../ToolSearch';
import { tokenize } from '../toolSearchFit';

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
    ['请使用 get_te 工具', 'get_team_mcp_linear'],
  ])('loads a tool the query names, whatever the limit: %s', (query, name) => {
    expect(loaded(search(query, NAMES, 1))[0]).toBe(name);
  });

  it('loads only the best of the weak matches and names others', () => {
    const query = 'attachment for a signed customer contract';
    const result = search(query);

    expect(result.fit).toBe('weak');
    expect(loaded(result)).toEqual(['create_attachment_mcp_linear']);
    expect(result.possibly_related?.length ?? 0).toBeLessThanOrEqual(2);
  });

  it('names at most three of the closest when it loads none', () => {
    const result = search('issue tracker export spreadsheet monthly budget');

    expect(loaded(result)).toEqual([]);
    expect(result.fit).toBe('none');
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

    expect(result.fit).toBeUndefined();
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

/** Each description says what the tool's name says. */
const WORLD: ReadonlyArray<readonly [string, string]> = [
  ['add_calendar_event', 'Add an event to the calendar'],
  ['weather_forecast', '查询指定城市的天气预报'],
  ['search_flights', '都市間のフライトを検索する'],
  ['track_parcel', '택배 배송 상태를 조회합니다'],
  ['book_table', 'จองโต๊ะที่ร้านอาหาร'],
  ['send_message', 'إرسال رسالة إلى جهة اتصال'],
  ['create_invoice', 'ग्राहक के लिए चालान बनाएं'],
  ['translate_text', 'Перевести текст на другой язык'],
  ['find_recipe', 'Trouver une recette à base de légumes'],
];

describe('performLocalSearch in other languages than English', () => {
  it.each([
    ['天气预报', 'weather_forecast'],
    ['フライト検索', 'search_flights'],
    ['배송 조회', 'track_parcel'],
    ['ร้านอาหาร', 'book_table'],
    ['رسالة', 'send_message'],
    ['चालान', 'create_invoice'],
    ['перевести текст', 'translate_text'],
    ['légumes', 'find_recipe'],
  ])('loads only the tool described with these words: %s', (query, name) => {
    expect(loaded(search(query, WORLD))).toEqual([name]);
  });

  it('loads nothing when no tool is described in the language', () => {
    const result = search('创建问题');

    expect(result.fit).toBe('none');
    expect(loaded(result)).toEqual([]);
  });

  it.each([
    ['帮我在 github 上创建一个新的 issue', 'github issue'],
    ['أنشئ issue جديد في github', 'issue github'],
    ['افتح الـissue', 'issue'],
    ['打开 issue 42', 'issue 42'],
  ])(
    'searches tools described in English for the Latin words alone: %s',
    (query, latin) => {
      const result = search(latin);

      expect(loaded(result)).toContain('create_issue_mcp_github');
      expect(search(query)).toEqual({ ...result, pattern_used: query });
    }
  );

  it('counts a number with the Latin words, as in an English query', () => {
    expect(search('issue 42').fit).toBe('weak');
    expect(search('打开 issue 42').fit).toBe('weak');
  });

  it('ranks descriptions without a single Latin word', () => {
    const tools = createTools(WORLD.slice(1, 4));

    expect(
      loaded(performLocalSearch(tools, '天气预报', ['description'], 5))
    ).toEqual(['weather_forecast']);
  });
});

describe('tokenize', () => {
  it.each([
    [
      'getUserById HTTPServer-v2',
      ['get', 'user', 'by', 'id', 'http', 'server', 'v2'],
    ],
    ['Prévisions météo, caféMenu', ['prévisions', 'météo', 'café', 'menu']],
    ['me\u0301te\u0301o', ['météo']],
    ['ọ̀rọ̀', ['ọ̀rọ̀']],
    ['हिन्दी में', ['हिन्दी', 'में']],
    ['بالـSlack و3 رسائل', ['بالـ', 'slack', 'و', '3', 'رسائل']],
    ['查询GitHub仓库', ['查询', 'git', 'hub', '仓库']],
    ['サーバー、検索。', ['サーバー', '検索']],
    ['すべてのファイル', ['すべて', 'の', 'ファイル']],
    ['일정을 꼭 추가', ['일정', '정을', '꼭', '추가']],
    ['คำแปล', ['คำ', 'แปล']],
    ['ສົ່ງຂໍ້ຄວາມ', ['ສົ່ງ', 'ຂໍ້ຄວາມ']],
    ['សារថ្មី', ['សារ', 'ថ្មី']],
    ['စာအုပ်ဆိုင်', ['စာအုပ်', 'ဆိုင်']],
    ['❤️ ☀️ *', []],
  ])('splits %s', (text, words) => {
    expect(tokenize(text)).toEqual(words);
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
  }
);

/** The answers of version 4.2.40, which had no such rule. */
describe('createToolSearch with minCoverage 0 answers as before the rule', () => {
  const next =
    'call these directly; they stay loaded for the rest of the conversation';
  const hit = (
    name: string,
    score: number,
    matched_in = 'name',
    snippet = name
  ): Record<string, unknown> => ({
    name,
    score,
    matched_in,
    snippet,
    status: 'loaded',
  });
  const attachment = 'create_attachment_mcp_linear';

  it.each([
    [
      'local',
      'issue tracker export spreadsheet monthly budget',
      [
        hit('create_issue_mcp_github', 1),
        hit('list_issue_statuses_mcp_linear', 0.97),
        hit(attachment, 0.62, 'description', 'Attach a link to an issue'),
      ],
    ],
    ['local', 'merge pull request', [hit('merge_pull_request_mcp_github', 1)]],
    ['local', 'browser', []],
    [
      'code_interpreter',
      'issue|tracker|export|spreadsheet|monthly|budget',
      [
        hit('create_issue_mcp_github', 0.95),
        hit('list_issue_statuses_mcp_linear', 0.95),
        hit(attachment, 0.75, 'description', 'Attach a link to an issue'),
      ],
    ],
    ['code_interpreter', 'browser', []],
  ] as const)('%s mode: %s', async (mode, query, tools) => {
    const { raw, loads } = await ask(mode, query, { minCoverage: 0 });

    expect(raw).toBe(
      JSON.stringify(
        {
          found: tools.length,
          ...(tools.length > 0 ? { next } : {}),
          tools,
          total_searched: NAMES.length,
          query,
        },
        null,
        2
      )
    );
    expect(loads).toEqual(tools.map(({ name }) => name));
  });
});

describe('createToolSearch in code_interpreter mode', () => {
  it.each([
    ['m[e]rge', ['merge_pull_request_mcp_github']],
    ['\\bmerge\\b', ['merge_pull_request_mcp_github']],
    ['^get_[a-z_]+_linear$', ['get_team_mcp_linear']],
    ['commit(s|ted|ter)?\\w+github', ['list_commits_mcp_github']],
    ['ttach', ['create_attachment_mcp_linear']],
  ])('keeps the matches of a richer pattern: %s', async (query, names) => {
    expect((await ask('code_interpreter', query)).loads).toEqual(names);
  });

  it('finds a good match behind any number of poor ones', async () => {
    const crowd = Array.from(
      { length: 60 },
      (_, i) => [`get_item_${i}`, 'Read an item'] as const
    );
    const { loads } = await ask(
      'code_interpreter',
      'get|invoice|pdf|download',
      {
        toolRegistry: createRegistry([
          ...crowd,
          ['fetch_document', 'Download an invoice as PDF'],
        ]),
      }
    );

    expect(loads).toEqual(['fetch_document']);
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
