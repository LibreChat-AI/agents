/* eslint-disable @typescript-eslint/no-unused-vars */
/* eslint-disable no-console */
// content.test.ts
import * as fs from 'fs';
import type { ReferenceMatcher } from './content';
import type { MediaReference } from './types';
import { MAX_MATCHER_NODES, processContent, buildMatcher } from './content';

describe('Link Processor', () => {
  afterAll(() => {
    if (fs.existsSync('./temp.html')) {
      fs.unlinkSync('./temp.html');
    }
    if (fs.existsSync('./temp.md')) {
      fs.unlinkSync('./temp.md');
    }
  });
  // Basic functionality tests
  test('should replace basic links with references', () => {
    const html = `
      <p>Test with <a href="https://example.com/link" title="Example">a link</a></p>
      <p>And an <img src="https://example.com/img.jpg" alt="image"></p>
      <p>Plus a <video src="https://example.com/video.mp4"></video></p>
    `;

    const markdown = `
      Test with [a link](https://example.com/link "Example")
      And an ![image](https://example.com/img.jpg)
      Plus a [video](https://example.com/video.mp4)
    `;

    const result = processContent(html, markdown);

    expect(result.links.length).toBe(1);
    expect(result.images.length).toBe(1);
    expect(result.videos.length).toBe(1);
    expect(result.markdown).toContain('link#1');
    expect(result.markdown).toContain('image#1');
    expect(result.markdown).toContain('video#1');
  });

  test('preserves reference order and metadata from the HTML document', () => {
    const html = `
      <A HREF="/first?x=1&amp;y=2" title="First"> First </A>
      <a href="/second">Second</a>
      <a href="/first?x=1&amp;y=2" title="Updated &amp; ready"> A <b>linked</b><!-- comment --> &amp; nested label </a>
      <template><a href="/template">Template link</a></template>
      <a href="">No target</a>
      <img src="/image" alt="" title="Ignored">
      <img src="/fallback" title="Fallback &amp; image">
      <iframe src="https://vimeo.com/video" title="Embed"></iframe>
      <video src="/video" title="File"></video>
      <iframe src="/frame" title="Frame"></iframe>
    `;
    const markdown =
      '[first](/first?x=1&y=2) [second](/second) [template](/template) ![image](/image) ![fallback](/fallback) [embed](https://vimeo.com/video) [video](/video) [frame](/frame)';

    expect(processContent(html, markdown)).toEqual({
      markdown:
        '[first](link#1) [second](link#2) [template](link#3) ![image](image#1) ![fallback](image#2) [embed](video#1) [video](video#2) [frame](iframe#1)',
      links: [
        {
          originalUrl: '/first?x=1&y=2',
          title: 'Updated & ready',
          text: 'A linked & nested label',
        },
        { originalUrl: '/second', text: 'Second' },
        { originalUrl: '/template', text: 'Template link' },
      ],
      images: [
        { originalUrl: '/image', title: '' },
        { originalUrl: '/fallback', title: 'Fallback & image' },
      ],
      videos: [
        { originalUrl: 'https://vimeo.com/video', title: 'Embed' },
        { originalUrl: '/video', title: 'File' },
      ],
    });
  });

  // Edge case tests
  test('should handle links with parentheses and special characters', () => {
    const html = `
      <a href="https://example.com/page(1).html" title="Parens">Link with parens</a>
      <a href="https://example.com/path?query=test&param=value">Link with query</a>
    `;

    const markdown = `
      [Link with parens](https://example.com/page(1).html "Parens")
      [Link with query](https://example.com/path?query=test&param=value)
    `;

    const result = processContent(html, markdown);

    expect(result.links.length).toBe(2);
    expect(result.markdown).toContain('link#1');
    expect(result.markdown).toContain('link#2');
  });

  test('prefers the longest known URL at a position, including URLs with parentheses @scenario:scraped-page-references-keep-their-previous-output', () => {
    const html = `
      <a href="https://w.org/wiki/Foo_(bar)">a</a>
      <a href="https://w.org/wiki/Foo_">b</a>
      <a href="https://w.org/wiki/Foo_(bar)_baz">c</a>
    `;
    const markdown =
      '[a](https://w.org/wiki/Foo_(bar)) [b](https://w.org/wiki/Foo_) [c](https://w.org/wiki/Foo_(bar)_baz "T x") (https://w.org/wiki/Foo_';

    const result = processContent(html, markdown);

    expect(result.markdown).toBe(
      '[a](link#1) [b](link#2) [c](link#3 "T x") (https://w.org/wiki/Foo_'
    );
  });

  test('handles a URL whose prefix repeats without a quadratic rescan or a regex limit', () => {
    /** A trie walk restarted at every inner parenthesis took ~6 s here, and one
     *  regex per URL threw "Invalid regular expression" for a URL this long. */
    const prefix = 'https://x/(';
    const html = `<a href="${prefix.repeat(5000)}a">x</a>`;
    const markdown = `(${prefix.repeat(5000)}b) [x](${prefix.repeat(5000)}a)`;

    const start = performance.now();
    const result = processContent(html, markdown);
    const elapsed = performance.now() - start;

    expect(result.markdown).toBe(`(${prefix.repeat(5000)}b) [x](link#1)`);
    expect(elapsed).toBeLessThan(1500);
  });

  test('stays fast when many URLs are suffixes of one another', () => {
    /** Each URL ends with the previous one, so every segment end reports several
     *  nested references; only the outermost one at each opening is applied. */
    const url = (k: number) => 'https://x/' + ')(https://x/'.repeat(k - 1);
    let html = '';
    for (let k = 1; k <= 200; k++) {
      html += `<a href="${url(k)}">x</a>`;
    }
    const markdown = Array.from({ length: 200 }, () => `[x](${url(200)})`).join(
      '\n'
    );

    const start = performance.now();
    const result = processContent(html, markdown);
    const elapsed = performance.now() - start;

    expect(result.markdown.split('\n')).toEqual(
      Array.from({ length: 200 }, () => '[x](link#200)')
    );
    expect(elapsed).toBeLessThan(1500);
  });

  test('keeps the image reference when a URL is both an image and a link', () => {
    const html =
      '<a href="https://x.io/a.png">a</a><img src="https://x.io/a.png" alt="i">';
    const markdown = '![i](https://x.io/a.png) [a](https://x.io/a.png "t")';

    const result = processContent(html, markdown);

    expect(result.markdown).toBe('![i](image#1) [a](image#1 "t")');
    expect(result.links).toHaveLength(1);
    expect(result.images).toHaveLength(1);
  });

  test('rewrites a link-heavy page in time linear in its size', () => {
    /** One regex per URL over the whole page grew with links times page size (4,000
     *  links took ~3 s, doubling the page quintupled it) and blocked the event loop. */
    let html = '<html><body>';
    let markdown = '';
    for (let i = 0; i < 6000; i++) {
      const url = `https://example.com/docs/section-${i}/page-${i * 7}`;
      html += `<p><a href="${url}">l${i}</a> <img src="${url}.png" alt="i${i}"></p>`;
      markdown += `text [l${i}](${url}) ![i${i}](${url}.png)\n`;
    }

    const start = performance.now();
    const result = processContent(html, markdown);
    const elapsed = performance.now() - start;

    expect(result.links).toHaveLength(6000);
    expect(result.images).toHaveLength(6000);
    expect(result.markdown).not.toMatch(/\]\(https:\/\/example\.com\//);
    expect(elapsed).toBeLessThan(1500);
  });

  test('rewrites links of many different lengths in time linear in the page @scenario:link-heavy-scraped-page-is-rewritten-in-linear-time', () => {
    /** A query that grows per entry gives every link its own URL length, which
     *  defeats any scheme that tries every known length at every position. */
    let html = '<html><body>';
    let markdown = '';
    for (let i = 0; i < 2000; i++) {
      const url = `https://example.com/search?q=${'a'.repeat(i)}`;
      html += `<p><a href="${url}">l${i}</a></p>`;
      markdown += `text [l${i}](${url} "t${i}")\n`;
    }

    const start = performance.now();
    const result = processContent(html, markdown);
    const elapsed = performance.now() - start;

    expect(result.links).toHaveLength(2000);
    expect(result.markdown).toContain('[l1999](link#2000 "t1999")');
    expect(result.markdown).not.toMatch(/\]\(https:\/\/example\.com\//);
    expect(elapsed).toBeLessThan(1500);
  });

  test('stores 6,000 long URLs that share no path in 18 bytes per node', () => {
    /** An array per node and a map entry per edge retained 116 MB for these URLs.
     *  Node count and buffer sizes are exact, where heap readings are not. */
    const urls = longDistinctUrls(6000, 270);
    const nodes = 2 + 20 + (6 + 60 + 600 + 6000) + 6000 * 246;
    const html = urls.map((url, i) => `<a href="${url}">l${i}</a>`).join('');
    const markdown = urls.map((url, i) => `[l${i}](${url})`).join('\n');

    const { targets, ...buffers } = linkMatcher(urls);
    const result = processContent(html, markdown);

    expect(buffers.depth).toHaveLength(nodes);
    expect(
      Object.values(buffers).reduce((sum, buffer) => sum + buffer.byteLength, 0)
    ).toBe(18 * nodes + 4);
    expect(targets.size).toBe(6000);
    expect(result.links).toHaveLength(6000);
    expect(result.markdown).toBe(
      urls.map((_, i) => `[l${i}](link#${i + 1})`).join('\n')
    );
  });

  test('leaves the whole page unchanged when its URLs exceed the matcher cap', () => {
    const urls = longDistinctUrls(6000, 400);
    const html =
      '<img src="https://x.io/a.png" alt="i"><video src="https://x.io/v.mp4"></video>' +
      urls.map((url, i) => `<a href="${url}">l${i}</a>`).join('');
    const markdown =
      '![i](https://x.io/a.png) [v](https://x.io/v.mp4)\n' +
      urls.map((url, i) => `[l${i}](${url})`).join('\n');

    const result = processContent(html, markdown);

    expect(buildMatcher([['link', referenceMap(urls)]])).toBeUndefined();
    expect(result.markdown).toBe(markdown);
    expect(result.links).toHaveLength(6000);
    expect(result.links[5999].originalUrl).toBe(urls[5999]);
    expect(result.images).toEqual([
      { originalUrl: 'https://x.io/a.png', title: 'i' },
    ]);
    expect(result.videos).toEqual([{ originalUrl: 'https://x.io/v.mp4' }]);
  });

  test('builds a matcher of exactly the node cap and none above it', () => {
    const atCap = 'a'.repeat(MAX_MATCHER_NODES - 2);

    expect(linkMatcher([atCap]).depth).toHaveLength(MAX_MATCHER_NODES);
    expect(
      buildMatcher([['link', referenceMap([atCap + 'a'])]])
    ).toBeUndefined();
  });

  // Performance test with large files
  test('should process large files efficiently', () => {
    const html = fs.readFileSync('src/tools/search/test.html', 'utf-8');
    const markdown = fs.readFileSync('src/tools/search/test.md', 'utf-8');

    // const largeHtml = generateLargeHtml(1000); // 1000 links
    // fs.writeFileSync('./temp.html', largeHtml);

    // const largeMd = generateLargeMarkdown(1000); // 1000 links
    // fs.writeFileSync('./temp.md', largeMd);

    // const html = fs.readFileSync('./temp.html', 'utf-8');
    // const markdown = fs.readFileSync('./temp.md', 'utf-8');

    // Measure time taken to process
    const startTime = process.hrtime();
    const result = processContent(html, markdown);
    const elapsed = process.hrtime(startTime);
    const timeInMs = elapsed[0] * 1000 + elapsed[1] / 1000000;

    console.log(
      `Processed ${result.links.length} links, ${result.images.length} images, and ${result.videos.length} videos in ${timeInMs.toFixed(2)}ms`
    );

    // Basic validations for large file processing
    expect(result.links.length).toBeGreaterThan(0);
    expect(result.markdown).toContain('link#');

    // Check if all links were replaced (sample check)
    expect(result.markdown).not.toContain('https://example.com/link');
  });

  // Memory usage test
  test('should have reasonable memory usage', () => {
    const html = fs.readFileSync('src/tools/search/test.html', 'utf-8');
    const markdown = fs.readFileSync('src/tools/search/test.md', 'utf-8');

    const beforeMem = process.memoryUsage();
    processContent(html, markdown);
    const afterMem = process.memoryUsage();

    const heapUsed = (afterMem.heapUsed - beforeMem.heapUsed) / 1024 / 1024; // MB

    console.log(`Memory used: ${heapUsed.toFixed(2)} MB`);

    // This is a loose check - actual thresholds depend on your environment
    expect(heapUsed).toBeLessThan(100); // Should use less than 100MB additional heap
  });

  // Real-world file test (if available)
  test('should process real-world Wikipedia content', () => {
    // Try to find real-world test files if they exist
    const wikiHtml = 'src/tools/search/test.html';
    const wikiMd = 'src/tools/search/test.md';

    if (fs.existsSync(wikiHtml) && fs.existsSync(wikiMd)) {
      const html = fs.readFileSync(wikiHtml, 'utf-8');
      const markdown = fs.readFileSync(wikiMd, 'utf-8');

      const result = processContent(html, markdown);

      console.log(
        `Processed ${result.links.length} Wikipedia links, ${result.images.length} images, and ${result.videos.length} videos`
      );

      expect(result.links.length).toBeGreaterThan(10); // Wikipedia articles typically have many links
      expect(result.markdown).not.toMatch(/\]\(https?:\/\/[^\s")]+\)/); // No regular URLs should remain
    } else {
      console.log('Wikipedia test files not found, skipping this test');
    }
  });
});

/** `count` URLs of `length` characters that share only their 20-character origin. */
function longDistinctUrls(count: number, length: number): string[] {
  return Array.from({ length: count }, (_, i) => {
    const head = `https://example.com/${String(i).padStart(4, '0')}/`;
    return (
      head + String.fromCharCode(97 + (i % 26)).repeat(length - head.length)
    );
  });
}

function referenceMap(urls: string[]): Map<string, MediaReference> {
  return new Map<string, MediaReference>(
    urls.map((url) => [url, { originalUrl: url }])
  );
}

function linkMatcher(urls: string[]): ReferenceMatcher {
  const matcher = buildMatcher([['link', referenceMap(urls)]]);
  if (matcher == null) {
    throw new Error('Expected the URLs to fit the matcher cap');
  }
  return matcher;
}

// Helper function to generate large HTML test data
function generateLargeHtml(linkCount: number): string {
  let html = '<html><body>';

  for (let i = 1; i <= linkCount; i++) {
    html += `<p>Paragraph ${i} with <a href="https://example.com/link${i}" title="Link ${i}">link ${i}</a>`;

    if (i % 10 === 0) {
      html += ` and <img src="https://example.com/image${i / 10}.jpg" alt="Image ${i / 10}">`;
    }

    if (i % 50 === 0) {
      html += ` and <video src="https://example.com/video${i / 50}.mp4" title="Video ${i / 50}"></video>`;
    }

    html += '</p>';
  }

  html += '</body></html>';
  return html;
}

/** Helper function to generate large Markdown test data  */
function generateLargeMarkdown(linkCount: number): string {
  let markdown = '# Test Document\n\n';

  for (let i = 1; i <= linkCount; i++) {
    markdown += `Paragraph ${i} with [link ${i}](https://example.com/link${i} "Link ${i}")`;

    if (i % 10 === 0) {
      markdown += ` and ![Image ${i / 10}](https://example.com/image${i / 10}.jpg)`;
    }

    if (i % 50 === 0) {
      markdown += ` and [Video ${i / 50}](https://example.com/video${i / 50}.mp4 "Video ${i / 50}")`;
    }

    markdown += '\n\n';
  }

  return markdown;
}
