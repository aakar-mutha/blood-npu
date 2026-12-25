// Runs the page's own `core` script in Node: Markdown, the event stream, requests and measurements.
// Usage: node test_logic.mjs   (test_ui.ps1 runs it too)
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import vm from 'node:vm';

const page = readFileSync(new URL('./index.html', import.meta.url), 'utf8');
const source = /<script id="core">([^]*?)<\/script>/.exec(page)[1];
const Core = vm.runInThisContext(`${source}\nCore`, { filename: 'index.html#core' });
const md = s => Core.blocks(s).join('');
let count = 0;
const test = (name, f) => { f(); count++; console.log(`  ok   ${name}`); };

test('Markdown never lets HTML or unsafe links through', () => {
  const nasty = ['<script>alert(1)</script>', '<img src=x onerror=alert(1)>', '`<b onclick=x>`', '```"><script>\n</code><script>alert(1)</script>\n```', '[x](javascript:alert(1))', '[x](data:text/html,1)',
    '[a](https://e.x/"onmouseover=alert(1))', '| <i> |\n|---|\n| <img src=x onerror=1> |', '# <svg onload=1>', '- <iframe>', '> <a href=x>', '![x](https://e.x/a.png)', '\uE0000\uE001 \uE0009\uE001', 'https://e.x/<script>', '[**`<x>`**](https://e.x)'];
  const known = /^(p|div|h[1-6]|hr|ul|ol|li|input|blockquote|figure|figcaption|span|button|pre|code|table|thead|tbody|tr|th|td|a|strong|em|del|br)$/;
  for (const s of nasty) {
    const html = md(s);
    // Outside of quoted attributes, every `<` must open or close one of the renderer's own tags.
    for (const [, tag, attrs] of html.matchAll(/<\/?([^\s>]*)((?:\s+[\w-]+(?:="[^"]*")?)*)\s*>/g)) {
      assert.match(tag, known, html);
      assert.doesNotMatch(attrs, /\son\w+=/, html);
    }
    assert.equal(html.replace(/<\/?[a-z][a-z0-9]*(?:\s+[\w-]+(?:="[^"]*")?)*\s*>/g, '').includes('<'), false, html);
    assert.doesNotMatch(html, /href="(?!https?:|mailto:)|undefined|<img/, html);
  }
});

test('Markdown inline forms', () => {
  assert.equal(md('**a** *b* _c_ `d*e*` ~~f~~'), '<p><strong>a</strong> <em>b</em> <em>c</em> <code>d*e*</code> <del>f</del></p>');
  assert.equal(md('snake_case_name 2 * 3 * 4'), '<p>snake_case_name 2 * 3 * 4</p>');
  assert.match(md('see https://e.x/a_b_c.'), /href="https:\/\/e\.x\/a_b_c" [^>]*>https:\/\/e\.x\/a_b_c<\/a>\.<\/p>$/);
  assert.match(md('[t](https://e.x/w_(y))'), /href="https:\/\/e\.x\/w_\(y\)"/);
  assert.equal(md('a\nb'), '<p>a<br>b</p>');
});

test('Markdown blocks', () => {
  assert.equal(md('## T ##\ntext'), '<h2>T</h2><p>text</p>');
  assert.match(md('```js\nconst a = 1 < 2;\n```\nend'), /<span>js<\/span>.*<code>const a = 1 &lt; 2;<\/code>.*<p>end<\/p>$/);
  assert.match(md('```py\nhalf a blo'), /<code>half a blo<\/code>/, 'an open fence while streaming');
  assert.equal(md('- a\n- b\n  - c\n- d'), '<ul><li><div>a</div></li><li><div>b</div><ul><li><div>c</div></li></ul></li><li><div>d</div></li></ul>');
  assert.equal(md('3. a\n4. b'), '<ol start="3"><li><div>a</div></li><li><div>b</div></li></ol>');
  assert.equal(md('1. a\n\n2. b\n\nend'), '<ol><li><div>a</div></li><li><div>b</div></li></ol><p>end</p>');
  assert.match(md('1. a\n\n   ```\n   x\n   ```\n2. b'), /^<ol><li><div>a<\/div><figure.*<code>x<\/code>.*<\/li><li><div>b<\/div><\/li><\/ol>$/);
  assert.match(md('- [x] a\n- [ ] b'), /checked>a<\/li>.*disabled>b<\/li>/);
  assert.match(md('| A | B |\n|:--|--:|\n| 1 \\| 2 | `x` |'), /<th style="text-align:right">B<\/th>.*<td>1 \| 2<\/td><td style="text-align:right"><code>x<\/code><\/td>/);
  assert.equal(md('> a\n> b\n\nc\n\n---'), '<blockquote><p>a<br>b</p></blockquote><p>c</p><hr>');
});

test('Markdown ends quickly on hostile text', () => {
  const began = performance.now();
  for (const s of ['*'.repeat(20000), '['.repeat(20000), '>'.repeat(20000), '`'.repeat(20000), '_a'.repeat(10000), '**a'.repeat(7000), '|'.repeat(20000), '- '.repeat(10000), '| a\n'.repeat(3000), '`a'.repeat(10000), 'http://'.repeat(4000)]) md(s);
  assert.ok(performance.now() - began < 5000, `${performance.now() - began} ms`);
});

test('any prefix of a reply renders', () => {
  const s = '# A\n\n1. **b** `c`\n   - d\n\n```js\nx\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n> q [l](https://e.x)\n';
  for (let i = 0; i <= s.length; i++) assert.doesNotMatch(md(s.slice(0, i)), /undefined|[\uE000\uE001]/);
});

test('events survive any split, and comments are dropped', () => {
  const s = 'data: {"a":1}\n\n: still working\n\ndata: {"b":"x"}\r\n\r\ndata: [DONE]\n\n';
  for (let i = 0; i <= s.length; i++) {
    const e = new Core.Events();
    assert.deepEqual([...e.feed(s.slice(0, i)), ...e.feed(s.slice(i))], ['{"a":1}', '{"b":"x"}', '[DONE]']);
  }
});

const set = { temperature: '0.7', topP: '', topK: '0', maxTokens: '99', seed: '', backend: { puli: 'tri', dory2: 'hybrid' }, ctx: '16384', kv: 'q8', effort: 'high', fp16: true, loops: 4, speculate: true, noThink: true };
const say = [{ role: 'user', content: 'hi' }];

test('each engine gets only the options it has', () => {
  const common = { messages: say, stream: true, stream_options: { include_usage: true }, temperature: 0.7, top_k: 0, max_tokens: 99 };
  assert.deepEqual(Core.buildRequest(set, { id: 'p', engine: 'puli' }, say), { ...common, model: 'p', backend: 'tri', ctx: 16384, kv_quant: 'q8', reasoning_effort: 'high', fp16: true });
  // dory2.exe has no hybrid.
  assert.deepEqual(Core.buildRequest(set, { id: 'd', engine: 'dory2', max_loops: 3 }, say), { ...common, model: 'd', loops: 3, speculate: true, no_think: true });
  assert.deepEqual(Core.buildRequest(set, null, say), common);
  assert.equal('fp16' in Core.buildRequest({ ...set, backend: { puli: 'cpu' } }, { id: 'p', engine: 'puli' }, say), false);
});

test('values the server would refuse are left out', () => {
  const b = Core.buildRequest({ ...set, temperature: '-1', topP: '1.5', topK: '1.5', maxTokens: '0', seed: 'x' }, null, say);
  for (const k of ['temperature', 'top_p', 'top_k', 'max_tokens', 'seed']) assert.equal(k in b, false, k);
});

test('a conversation leaves out failed replies and reasoning', () => {
  assert.deepEqual(Core.conversation(' be brief\0 ', [{ role: 'user', text: 'a' }, { role: 'assistant', text: '', reasoning: 'r', error: 'x' }, { role: 'user', text: 'b' }]),
    [{ role: 'system', content: 'be brief' }, { role: 'user', content: 'a' }, { role: 'user', content: 'b' }]);
});

test('timings give the speeds', () => {
  const t = Core.readTimings({ load_ms: 1200, prompt_ms: 500, predicted_ms: 2000, prompt_n: 100, cache_n: 20, predicted_n: 41, predicted_per_second: 20 }, null);
  assert.equal(t.prefill, 200); assert.equal(t.decode, 20); assert.equal(t.promptTotal, 120); assert.equal(t.total, 161);
  assert.equal(Core.readTimings({ predicted_ms: 2000, predicted_n: 41 }).decode, 20);
  // An engine that was cut short reports nothing, and `usage` is then null.
  assert.deepEqual(Core.readTimings(undefined, null), {});
  assert.equal(Core.readTimings({}, { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 }).total, 7);
});

test('the meter measures what came', () => {
  const m = new Core.Meter(1000, false);
  for (let i = 0; i <= 10; i++) m.add(1500 + i * 50, [{ reasoning: i < 4, text: 'word' }]);
  assert.equal(m.ttft, 500); assert.equal(m.rate, 20); assert.equal(m.recent, 20); assert.equal(m.gap, 50);
  assert.equal(m.think, 4); assert.equal(m.tokens, 11); assert.equal(m.thinkMs(9999), 200);
  const none = new Core.Meter(0, true);
  none.add(5, []);
  assert.equal(none.ttft, undefined); assert.equal(none.rate, undefined); assert.equal(none.gap, undefined);
  assert.equal(Core.thin(Array(1000).fill(3), 120).length, 120);
});

test('names, addresses and layers', () => {
  assert.equal(Core.badge({ engine: 'puli', id: 'loyal-puli-1.5-30b' }), 'Puli 30B Ternary');
  assert.equal(Core.badge({ engine: 'dory2', id: 'dory2.0-4b' }), 'Dory2 Looped GDP');
  assert.deepEqual([1, 2, 3, 4].map(Core.layers), [52, 76, 100, 124]);
  assert.equal(Core.cleanBase(' 127.0.0.1:8080/v1/ '), 'http://127.0.0.1:8080');
});

console.log(`  ${count} groups passed`);
