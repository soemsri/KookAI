'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const { execFileSync } = require('node:child_process');

const MOBILE_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(MOBILE_DIR, '..');
const RESPONSE_METRICS_TS = path.join(MOBILE_DIR, 'utils', 'responseMetrics.ts');
const CHAT_SCREEN_TSX = path.join(MOBILE_DIR, 'screens', 'ChatScreen.tsx');
const WEB_SCRIPT_JS = path.join(REPO_ROOT, 'static', 'script.js');
const WEB_STYLE_CSS = path.join(REPO_ROOT, 'static', 'style.css');
const TSC_BIN = path.join(MOBILE_DIR, 'node_modules', 'typescript', 'bin', 'tsc');

function compileResponseMetrics() {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kookai-response-metrics-'));
  try {
    execFileSync(
      process.execPath,
      [
        TSC_BIN,
        RESPONSE_METRICS_TS,
        '--outDir',
        outDir,
        '--module',
        'commonjs',
        '--target',
        'es2020',
        '--moduleResolution',
        'node',
        '--skipLibCheck',
        '--ignoreConfig',
        '--ignoreDeprecations',
        '6.0',
      ],
      { stdio: 'pipe' }
    );
    const emitted = path.join(outDir, 'responseMetrics.js');
    assert.ok(fs.existsSync(emitted), 'responseMetrics.js must be emitted by tsc');
    return { mod: require(emitted), outDir };
  } catch (err) {
    fs.rmSync(outDir, { recursive: true, force: true });
    throw err;
  }
}

function extractFunctionSource(src, signaturePrefix) {
  const start = src.indexOf(signaturePrefix);
  assert.notEqual(start, -1, `Could not find ${signaturePrefix}`);
  const braceStart = src.indexOf('{', start);
  assert.notEqual(braceStart, -1);
  let depth = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let escaped = false;
  for (let i = braceStart; i < src.length; i++) {
    const ch = src[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\') {
      escaped = true;
      continue;
    }
    if (!inDouble && !inTemplate && ch === "'") {
      inSingle = !inSingle;
      continue;
    }
    if (!inSingle && !inTemplate && ch === '"') {
      inDouble = !inDouble;
      continue;
    }
    if (!inSingle && !inDouble && ch === '`') {
      inTemplate = !inTemplate;
      continue;
    }
    if (inSingle || inDouble || inTemplate) continue;
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) {
        return src.slice(start, i + 1);
      }
    }
  }
  throw new Error(`Unbalanced braces for ${signaturePrefix}`);
}

class FakeElement {
  constructor(tagName) {
    this.tagName = tagName.toUpperCase();
    this.className = '';
    this.textContent = '';
    this._innerHTML = '';
    this.children = [];
    this.attributes = {};
    this.classList = {
      add: (...cls) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        cls.forEach((c) => set.add(c));
        this.className = Array.from(set).join(' ');
      },
      contains: (c) => this.className.split(/\s+/).includes(c),
    };
  }
  set innerHTML(val) {
    this._innerHTML = String(val);
    this.children = [];
  }
  get innerHTML() {
    return this._innerHTML;
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
  }
  appendChild(child) {
    this.children.push(child);
    return child;
  }
  querySelectorAll() {
    return [];
  }
}

(function run() {
  const { mod, outDir } = compileResponseMetrics();
  try {
    const { isValidResponseMetrics, formatResponseMetrics } = mod;

    // 1. Mobile TypeScript responseMetrics helper: real values formatted accurately
    const formatted = formatResponseMetrics({
      tok_per_sec: 25.59,
      output_tokens: 1284,
      duration_ms: 50175,
      input_tokens: 420,
    });
    assert.ok(formatted);
    assert.equal(formatted.speedText, '⚡ 25.6 tok/s');
    assert.equal(formatted.detailText, '1,284 tok · 50.2s');
    assert.equal(formatted.fullText, '⚡ 25.6 tok/s · 1,284 tok · 50.2s');

    const longRun = formatResponseMetrics({
      tok_per_sec: 12.0,
      output_tokens: 900,
      duration_ms: 75000,
    });
    assert.ok(longRun);
    assert.equal(longRun.detailText, '900 tok · 1m 15s');

    // 2. Strict hide rule when real values are missing, zero, non-integer, or estimated
    const invalidCases = [
      null,
      undefined,
      {},
      { tok_per_sec: 0, output_tokens: 50 },
      { tok_per_sec: -4.2, output_tokens: 50 },
      { tok_per_sec: NaN, output_tokens: 50 },
      { tok_per_sec: Infinity, output_tokens: 50 },
      { tok_per_sec: 30, output_tokens: 0 },
      { tok_per_sec: 30, output_tokens: -1 },
      { tok_per_sec: 30, output_tokens: 12.5 },
      { tok_per_sec: 30 },
      { output_tokens: 100 },
      { tok_per_sec: 30, output_tokens: 100, is_estimated: true },
      { tok_per_sec: 30, output_tokens: 100, estimated: true },
    ];
    for (const bad of invalidCases) {
      assert.equal(isValidResponseMetrics(bad), false);
      assert.equal(formatResponseMetrics(bad), null);
    }

    // 3. Real ChatScreen.tsx source wiring verification
    const chatSrc = fs.readFileSync(CHAT_SCREEN_TSX, 'utf8');
    assert.ok(
      chatSrc.includes("from '../utils/responseMetrics'"),
      'ChatScreen.tsx must import real responseMetrics helpers'
    );
    assert.ok(
      chatSrc.includes("msg.role === 'assistant' ? formatResponseMetrics(msg.metrics) : null"),
      'ChatScreen.tsx must gate badge rendering on assistant role and formatResponseMetrics'
    );
    assert.ok(
      chatSrc.includes('onLongPress={() => handleCopyMessage(msg.content)}'),
      'Long-press copy on mobile must copy msg.content without metrics badge text'
    );
    assert.ok(
      chatSrc.includes('styles.responseMetricsFooter'),
      'ChatScreen.tsx must render responseMetricsFooter when real metrics exist'
    );

    // 4. Real Web UI static/script.js + static/style.css verification
    const webScript = fs.readFileSync(WEB_SCRIPT_JS, 'utf8');
    const webStyle = fs.readFileSync(WEB_STYLE_CSS, 'utf8');
    assert.ok(
      webStyle.includes('.message-metrics-footer') && webStyle.includes('user-select: none'),
      'Web style.css must define non-selectable .message-metrics-footer'
    );

    const fmtFnSrc = extractFunctionSource(webScript, 'function formatResponseMetricsParts(');
    const appendFnSrc = extractFunctionSource(webScript, 'function appendMessage(');
    const messagesContainer = new FakeElement('div');
    const chatScroll = { scrollTop: 0, scrollHeight: 500 };
    let questionRendered = 0;

    const sandbox = {
      document: { createElement: (tag) => new FakeElement(tag) },
      window: { marked: { parse: (s) => `<p>${s}</p>` } },
      messagesContainer,
      chatScroll,
      upgradeInlineVideoImages: () => {},
      renderQuestionCard: () => {
        questionRendered += 1;
      },
    };
    vm.createContext(sandbox);
    vm.runInContext(`${fmtFnSrc}\n${appendFnSrc}`, sandbox);

    // 4a. Assistant reply WITH real metrics renders footer
    sandbox.appendMessage('assistant', 'Hello from Veltra', false, {
      tok_per_sec: 32.5,
      output_tokens: 160,
      duration_ms: 4920,
    });
    assert.equal(messagesContainer.children.length, 1);
    const bubbleWithMetrics = messagesContainer.children[0].children[1];
    assert.equal(bubbleWithMetrics.children.length, 1);
    const footerEl = bubbleWithMetrics.children[0];
    assert.equal(footerEl.className, 'message-metrics-footer');
    const footerText = footerEl.children.map((c) => c.textContent).join(' ');
    assert.equal(footerText, '⚡ 32.5 tok/s · 160 tok · 4.9s');

    // 4b. Assistant reply WITHOUT real metrics hides footer completely
    sandbox.appendMessage('assistant', 'Plain reply with no usage', false, null);
    const bubbleWithoutMetrics = messagesContainer.children[1].children[1];
    assert.equal(bubbleWithoutMetrics.children.length, 0);

    // 4c. Assistant reply with estimated flag hides footer completely
    sandbox.appendMessage('assistant', 'Estimated reply', false, {
      tok_per_sec: 20.0,
      output_tokens: 50,
      is_estimated: true,
    });
    const bubbleEstimated = messagesContainer.children[2].children[1];
    assert.equal(bubbleEstimated.children.length, 0);

    // 4d. User message never renders metrics footer even if passed
    sandbox.appendMessage('user', 'Hi', false, { tok_per_sec: 50, output_tokens: 10 });
    const userBubble = messagesContainer.children[3].children[0];
    assert.equal(userBubble.children.length, 0);

    // 4e. Question card never renders metrics footer
    sandbox.appendMessage(
      'assistant',
      JSON.stringify({ type: 'question', question: 'Pick one?', options: ['A', 'B'] }),
      false,
      { tok_per_sec: 40, output_tokens: 30 }
    );
    assert.equal(questionRendered, 1);
    const questionBubble = messagesContainer.children[4].children[1];
    assert.equal(questionBubble.children.length, 0);

    console.log('responseMetrics (mobile + web): all checks passed.');
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
})();
