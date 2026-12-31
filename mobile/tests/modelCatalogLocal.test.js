#!/usr/bin/env node
/**
 * KookAI mobile — local-model catalog + Thinking-control validation harness.
 *
 * What this does (and why it is trustworthy):
 *  - `isModelCatalog` is NOT copied or re-implemented here. The REAL
 *    mobile/utils/modelCatalog.ts is compiled by the project's own tsc into a
 *    fresh temp directory, `expo-file-system` is stubbed via Module._load, and
 *    the compiled artifact is require()d. Source hash, emitted markers,
 *    provider/usage lists, artifact mtime, resolved path and require.cache are
 *    checked so a copied implementation under tests/ cannot silently replace it.
 *  - The catalog-to-ModelOption mapping, the prompt-bar options-row gate and
 *    the Settings thinking heading are evaluated from the REAL
 *    mobile/screens/ChatScreen.tsx source: the relevant arrow functions and
 *    expressions are sliced out of that file and transpiled with the
 *    project's TypeScript, then executed. They are not hand-written mirrors.
 *  - Live mode fetches GET /api/models?include_local=true and runs the same
 *    real checks against the running server, reporting the local model(s).
 *
 * Usage (from repo root or from mobile/):
 *   node mobile/tests/modelCatalogLocal.test.js
 *   node mobile/tests/modelCatalogLocal.test.js --live
 *   node mobile/tests/modelCatalogLocal.test.js --live --require-dgx
 *   node mobile/tests/modelCatalogLocal.test.js --live --url=http://127.0.0.1:8080/api/models?include_local=true
 *
 *   (from mobile/: `node tests/modelCatalogLocal.test.js --live`)
 *
 *   --live         also validate the live catalog (default
 *                  http://127.0.0.1:8080/api/models?include_local=true, or
 *                  --url=... / KOOKAI_MODELS_URL). The current baseline server
 *                  returns cloud models + Qwen4 local only.
 *   --require-dgx  implies --live and fails unless the
 *                  "DeepSeek-V4.1-Flash-1214 (Local)" DGX entry is present and
 *                  maps correctly. Run this after the lead restarts the server.
 *
 * NOT covered: Android UI rendering / on-device taps. No adb device and no APK
 * rebuild are available here; the gate/heading checks execute the real source
 * expressions, which is not the same as a rendered native screen.
 */
'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const Module = require('node:module');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const MOBILE_DIR = path.resolve(__dirname, '..');
const MODEL_CATALOG_SOURCE = path.join(MOBILE_DIR, 'utils', 'modelCatalog.ts');
const CHAT_SCREEN_SOURCE = path.join(MOBILE_DIR, 'screens', 'ChatScreen.tsx');
const DEFAULT_MODELS_URL = 'http://127.0.0.1:8080/api/models?include_local=true';

const argv = process.argv.slice(2);
const urlArg = argv.find((arg) => arg.startsWith('--url='));
const MODELS_URL = urlArg
  ? urlArg.slice('--url='.length)
  : (process.env.KOOKAI_MODELS_URL || DEFAULT_MODELS_URL);
const REQUIRE_DGX = argv.includes('--require-dgx');
const LIVE = argv.includes('--live') || REQUIRE_DGX;

// Fixture identity for the new DGX-local entry (the live digest is assigned by
// the server; the fixture uses a syntactically valid `local-<12 hex>` id).
const DGX_LOCAL_ID = 'local-4d8e2f6a91c7';
const DGX_LABEL = 'DeepSeek-V4.1-Flash-1214 (Local)';
const DGX_DESCRIPTION = 'Local LLM \u00b7 DGX Spark \u00d72 \u2022 DeepSeek Harness \u2022 workspace tools';
const QWEN_LOCAL_ID = 'local-1a1fe9b4d3da';
const QWEN_LABEL = 'Qwen4-35B-A3B-Uncensored (Local)';

const results = [];
async function test(name, fn) {
  try {
    await fn();
    results.push({ name, ok: true });
    console.log(`  PASS  ${name}`);
  } catch (error) {
    results.push({ name, ok: false, error });
    console.log(`  FAIL  ${name}`);
    for (const line of String(error && error.message ? error.message : error).split('\n')) {
      console.log(`        ${line}`);
    }
  }
}

function summarize() {
  const failed = results.filter((item) => !item.ok);
  console.log('');
  console.log(
    `${results.length - failed.length}/${results.length} checks passed${failed.length
      ? `, ${failed.length} FAILED: ${failed.map((item) => item.name).join(' | ')}`
      : '.'}`,
  );
  if (failed.length) process.exitCode = 1;
}

// ---------------------------------------------------------------------------
// 1. Compile the REAL mobile/utils/modelCatalog.ts and load it with a stub.
// ---------------------------------------------------------------------------
function compileRealModelCatalog() {
  assert.ok(fs.existsSync(MODEL_CATALOG_SOURCE), `missing real source: ${MODEL_CATALOG_SOURCE}`);
  assert.ok(
    !fs.existsSync(path.join(__dirname, 'modelCatalog.js'))
      && !fs.existsSync(path.join(__dirname, 'modelCatalog.ts')),
    'refusing to run: a modelCatalog copy exists under tests/ and could shadow the real source',
  );

  const realSource = fs.readFileSync(MODEL_CATALOG_SOURCE, 'utf8');
  const sourceSha256 = crypto.createHash('sha256').update(realSource).digest('hex');
  assert.match(realSource, /export function isModelCatalog\b/, 'real source no longer exports isModelCatalog');
  assert.match(realSource, /export async function readCachedModelCatalog\b/, 'real source exports changed');
  assert.match(realSource, /export async function writeCachedModelCatalog\b/, 'real source exports changed');

  const tscBin = path.join(MOBILE_DIR, 'node_modules', 'typescript', 'bin', 'tsc');
  assert.ok(fs.existsSync(tscBin), `TypeScript compiler not found at ${tscBin}; run npm install in mobile/`);
  const tscVersion = JSON.parse(
    fs.readFileSync(path.join(MOBILE_DIR, 'node_modules', 'typescript', 'package.json'), 'utf8'),
  ).version;
  const tscMajor = Number(tscVersion.split('.')[0]);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kookai-modelcatalog-'));
  const tscArgs = [
    'utils/modelCatalog.ts',
    '--outDir', tmpDir,
    '--module', 'commonjs',
    '--target', 'es2020',
    '--moduleResolution', 'node',
    '--skipLibCheck',
  ];
  if (tscMajor >= 6) {
    // TS 6: file arguments ignore tsconfig.json only with --ignoreConfig, and
    // moduleResolution=node10 is rejected unless deprecations are acknowledged.
    tscArgs.push('--ignoreConfig', '--ignoreDeprecations', '6.0');
  }
  try {
    execFileSync(process.execPath, [tscBin, ...tscArgs], {
      cwd: MOBILE_DIR,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  } catch (error) {
    const detail = [error.stdout, error.stderr].filter(Boolean).join('\n').trim();
    throw new Error(`tsc failed to compile utils/modelCatalog.ts:\n${detail || error.message}`);
  }

  const compiledPath = path.join(tmpDir, 'modelCatalog.js');
  assert.ok(
    fs.existsSync(compiledPath),
    `tsc did not emit ${compiledPath}; emitted: ${fs.readdirSync(tmpDir).join(', ') || '(nothing)'}`,
  );
  const compiledText = fs.readFileSync(compiledPath, 'utf8');
  const compiledStat = fs.statSync(compiledPath);
  const sourceStat = fs.statSync(MODEL_CATALOG_SOURCE);
  assert.ok(compiledStat.mtimeMs >= sourceStat.mtimeMs, 'compiled artifact is older than the real source');

  // The emitted artifact must carry the real source's code: exports, the cache
  // constant, and the provider/usage allow-lists that isModelCatalog enforces.
  assert.match(compiledText, /exports\.isModelCatalog = isModelCatalog;/, 'compiled artifact does not export isModelCatalog');
  assert.ok(compiledText.includes('kookai-model-catalog-v1.json'), 'compiled artifact is missing a constant from the real source');
  // isModelCatalog's two allow-lists: provider (starts 'agy') and usage_bucket (starts 'gemini').
  const normalize = (value) => value.replace(/\s+/g, ' ').trim();
  const listPattern = /\['(?:agy|gemini)'[^\]]*'local'\]/g;
  const sourceLists = (realSource.match(listPattern) || []).map(normalize);
  const compiledLists = (compiledText.match(listPattern) || []).map(normalize);
  assert.ok(sourceLists.length >= 2, 'could not find provider/usage lists in the real source');
  assert.deepEqual(compiledLists, sourceLists, 'compiled provider/usage lists do not match the real source');

  // Load the compiled artifact. The real module imports expo-file-system (used
  // by the cache helpers), which has no Node runtime, so stub File/Paths.
  let stubRequested = false;
  const originalLoad = Module._load;
  Module._load = function (request, parent, isMain) {
    if (request === 'expo-file-system') {
      stubRequested = true;
      return {
        File: class StubFile {
          constructor(...args) { this.args = args; this.exists = false; }
          create() {}
          write() {}
          async text() { return ''; }
        },
        Paths: { document: 'file:///stub-document/' },
      };
    }
    return originalLoad.apply(this, arguments);
  };
  let modelCatalogModule;
  try {
    modelCatalogModule = require(compiledPath);
  } finally {
    Module._load = originalLoad;
  }
  assert.equal(stubRequested, true, 'compiled module never required expo-file-system; stub path was not exercised');

  // Prove the loaded module is exactly the tsc-emitted artifact and that no
  // other modelCatalog module (e.g. a copy under tests/) entered require.cache.
  const resolvedCompiled = require.resolve(compiledPath);
  assert.equal(
    fs.realpathSync(resolvedCompiled),
    fs.realpathSync(compiledPath),
    'loaded module path differs from the tsc-emitted artifact',
  );
  const cachedModelCatalogs = Object.keys(require.cache)
    .filter((file) => /[\\/]modelCatalog\.(?:js|ts)$/.test(file))
    .map((file) => fs.realpathSync(file));
  assert.deepEqual(
    cachedModelCatalogs,
    [fs.realpathSync(compiledPath)],
    'a different modelCatalog module was loaded (copy?)',
  );

  assert.equal(typeof modelCatalogModule.isModelCatalog, 'function');
  assert.equal(modelCatalogModule.isModelCatalog.name, 'isModelCatalog');
  assert.deepEqual(
    Object.keys(modelCatalogModule).sort(),
    ['isModelCatalog', 'readCachedModelCatalog', 'writeCachedModelCatalog'],
    'compiled module exports differ from the real source exports',
  );

  console.log('[compile] real source : utils/modelCatalog.ts sha256=' + sourceSha256.slice(0, 16) + '...');
  console.log('[compile] tsc ' + tscVersion + '  : node node_modules/typescript/bin/tsc ' + tscArgs.join(' '));
  console.log('[compile] emitted     : ' + compiledPath + ' (' + compiledText.length + ' bytes, fresh temp dir)');
  console.log(
    '[compile] loaded      : require(emitted) exports=' + Object.keys(modelCatalogModule).sort().join(', ')
      + '; expo-file-system stub requested=' + stubRequested
      + '; modelCatalog require.cache entries=' + cachedModelCatalogs.length,
  );

  return {
    module: modelCatalogModule,
    isModelCatalog: modelCatalogModule.isModelCatalog,
    tmpDir,
    compiledPath,
    sourceSha256,
  };
}

// ---------------------------------------------------------------------------
// 2. Evaluate the REAL ChatScreen mapping / gate / heading expressions.
// ---------------------------------------------------------------------------
function transpile(source, fileName) {
  const ts = require('typescript');
  return ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
    fileName,
  }).outputText;
}

function loadChatScreenWiring() {
  assert.ok(fs.existsSync(CHAT_SCREEN_SOURCE), `missing ChatScreen source: ${CHAT_SCREEN_SOURCE}`);
  const source = fs.readFileSync(CHAT_SCREEN_SOURCE, 'utf8');
  const sourceSha256 = crypto.createHash('sha256').update(source).digest('hex');

  // --- real catalogToModelOptions (pure arrow function) ---
  const mappingStart = source.indexOf('const catalogToModelOptions = (catalog: ModelCatalog): ModelOption[] => (');
  assert.ok(mappingStart >= 0, 'ChatScreen anchor missing: catalogToModelOptions declaration');
  const mappingEnd = source.indexOf('const codexEffortList', mappingStart);
  assert.ok(mappingEnd > mappingStart, 'ChatScreen anchor missing: codexEffortList after catalogToModelOptions');
  const mappingSource = source.slice(mappingStart, mappingEnd).trimEnd();
  assert.match(mappingSource, /supportsLocalThinking/, 'real catalogToModelOptions no longer computes supportsLocalThinking');
  let catalogToModelOptions;
  try {
    catalogToModelOptions = new Function(
      transpile(mappingSource + '\n', 'catalogToModelOptions.ts') + '\n;return catalogToModelOptions;',
    )();
  } catch (error) {
    throw new Error(`could not evaluate catalogToModelOptions extracted from ChatScreen: ${error.message}`);
  }
  assert.equal(typeof catalogToModelOptions, 'function', 'catalogToModelOptions did not evaluate to a function');

  // --- real helpers: getModelOption / isCodexModel / isClaudeModel / isXaiModel / isMuseModel / showsClaudeStyleControls ---
  const helpersEnd = source.indexOf('const getCodexSpeeds = (modelName: string)', mappingEnd);
  assert.ok(helpersEnd > mappingEnd, 'ChatScreen anchor missing: getCodexSpeeds after helpers');
  const helpersSource = source.slice(mappingEnd, helpersEnd).trimEnd();
  const helpersJs = transpile(helpersSource + '\n', 'chatScreenHelpers.ts');
  const createHelpers = (modelsList) => {
    try {
      return new Function(
        'activeModelsList',
        helpersJs + '\n;return { getModelOption, getCodexEfforts, resolveCodexEffort, isCodexModel, isClaudeModel, isXaiModel, isMuseModel, usesClaudeStyleControls, showsClaudeStyleControls };',
      )(modelsList);
    } catch (error) {
      throw new Error(`could not evaluate ChatScreen helpers: ${error.message}`);
    }
  };

  // --- real prompt-bar options-row gate expression ---
  const gateOpen = source.indexOf('{(isCodexModel(selectedModel) || (');
  assert.ok(gateOpen >= 0, 'ChatScreen anchor missing: prompt-bar options-row gate start');
  const optionsRowAnchor = source.indexOf('<View style={styles.codexOptionsRow}>', gateOpen);
  assert.ok(optionsRowAnchor > gateOpen, 'ChatScreen anchor missing: codexOptionsRow view');
  const gateRegion = source.slice(gateOpen + 1, optionsRowAnchor);
  const gateJoin = gateRegion.lastIndexOf('&& (');
  assert.ok(gateJoin > 0, 'ChatScreen anchor missing: "&& (" before codexOptionsRow');
  const gateExpression = gateRegion.slice(0, gateJoin).trim();
  assert.ok(
    gateExpression.startsWith('(isCodexModel(selectedModel) ||') && gateExpression.endsWith('))'),
    'unexpected prompt-bar gate expression shape',
  );
  const evaluatePromptBarGate = (helpers, selectedModel) => new Function(
    'selectedModel', 'isCodexModel', 'showsClaudeStyleControls', 'getModelOption',
    `return (${gateExpression});`,
  )(selectedModel, helpers.isCodexModel, helpers.showsClaudeStyleControls, helpers.getModelOption);

  // Pre-fix gate exactly as reported in task-3, evaluated with the SAME real helpers.
  const OLD_GATE_EXPRESSION = '(isCodexModel(selectedModel) || (showsClaudeStyleControls(selectedModel) && (getModelOption(selectedModel)?.supportsClaudeEffort || getModelOption(selectedModel)?.thinkingRequired)))';
  const evaluateOldPromptBarGate = (helpers, selectedModel) => new Function(
    'selectedModel', 'isCodexModel', 'showsClaudeStyleControls', 'getModelOption',
    `return ${OLD_GATE_EXPRESSION};`,
  )(selectedModel, helpers.isCodexModel, helpers.showsClaudeStyleControls, helpers.getModelOption);

  // The Effort button condition must be unchanged: only codex or Claude-style effort.
  const effortGateExpression = '(isCodexModel(selectedModel) || getModelOption(selectedModel)?.supportsClaudeEffort)';
  assert.ok(
    source.indexOf(effortGateExpression, optionsRowAnchor) > optionsRowAnchor,
    'ChatScreen anchor missing: unchanged Effort button condition inside the options row',
  );

  // --- real Settings thinking heading expression ---
  const headingMatch = source.match(/\{([^{}]*'Local Thinking'[^{}]*)\}\s*<\/Text>/);
  assert.ok(headingMatch, "ChatScreen anchor missing: Settings thinking heading containing 'Local Thinking'");
  const headingExpression = headingMatch[1].trim();
  const evaluateSettingsThinkingHeading = (helpers, draftSettingsModel) => new Function(
    'draftSettingsModel', 'getModelOption', 'isMuseModel', 'isXaiModel',
    `return (${headingExpression});`,
  )(draftSettingsModel, helpers.getModelOption, helpers.isMuseModel, helpers.isXaiModel);

  console.log('[wiring]  real source  : screens/ChatScreen.tsx sha256=' + sourceSha256.slice(0, 16) + '...');
  console.log('[wiring]  evaluated    : catalogToModelOptions + helper predicates + prompt-bar gate + Settings heading (extracted from real source)');

  return {
    catalogToModelOptions,
    createHelpers,
    evaluatePromptBarGate,
    evaluateOldPromptBarGate,
    evaluateSettingsThinkingHeading,
  };
}

// ---------------------------------------------------------------------------
// 3. Fixture: catalog shaped like the new live response.
// ---------------------------------------------------------------------------
const fixture = {
  schema_version: 1,
  catalog_version: 'fixture-2026-12-17.local-thinking',
  default_model: 'Gemini 4 Argon (High)',
  models: [
    { id: 'Gemini 4 Argon (High)', label: 'Gemini 4 Argon (High)', description: 'Google flagship frontier reasoning model', provider: 'agy', cli_model: 'gemini-4-argon-high', badge: 'Argon', usage_bucket: 'gemini', enabled: true, capabilities: { effort: [], speed: [], thinking: false, thinking_required: false } },
    { id: 'Claude Opus 5.5 (High)', label: 'Claude Opus 5.5 (High)', description: 'Claude model from the public models.dev registry', provider: 'claude', cli_model: 'claude-opus-5-5', badge: 'Claude', usage_bucket: 'claude', enabled: true, capabilities: { effort: ['Low', 'Medium', 'High', 'Extra', 'Max'], speed: [], thinking: true, thinking_required: false } },
    { id: 'Claude Haiku 4.5', label: 'Claude Haiku 4.5', description: 'Claude model from the public models.dev registry', provider: 'claude', cli_model: 'claude-haiku-4-5', badge: 'Claude', usage_bucket: 'claude', enabled: true, capabilities: { effort: [], speed: [], thinking: true, thinking_required: false } },
    { id: 'Grok 4.6', label: 'Grok 4.6', description: 'xAI next-generation flagship model for complex reasoning and coding', provider: 'xai', cli_model: 'grok-4.6', badge: 'Grok', usage_bucket: 'xai', enabled: true, capabilities: { effort: ['Low', 'Medium', 'High'], speed: [], thinking: true, thinking_required: true } },
    { id: 'Muse Spark 1.2', label: 'Muse Spark 1.2', description: 'Meta flagship model for autonomous coding and multi-agent reasoning', provider: 'muse', cli_model: 'muse-spark-1.2', badge: 'Muse', usage_bucket: 'muse', enabled: true, capabilities: { effort: ['Low', 'Medium', 'High'], speed: [], thinking: true, thinking_required: true } },
    { id: '6.1 Sol', label: '6.1 Sol', description: 'Latest workhorse model for coding and everyday work', provider: 'codex', cli_model: 'gpt-6.1-sol', badge: 'Codex', usage_bucket: 'gpt', enabled: true, capabilities: { effort: ['Light', 'Medium', 'High', 'Extra High', 'Ultra'], speed: ['Standard', 'Fast'], thinking: false, thinking_required: false } },
    { id: 'GLM 5.2', label: 'GLM 5.2', description: 'Z.ai flagship agentic coding model via OpenCode', provider: 'zai', cli_model: 'zai-coding-plan/glm-5.2', badge: 'GLM', usage_bucket: 'zai', enabled: true, capabilities: { effort: [], speed: [], thinking: true, thinking_required: true } },
    { id: 'DeepSeek V4', label: 'DeepSeek V4', description: 'DeepSeek next-generation flagship model', provider: 'deepseek', cli_model: 'deepseek-v4', badge: 'DeepSeek', usage_bucket: 'deepseek', enabled: true, capabilities: { effort: [], speed: [], thinking: true, thinking_required: false } },
    { id: 'Kimi K3', label: 'Kimi K3', description: 'Native multimodal model for long-horizon coding', provider: 'kimi', cli_model: 'kimi-for-coding/k3', badge: 'Kimi', usage_bucket: 'gpt', enabled: true, capabilities: { effort: [], speed: [], thinking: true, thinking_required: true } },
    { id: QWEN_LOCAL_ID, label: QWEN_LABEL, description: 'Local LLM \u2022 DeepSeek Harness \u2022 workspace tools', provider: 'local', cli_model: 'local/Qwen4-35B-A3B-Uncensored', badge: 'Local', usage_bucket: 'local', enabled: true, capabilities: { effort: [], speed: [], thinking: true, thinking_required: false, vision: true } },
    { id: DGX_LOCAL_ID, label: DGX_LABEL, description: DGX_DESCRIPTION, provider: 'local', cli_model: 'local/DeepSeek-V4.1-Flash-1214', badge: 'Local', usage_bucket: 'local', enabled: true, local_endpoint: 'dgx1214', capabilities: { effort: [], speed: [], thinking: true, thinking_required: false, vision: true } },
  ],
};

const DGX_FIXTURE = fixture.models.find((model) => model.id === DGX_LOCAL_ID);
const AGY_FIXTURE = fixture.models.find((model) => model.provider === 'agy');
const catalogWithLocal = (localPatch = {}, catalogPatch = {}) => ({
  ...fixture,
  ...catalogPatch,
  models: [AGY_FIXTURE, { ...DGX_FIXTURE, ...localPatch }],
});

function optionSummary(option) {
  return {
    value: option.value,
    label: option.label,
    provider: option.provider,
    usageBucket: option.usageBucket,
    supportsLocalThinking: option.supportsLocalThinking,
    supportsClaudeEffort: option.supportsClaudeEffort,
    thinkingRequired: option.thinkingRequired,
    supportsUltra: option.supportsUltra,
    supportsFast: option.supportsFast,
    badge: option.badge,
  };
}

// ---------------------------------------------------------------------------
// 4. Deterministic checks (fixture + real source).
// ---------------------------------------------------------------------------
async function runFixtureChecks(isModelCatalog, wiring) {
  console.log('\n== Fixture catalog (shaped like the new live response) ==');

  await test('catalog acceptance: cloud + Qwen4 local + DGX local (local_endpoint/vision extras) accepted by the REAL isModelCatalog', () => {
    assert.equal(fixture.models.filter((model) => model.provider === 'local').length, 2);
    assert.equal(DGX_FIXTURE.local_endpoint, 'dgx1214');
    assert.equal(DGX_FIXTURE.capabilities.vision, true);
    assert.equal(QWEN_LOCAL_ID, 'local-1a1fe9b4d3da');
    assert.equal(isModelCatalog(fixture), true, 'fixture catalog rejected by real isModelCatalog');
    // Same thing after a JSON round-trip (what the wire actually carries).
    const wire = JSON.parse(JSON.stringify(fixture));
    assert.equal(isModelCatalog(wire), true, 'JSON wire catalog rejected by real isModelCatalog');
    assert.equal(wire.models.find((model) => model.id === DGX_LOCAL_ID).local_endpoint, 'dgx1214');
    assert.equal(
      isModelCatalog({ schema_version: 1, catalog_version: 'fixture', default_model: DGX_LOCAL_ID, models: [DGX_FIXTURE] }),
      true,
      'catalog containing only the DGX local entry rejected',
    );
  });

  await test('mapping: DGX local -> provider=local, supportsLocalThinking=true, usageBucket=local, value/label from real catalogToModelOptions', () => {
    const options = wiring.catalogToModelOptions(fixture);
    const dgx = options.find((option) => option.value === DGX_LOCAL_ID);
    assert.ok(dgx, `mapped options missing ${DGX_LOCAL_ID}`);
    assert.deepEqual(optionSummary(dgx), {
      value: DGX_LOCAL_ID,
      label: DGX_LABEL,
      provider: 'local',
      usageBucket: 'local',
      supportsLocalThinking: true,
      supportsClaudeEffort: false,
      thinkingRequired: false,
      supportsUltra: false,
      supportsFast: false,
      badge: 'Local',
    });
    assert.equal(dgx.desc, DGX_DESCRIPTION);
    assert.equal(dgx.claudeEfforts.length, 0);
  });

  await test('Codex: Astra 6.3 offers Max, Ultra and Persistent independently of other models', () => {
    const template = fixture.models.find((model) => model.provider === 'codex');
    const levels = ['Light', 'Medium', 'High', 'Extra High', 'Max', 'Ultra', 'Persistent'];
    const models = [levels, levels.slice(0, 5)].map((effort, index) => ({
      ...template, id: index ? 'Max only' : '6.3 Astra', capabilities: { ...template.capabilities, effort },
    }));
    const helpers = wiring.createHelpers(wiring.catalogToModelOptions({ ...fixture, models }));
    assert.deepEqual(helpers.getCodexEfforts('6.3 Astra').map((item) => item.value), levels);
    assert.deepEqual(helpers.getCodexEfforts('Max only').map((item) => item.value), levels.slice(0, 5));
    assert.equal(helpers.resolveCodexEffort('6.3 Astra', 'Persistent'), 'Persistent');
    assert.equal(helpers.resolveCodexEffort('Max only', 'Persistent'), 'Medium');
    assert.equal(helpers.resolveCodexEffort('Max only', 'Max'), 'Max');
  });

  await test('mapping: Qwen4 local -> provider=local, supportsLocalThinking=true, usageBucket=local, value/label from real catalogToModelOptions', () => {
    const options = wiring.catalogToModelOptions(fixture);
    const qwen = options.find((option) => option.value === QWEN_LOCAL_ID);
    assert.ok(qwen, `mapped options missing ${QWEN_LOCAL_ID}`);
    assert.deepEqual(optionSummary(qwen), {
      value: QWEN_LOCAL_ID,
      label: QWEN_LABEL,
      provider: 'local',
      usageBucket: 'local',
      supportsLocalThinking: true,
      supportsClaudeEffort: false,
      thinkingRequired: false,
      supportsUltra: false,
      supportsFast: false,
      badge: 'Local',
    });
  });

  await test('mapping: cloud claude/xai/muse/codex/zai/agy options keep their existing flags (no local-thinking leakage)', () => {
    const options = wiring.catalogToModelOptions(fixture);
    const pick = (id, fields) => {
      const option = options.find((item) => item.value === id);
      assert.ok(option, `mapped options missing ${id}`);
      return Object.fromEntries(fields.map((field) => [field, option[field]]));
    };
    assert.deepEqual(pick('Claude Opus 5.5 (High)', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'thinkingRequired']), {
      provider: 'claude', usageBucket: 'claude', supportsClaudeEffort: true, supportsLocalThinking: false, thinkingRequired: false,
    });
    assert.deepEqual(pick('Grok 4.6', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'thinkingRequired']), {
      provider: 'xai', usageBucket: 'xai', supportsClaudeEffort: true, supportsLocalThinking: false, thinkingRequired: true,
    });
    assert.deepEqual(pick('Muse Spark 1.2', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'thinkingRequired']), {
      provider: 'muse', usageBucket: 'muse', supportsClaudeEffort: true, supportsLocalThinking: false, thinkingRequired: true,
    });
    assert.deepEqual(pick('6.1 Sol', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'supportsUltra', 'supportsFast', 'thinkingRequired']), {
      provider: 'codex', usageBucket: 'gpt', supportsClaudeEffort: false, supportsLocalThinking: false, supportsUltra: true, supportsFast: true, thinkingRequired: false,
    });
    assert.deepEqual(pick('GLM 5.2', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'thinkingRequired']), {
      provider: 'zai', usageBucket: 'zai', supportsClaudeEffort: false, supportsLocalThinking: false, thinkingRequired: true,
    });
    assert.deepEqual(pick('Gemini 4 Argon (High)', ['provider', 'usageBucket', 'supportsClaudeEffort', 'supportsLocalThinking', 'thinkingRequired']), {
      provider: 'agy', usageBucket: 'gemini', supportsClaudeEffort: false, supportsLocalThinking: false, thinkingRequired: false,
    });
    assert.equal(options.filter((option) => option.provider !== 'local' && option.supportsLocalThinking).length, 0);
  });

  await test('mapping: a disabled DGX local entry is accepted by the validator but filtered out of the picker options', () => {
    const disabled = catalogWithLocal({ enabled: false });
    assert.equal(isModelCatalog(disabled), true, 'disabled local entry rejected by validator');
    assert.equal(
      wiring.catalogToModelOptions(disabled).some((option) => option.value === DGX_LOCAL_ID),
      false,
      'disabled DGX entry leaked into mapped options',
    );
  });

  await test('negative: unknown provider rejected by the REAL isModelCatalog', () => {
    assert.equal(isModelCatalog(catalogWithLocal({ provider: 'openai' })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ provider: 'localx' })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ provider: undefined })), false);
  });

  await test('negative: unknown usage_bucket rejected by the REAL isModelCatalog', () => {
    assert.equal(isModelCatalog(catalogWithLocal({ usage_bucket: 'cloud' })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ usage_bucket: undefined })), false);
  });

  await test('negative: missing or malformed capabilities rejected by the REAL isModelCatalog', () => {
    assert.equal(isModelCatalog(catalogWithLocal({ capabilities: undefined })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ capabilities: null })), false);
    // capabilities present, but missing the thinking flags
    assert.equal(isModelCatalog(catalogWithLocal({
      capabilities: { effort: [], speed: [], thinking: true },
    })), false);
    assert.equal(isModelCatalog(catalogWithLocal({
      capabilities: { effort: [], speed: [], thinking_required: false },
    })), false);
    // wrong types
    assert.equal(isModelCatalog(catalogWithLocal({
      capabilities: { effort: [], speed: [], thinking: 'yes', thinking_required: false },
    })), false);
    assert.equal(isModelCatalog(catalogWithLocal({
      capabilities: { effort: 'none', speed: [], thinking: true, thinking_required: false },
    })), false);
    assert.equal(isModelCatalog(catalogWithLocal({
      capabilities: { effort: [], speed: 'fast', thinking: true, thinking_required: false },
    })), false);
  });

  await test('negative: malformed catalog envelope rejected by the REAL isModelCatalog', () => {
    assert.equal(isModelCatalog(null), false);
    assert.equal(isModelCatalog('catalog'), false);
    assert.equal(isModelCatalog({}), false);
    assert.equal(isModelCatalog({ ...fixture, schema_version: 2 }), false);
    assert.equal(isModelCatalog({ ...fixture, catalog_version: undefined }), false);
    assert.equal(isModelCatalog({ ...fixture, default_model: 7 }), false);
    assert.equal(isModelCatalog({ ...fixture, models: [] }), false);
    assert.equal(isModelCatalog({ ...fixture, models: 'not-an-array' }), false);
    assert.equal(isModelCatalog(catalogWithLocal({ enabled: 'true' })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ id: 42 })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ label: null })), false);
    assert.equal(isModelCatalog(catalogWithLocal({ description: undefined })), false);
  });

  await test('boundary: local_endpoint/vision/cli_model are tolerated extras and not required (minimal local entry accepted)', () => {
    const minimalLocal = {
      id: 'local-minimal',
      label: 'Minimal Local',
      description: 'minimal local entry',
      provider: 'local',
      badge: 'Local',
      usage_bucket: 'local',
      enabled: true,
      capabilities: { effort: [], speed: [], thinking: true, thinking_required: false },
    };
    assert.equal(isModelCatalog({ ...fixture, models: [AGY_FIXTURE, minimalLocal] }), true);
    assert.equal(isModelCatalog(catalogWithLocal({ local_endpoint: undefined, capabilities: { effort: [], speed: [], thinking: true, thinking_required: false } })), true);
    // Extra fields with arbitrary values are ignored by the validator.
    assert.equal(isModelCatalog(catalogWithLocal({ local_endpoint: 'dgx1214', vision: true })), true);
  });

  // --- prompt-bar gate: red-before/green-after on the real source expression ---
  await test('gate: both local models were hidden by the pre-fix gate and are shown by the real post-fix gate (Thinking switch; no Effort button)', () => {
    const options = wiring.catalogToModelOptions(fixture);
    const helpers = wiring.createHelpers(options);
    for (const id of [DGX_LOCAL_ID, QWEN_LOCAL_ID]) {
      const option = helpers.getModelOption(id);
      assert.ok(option, `fixture option missing for ${id}`);
      assert.equal(wiring.evaluateOldPromptBarGate(helpers, id), false, `${id}: pre-fix gate should be false (bug reproduced)`);
      assert.equal(wiring.evaluatePromptBarGate(helpers, id), true, `${id}: real post-fix gate should be true`);
      assert.equal(helpers.showsClaudeStyleControls(id), true);
      assert.equal(helpers.usesClaudeStyleControls(id), true);
      // Effort button condition is `isCodexModel || supportsClaudeEffort`; both false for local.
      assert.equal(helpers.isCodexModel(id), false);
      assert.equal(Boolean(option.supportsClaudeEffort), false);
      assert.equal(helpers.isCodexModel(id) || Boolean(option.supportsClaudeEffort), false, `${id}: local must not get an Effort button`);
      // The non-codex branch of the options row is the Thinking switch.
      assert.equal(helpers.isCodexModel(id), false, `${id}: options row must take the Thinking-switch branch, not Speed`);
    }
  });

  await test('gate: every non-local fixture model keeps pre-fix behavior (old gate === real post-fix gate)', () => {
    const options = wiring.catalogToModelOptions(fixture);
    const helpers = wiring.createHelpers(options);
    const nonLocal = options.filter((option) => option.provider !== 'local');
    assert.ok(nonLocal.length >= 6);
    for (const option of nonLocal) {
      assert.equal(
        wiring.evaluatePromptBarGate(helpers, option.value),
        wiring.evaluateOldPromptBarGate(helpers, option.value),
        `${option.value} (${option.provider}): gate changed for a non-local model`,
      );
    }
    // Spot-check the pre-existing values that must not move.
    assert.equal(wiring.evaluatePromptBarGate(helpers, 'Claude Opus 5.5 (High)'), true, 'claude with effort');
    assert.equal(wiring.evaluatePromptBarGate(helpers, 'Grok 4.6'), true, 'xai');
    assert.equal(wiring.evaluatePromptBarGate(helpers, 'Muse Spark 1.2'), true, 'muse');
    assert.equal(wiring.evaluatePromptBarGate(helpers, '6.1 Sol'), true, 'codex');
    // Pre-existing (unchanged) gap: claude with no effort list and non-required thinking has no prompt-bar row.
    assert.equal(wiring.evaluatePromptBarGate(helpers, 'Claude Haiku 4.5'), false, 'pre-existing claude-no-effort behavior changed');
  });

  await test("heading: Settings thinking heading is 'Local Thinking' for local models; Muse/Grok/Claude labels unchanged", () => {
    const options = wiring.catalogToModelOptions(fixture);
    const helpers = wiring.createHelpers(options);
    const cases = [
      [DGX_LOCAL_ID, 'Local Thinking'],
      [QWEN_LOCAL_ID, 'Local Thinking'],
      ['Muse Spark 1.2', 'Muse Reasoning'],
      ['Grok 4.6', 'Grok Reasoning'],
      ['Claude Opus 5.5 (High)', 'Claude Thinking'],
      ['Claude Haiku 4.5', 'Claude Thinking'],
    ];
    for (const [id, expected] of cases) {
      assert.equal(wiring.evaluateSettingsThinkingHeading(helpers, id), expected, `${id}: Settings thinking heading`);
    }
  });
}

// ---------------------------------------------------------------------------
// 5. Live catalog checks (`--live`).
// ---------------------------------------------------------------------------
const isDgxLocalModel = (model) => (
  model && model.provider === 'local'
  && (String(model.cli_model || '').includes('DeepSeek-V4.1-Flash-1214') || String(model.label || '').includes('DeepSeek-V4.1-Flash-1214'))
);

async function runLiveChecks(isModelCatalog, wiring) {
  console.log('\n== Live catalog: GET ' + MODELS_URL + ' ==');

  let response;
  let catalog;
  try {
    response = await fetch(MODELS_URL, {
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(15000),
    });
    assert.equal(response.status, 200, `unexpected HTTP status ${response.status}`);
    catalog = await response.json();
  } catch (error) {
    throw new Error(
      `could not fetch the live catalog from ${MODELS_URL}: ${error.message}\n`
      + 'Is the KookAI server running on 127.0.0.1:8080? Do not start a second server; the lead restarts it.',
    );
  }

  const locals = catalog.models.filter((model) => model.provider === 'local');
  console.log(
    '[live] HTTP 200; catalog_version=' + catalog.catalog_version
    + '; models=' + catalog.models.length + '; local=' + locals.length,
  );
  for (const local of locals) {
    console.log(
      '[live] local model: id=' + local.id + ' | label=' + local.label
      + ' | cli_model=' + (local.cli_model || '(none)')
      + ' | local_endpoint=' + (local.local_endpoint || '(none)')
      + ' | capabilities.thinking=' + local.capabilities.thinking
      + ' | thinking_required=' + local.capabilities.thinking_required
      + ' | vision=' + (local.capabilities.vision === undefined ? '(none)' : local.capabilities.vision),
    );
  }

  await test('live: real isModelCatalog accepts the live catalog and at least one provider=local model is served', () => {
    assert.equal(isModelCatalog(catalog), true, 'live catalog rejected by real isModelCatalog');
    assert.ok(catalog.models.length > locals.length, 'live catalog has no cloud models');
    assert.ok(locals.length >= 1, 'live catalog has no provider=local models');
  });

  await test('live: every local model maps to provider=local and reflects capabilities.thinking; usageBucket=local; gate/heading match', () => {
    const options = wiring.catalogToModelOptions(catalog);
    const helpers = wiring.createHelpers(options);
    for (const local of locals) {
      const option = options.find((item) => item.value === local.id);
      assert.ok(option, `live local model ${local.id} missing from real catalogToModelOptions output`);
      assert.equal(option.provider, 'local', `${local.id}: provider`);
      assert.equal(option.usageBucket, 'local', `${local.id}: usageBucket`);
      assert.equal(option.value, local.id, `${local.id}: value`);
      assert.equal(option.label, local.label, `${local.id}: label`);
      assert.equal(local.enabled, true, `${local.id}: local model is not enabled`);
      const supportsThinking = local.capabilities.thinking === true;
      assert.equal(option.supportsLocalThinking, supportsThinking, `${local.id}: supportsLocalThinking must mirror capabilities.thinking`);
      assert.equal(option.supportsClaudeEffort, false, `${local.id}: local must not expose Claude effort`);
      assert.equal(option.thinkingRequired, false, `${local.id}: local thinking must be optional`);
      assert.equal(helpers.isCodexModel(local.id) || Boolean(option.supportsClaudeEffort), false, `${local.id}: local must not get an Effort button`);
      if (supportsThinking) {
        assert.equal(wiring.evaluateOldPromptBarGate(helpers, local.id), false, `${local.id}: pre-fix gate should be false`);
        assert.equal(wiring.evaluatePromptBarGate(helpers, local.id), true, `${local.id}: real post-fix gate should be true`);
        assert.equal(wiring.evaluateSettingsThinkingHeading(helpers, local.id), 'Local Thinking', `${local.id}: Settings heading`);
      } else {
        // A local endpoint that fixes thinking off (Veltra Qwen4) must not show
        // the thinking toggle; legacy and current prompt-bar gates agree.
        assert.equal(wiring.evaluatePromptBarGate(helpers, local.id), false, `${local.id}: no thinking toggle expected`);
        assert.equal(
          wiring.evaluatePromptBarGate(helpers, local.id),
          wiring.evaluateOldPromptBarGate(helpers, local.id),
          `${local.id}: gate should stay unchanged without a thinking toggle`,
        );
      }
    }
  });

  await test('live: every non-local model keeps pre-fix gate behavior (old gate === real post-fix gate)', () => {
    const options = wiring.catalogToModelOptions(catalog);
    const helpers = wiring.createHelpers(options);
    const nonLocal = options.filter((option) => option.provider !== 'local');
    let changed = 0;
    for (const option of nonLocal) {
      if (wiring.evaluatePromptBarGate(helpers, option.value) !== wiring.evaluateOldPromptBarGate(helpers, option.value)) {
        changed += 1;
        console.log(`        gate changed for ${option.value} (${option.provider})`);
      }
    }
    assert.equal(changed, 0, `${changed} non-local model(s) changed prompt-bar gate behavior`);
    assert.ok(nonLocal.length > 0, 'live catalog produced no non-local mapped options; gate sweep is vacuous');
    console.log(`        gate sweep: ${nonLocal.length} non-local model(s) checked, ${changed} changed`);
  });

  await test('live: DGX local model (DeepSeek-V4.1-Flash-1214* (Local)) is present and maps correctly', () => {
    const dgx = catalog.models.find(isDgxLocalModel);
    if (!dgx) {
      if (REQUIRE_DGX) {
        assert.fail(
          'DGX local model (DeepSeek-V4.1-Flash-1214* (Local)) is not in the live catalog. '
          + 'The server has not been restarted with the new DGX model yet; re-run after the lead restarts it.',
        );
      }
      console.log('        baseline: DGX local model not served yet (expected before the server restart) — re-run with --live --require-dgx after restart');
      return;
    }
    const expectedLabels = new Set([
      DGX_LABEL,
      'DeepSeek-V4.1-Flash-1214-Uncensored (Local)',
      ...(process.env.KOOKAI_DGX1214_MODEL ? [`${process.env.KOOKAI_DGX1214_MODEL} (Local)`] : []),
    ]);
    assert.equal(dgx.provider, 'local');
    assert.match(dgx.id, /^local-[0-9a-f]{8,}$/, `DGX local id should look like local-<digest>, got ${dgx.id}`);
    assert.ok(expectedLabels.has(dgx.label), `unexpected DGX local label: ${dgx.label}`);
    assert.equal(dgx.enabled, true, 'DGX local enabled');
    assert.equal(dgx.capabilities.thinking, true, 'DGX local capabilities.thinking');
    assert.equal(dgx.capabilities.thinking_required, false, 'DGX local capabilities.thinking_required');
    assert.ok(
      typeof dgx.local_endpoint === 'string' && dgx.local_endpoint.length > 0,
      'DGX local entry should carry a non-empty local_endpoint',
    );
    console.log(
      '[live] DGX local model: PRESENT | id=' + dgx.id + ' | label=' + dgx.label
      + ' | cli_model=' + (dgx.cli_model || '(none)') + ' | local_endpoint=' + dgx.local_endpoint,
    );
  });
}

// ---------------------------------------------------------------------------
// 6. Main.
// ---------------------------------------------------------------------------
async function main() {
  console.log('== KookAI mobile local-model / Thinking-control validation ==');
  console.log('[mode]    deterministic fixture checks' + (LIVE ? ' + live catalog checks' + (REQUIRE_DGX ? ' (DGX required)' : '') : ' (offline; pass --live for the running server)'));

  const compiled = compileRealModelCatalog();
  try {
    const wiring = loadChatScreenWiring();
    await runFixtureChecks(compiled.isModelCatalog, wiring);
    if (LIVE) await runLiveChecks(compiled.isModelCatalog, wiring);
  } finally {
    fs.rmSync(compiled.tmpDir, { recursive: true, force: true });
  }
  summarize();
}

main().catch((error) => {
  console.error('\nHARNESS SETUP ERROR:', error && error.stack ? error.stack : error);
  process.exitCode = 1;
});
