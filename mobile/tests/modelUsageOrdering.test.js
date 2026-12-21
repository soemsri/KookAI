#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const MOBILE_DIR = path.resolve(__dirname, '..');
const ORDERING_SOURCE = path.join(MOBILE_DIR, 'utils', 'modelOrdering.ts');
const CHAT_SCREEN_SOURCE = path.join(MOBILE_DIR, 'screens', 'ChatScreen.tsx');

function loadRealOrderingModule() {
  assert.ok(fs.existsSync(ORDERING_SOURCE), `missing real source: ${ORDERING_SOURCE}`);
  const source = fs.readFileSync(ORDERING_SOURCE, 'utf8');
  assert.doesNotMatch(source, /from ['"]expo-|from ['"]react/, 'modelOrdering.ts must stay pure for testability');

  const tscBin = path.join(MOBILE_DIR, 'node_modules', 'typescript', 'bin', 'tsc');
  assert.ok(fs.existsSync(tscBin), `TypeScript compiler not found at ${tscBin}`);
  const tscVersion = JSON.parse(
    fs.readFileSync(path.join(MOBILE_DIR, 'node_modules', 'typescript', 'package.json'), 'utf8'),
  ).version;
  const tscMajor = Number(tscVersion.split('.')[0]);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kookai-model-ordering-'));
  const tscArgs = [
    'utils/modelOrdering.ts',
    '--outDir', tmpDir,
    '--module', 'commonjs',
    '--target', 'es2020',
    '--moduleResolution', 'node',
    '--skipLibCheck',
  ];
  if (tscMajor >= 6) {
    tscArgs.push('--ignoreConfig', '--ignoreDeprecations', '6.0');
  }
  try {
    execFileSync(process.execPath, [tscBin, ...tscArgs], {
      cwd: MOBILE_DIR,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const compiledPath = path.join(tmpDir, 'modelOrdering.js');
    assert.ok(fs.existsSync(compiledPath), 'tsc did not emit modelOrdering.js');
    const mod = require(compiledPath);
    return { mod, tmpDir };
  } catch (error) {
    fs.rmSync(tmpDir, { recursive: true, force: true });
    const detail = [error.stdout, error.stderr].filter(Boolean).join('\n').trim();
    throw new Error(`could not compile real modelOrdering.ts:\n${detail || error.message}`);
  }
}

function main() {
  const { mod, tmpDir } = loadRealOrderingModule();
  let passed = 0;
  try {
    const {
      MAX_TRACKED_MODELS,
      parseModelUsage,
      serializeModelUsage,
      recordModelSelection,
      orderModelsByUsage,
      getModelUsageCount,
    } = mod;

    // Invalid persisted shapes must never break the picker.
    assert.deepEqual(parseModelUsage(null), {});
    assert.deepEqual(parseModelUsage(''), {});
    assert.deepEqual(parseModelUsage('{broken'), {});
    assert.deepEqual(parseModelUsage('[]'), {});
    assert.deepEqual(parseModelUsage('"model"'), {});
    assert.deepEqual(parseModelUsage('{"a":{"count":0,"lastUsed":1}}'), {});
    assert.deepEqual(parseModelUsage('{"a":{"count":-2,"lastUsed":1}}'), {});
    assert.deepEqual(parseModelUsage('{"a":{"count":"oops","lastUsed":1}}'), {});
    assert.deepEqual(parseModelUsage('{"a":{"count":1,"lastUsed":"later"}}'), {
      a: { count: 1, lastUsed: 0 },
    });
    passed += 1;

    const parsed = parseModelUsage(JSON.stringify({
      'Claude Opus 5.5 (High)': { count: 3, lastUsed: 200 },
      'GLM 5.2': { count: 2.9, lastUsed: 100.9 },
      'huge': { count: 50000, lastUsed: 50 },
      'bad': { count: 0 },
      '': { count: 4, lastUsed: 1 },
    }));
    assert.deepEqual(parsed, {
      'Claude Opus 5.5 (High)': { count: 3, lastUsed: 200 },
      'GLM 5.2': { count: 2, lastUsed: 100 },
      huge: { count: 9999, lastUsed: 50 },
    });
    passed += 1;

    // Recording increments one model, preserves existing counts, and is immutable.
    const before = { A: { count: 2, lastUsed: 10 } };
    const after = recordModelSelection(before, 'A', 20);
    assert.deepEqual(before, { A: { count: 2, lastUsed: 10 } });
    assert.deepEqual(after, { A: { count: 3, lastUsed: 20 } });
    assert.deepEqual(recordModelSelection(before, 'B', 5), {
      A: { count: 2, lastUsed: 10 },
      B: { count: 1, lastUsed: 5 },
    });
    assert.equal(getModelUsageCount(after, 'A'), 3);
    assert.equal(getModelUsageCount(after, 'missing'), 0);
    assert.equal(getModelUsageCount(after, 'toString'), 0);
    passed += 1;

    // Storage stays bounded (SecureStore payload discipline) and keeps highest-use entries.
    const many = {};
    for (let i = 0; i < 30; i += 1) {
      many[`model-${i}`] = { count: i + 1, lastUsed: i };
    }
    const pruned = parseModelUsage(JSON.stringify(many));
    assert.equal(Object.keys(pruned).length, MAX_TRACKED_MODELS);
    assert.deepEqual(Object.keys(pruned).sort(), Array.from(
      { length: MAX_TRACKED_MODELS },
      (_, i) => `model-${29 - i}`,
    ).sort());
    const serialized = serializeModelUsage(pruned);
    assert.ok(serialized.length < 2048, `serialized usage should stay small, got ${serialized.length}`);
    assert.equal(Object.keys(JSON.parse(serialized)).length, MAX_TRACKED_MODELS);
    let grown = {};
    for (let i = 0; i < 40; i += 1) {
      grown = recordModelSelection(grown, `m-${i}`, 1000 + i);
    }
    assert.equal(Object.keys(grown).length, MAX_TRACKED_MODELS);
    passed += 1;

    const catalog = [{ value: 'A' }, { value: 'B' }, { value: 'C' }, { value: 'D' }, { value: 'E' }];
    assert.deepEqual(
      orderModelsByUsage(catalog, {}).map((item) => item.value),
      ['A', 'B', 'C', 'D', 'E'],
      'unused catalog order must be preserved',
    );
    assert.deepEqual(catalog.map((item) => item.value), ['A', 'B', 'C', 'D', 'E']);

    const usage = {
      C: { count: 2, lastUsed: 10 },
      E: { count: 2, lastUsed: 20 },
      B: { count: 1, lastUsed: 30 },
      unknown: { count: 99, lastUsed: 99 },
    };
    assert.deepEqual(
      orderModelsByUsage(catalog, usage).map((item) => item.value),
      ['E', 'C', 'B', 'A', 'D'],
      'used models sort by count desc, recent desc, then original order',
    );
    assert.deepEqual(
      orderModelsByUsage(catalog, { D: { count: 4, lastUsed: 1 }, A: { count: 4, lastUsed: 2 } })
        .map((item) => item.value),
      ['A', 'D', 'B', 'C', 'E'],
    );
    passed += 1;

    // The real ChatScreen uses the shared ordering for both pickers and records
    // explicit selections; no old unsorted modelsList.map render path survives.
    const chatSource = fs.readFileSync(CHAT_SCREEN_SOURCE, 'utf8');
    assert.match(chatSource, /from '\.\.\/utils\/modelOrdering'/);
    assert.match(chatSource, /const orderedModelsList = useMemo\([\s\S]*?orderModelsByUsage\(modelsList, modelUsage\)/);
    assert.equal(
      (chatSource.match(/orderedModelsList\.map\(\(model\)/g) || []).length,
      2,
      'both model picker and Settings model list must render orderedModelsList',
    );
    assert.equal(
      (chatSource.match(/modelsList\.map\(\(model\)/g) || []).length,
      0,
      'unsorted modelsList.map model render path still exists',
    );
    assert.match(chatSource, /applySelectedModel\(model\.value, \{ recordUsage: true \}\)/);
    assert.match(chatSource, /recordUsage: draftSettingsModel !== selectedModelRef\.current/);
    assert.match(chatSource, /PREFERENCE_KEYS\.modelUsage/);
    assert.match(chatSource, /SecureStore\.getItemAsync\(PREFERENCE_KEYS\.modelUsage\)/);
    assert.match(chatSource, /serializeModelUsage\(nextUsage\)/);
    passed += 1;

    console.log(`modelUsageOrdering: ${passed}/6 checks passed.`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

try {
  main();
} catch (error) {
  console.error('modelUsageOrdering failed:', error && error.stack ? error.stack : error);
  process.exitCode = 1;
}
