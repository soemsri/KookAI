const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const vm = require('vm');
const ts = require('../node_modules/typescript');

const MOBILE_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(MOBILE_ROOT, '..');
const CHAT_SCREEN_PATH = path.join(MOBILE_ROOT, 'screens', 'ChatScreen.tsx');
const MEDIA_URL_PATH = path.join(MOBILE_ROOT, 'utils', 'mediaUrl.ts');
const WEB_SCRIPT_PATH = path.join(REPO_ROOT, 'static', 'script.js');

function extractSlice(source, startMarker, endMarker) {
  const startIdx = source.indexOf(startMarker);
  assert(startIdx !== -1, `Could not find start marker: ${startMarker}`);
  const endIdx = source.indexOf(endMarker, startIdx);
  assert(endIdx !== -1, `Could not find end marker: ${endMarker}`);
  return source.slice(startIdx, endIdx);
}

function compileRealAudioHarness() {
  const chatSource = fs.readFileSync(CHAT_SCREEN_PATH, 'utf8');
  const mediaUrlSource = fs.readFileSync(MEDIA_URL_PATH, 'utf8');

  const audioStartMarker = chatSource.includes('const getAudioDisplayTitle = ')
    ? 'const getAudioDisplayTitle = '
    : 'const AudioPlayerView = ';
  const audioComponentSource = extractSlice(
    chatSource,
    audioStartMarker,
    'const DocumentAttachmentView = ',
  );
  const audioStylesSource = extractSlice(
    chatSource,
    '  audioPlayer: {',
    '  documentContainer: {',
  );

  // Preserve Mock Audio stub if ChatScreen still defines it so pre-fix code compiles and reproduces the real failure
  const legacyMockAudio = chatSource.includes('Audio playback is not supported in this version.')
    ? extractSlice(chatSource, '// Mock Audio namespaces', 'interface Message {')
    : '';

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kookai-audio-playback-'));
  const mediaUrlJs = ts.transpileModule(mediaUrlSource, {
    fileName: 'mediaUrl.ts',
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  });
  fs.writeFileSync(path.join(tmpDir, 'mediaUrl.js'), mediaUrlJs.outputText, 'utf8');

  const harnessSource = `
import React, { useState, useEffect, useRef, useMemo } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, ActivityIndicator, Alert, Platform } from 'react-native';
import { useEvent, useEventListener } from 'expo';
import { VideoView, useVideoPlayer } from 'expo-video';

${legacyMockAudio}

const styles = StyleSheet.create({
${audioStylesSource}
});

${audioComponentSource}

export { AudioPlayerView, styles };
`;

  const result = ts.transpileModule(harnessSource, {
    fileName: 'audioPlayerHarness.tsx',
    reportDiagnostics: true,
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      jsx: ts.JsxEmit.React,
      esModuleInterop: true,
    },
  });

  assert.strictEqual(
    (result.diagnostics || []).length,
    0,
    `Unexpected TS diagnostics: ${JSON.stringify(result.diagnostics)}`,
  );

  const compiledPath = path.join(tmpDir, 'audioPlayerHarness.js');
  fs.writeFileSync(compiledPath, result.outputText, 'utf8');

  return {
    tmpDir,
    compiledPath,
    mediaUrlModulePath: path.join(tmpDir, 'mediaUrl.js'),
    chatSource,
  };
}

function createAudioRuntime(platformOS = 'android') {
  let hooks = [];
  let hookCursor = 0;
  let pendingEffects = [];
  const alerts = [];
  const listeners = new Map();
  let lastSource = null;

  const playerState = {
    status: 'readyToPlay',
    playing: false,
    error: undefined,
    currentTime: 0,
    duration: 15.0,
    bufferedPosition: 15.0,
    loop: true,
    timeUpdateEventInterval: 0,
    playCalls: 0,
    pauseCalls: 0,
    replayCalls: 0,
    replaceCalls: 0,
    play() {
      this.playing = true;
      this.playCalls += 1;
    },
    pause() {
      this.playing = false;
      this.pauseCalls += 1;
    },
    replay() {
      this.currentTime = 0;
      this.playing = true;
      this.replayCalls += 1;
    },
    async replaceAsync(src) {
      lastSource = src;
      this.replaceCalls += 1;
    },
  };

  function MockVideoView() {
    return null;
  }

  const mockReact = {
    useState(initial) {
      const idx = hookCursor++;
      if (!(idx in hooks)) {
        hooks[idx] = typeof initial === 'function' ? initial() : initial;
      }
      const setState = (next) => {
        hooks[idx] = typeof next === 'function' ? next(hooks[idx]) : next;
      };
      return [hooks[idx], setState];
    },
    useRef(initial) {
      const idx = hookCursor++;
      if (!(idx in hooks)) {
        hooks[idx] = { current: initial };
      }
      return hooks[idx];
    },
    useMemo(factory, deps) {
      const idx = hookCursor++;
      const prev = hooks[idx];
      const changed =
        !prev ||
        !deps ||
        deps.length !== prev.deps.length ||
        deps.some((d, i) => !Object.is(d, prev.deps[i]));
      if (changed) {
        hooks[idx] = { value: factory(), deps };
      }
      return hooks[idx].value;
    },
    useEffect(effect, deps) {
      const idx = hookCursor++;
      const prev = hooks[idx];
      const changed =
        !prev ||
        !deps ||
        deps.length !== prev.deps.length ||
        deps.some((d, i) => !Object.is(d, prev.deps[i]));
      if (changed) {
        if (prev && typeof prev.cleanup === 'function') {
          prev.cleanup();
        }
        const entry = { deps, cleanup: undefined };
        hooks[idx] = entry;
        pendingEffects.push(() => {
          entry.cleanup = effect();
        });
      }
    },
    Fragment: 'Fragment',
    createElement(type, props, ...children) {
      const flatChildren = children
        .flat(Infinity)
        .filter((c) => c !== null && c !== undefined && c !== false);
      return { type, props: props || {}, children: flatChildren };
    },
  };

  const mockModules = {
    react: mockReact,
    'react-native': {
      StyleSheet: {
        create: (s) => s,
        absoluteFill: { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0 },
      },
      Text: 'Text',
      View: 'View',
      TouchableOpacity: 'TouchableOpacity',
      ActivityIndicator: 'ActivityIndicator',
      Alert: {
        alert: (title, message) => {
          alerts.push({ title, message });
        },
      },
      Platform: { OS: platformOS },
    },
    expo: {
      useEvent(_player, eventName, initialValue) {
        if (eventName === 'statusChange') {
          return { status: playerState.status, error: playerState.error };
        }
        if (eventName === 'playingChange') {
          return { isPlaying: playerState.playing };
        }
        if (eventName === 'sourceLoad') {
          return playerState.duration > 0
            ? { duration: playerState.duration, videoSource: lastSource }
            : initialValue;
        }
        if (eventName === 'timeUpdate') {
          return {
            currentTime: playerState.currentTime,
            currentLiveTimestamp: null,
            currentOffsetFromLive: null,
            bufferedPosition: playerState.bufferedPosition,
          };
        }
        return initialValue;
      },
      useEventListener(_player, eventName, cb) {
        listeners.set(eventName, cb);
      },
    },
    'expo-video': {
      VideoView: MockVideoView,
      useVideoPlayer(source, setup) {
        if (!Object.is(lastSource, source)) {
          lastSource = source;
          if (typeof setup === 'function') {
            setup(playerState);
          }
        }
        return playerState;
      },
    },
  };

  function loadComponent(compiledPath) {
    const Module = require('module');
    const origLoad = Module._load;
    Module._load = function patchedLoad(request, parent, isMain) {
      if (request in mockModules) {
        return mockModules[request];
      }
      return origLoad.call(this, request, parent, isMain);
    };
    try {
      delete require.cache[require.resolve(compiledPath)];
      return require(compiledPath);
    } finally {
      Module._load = origLoad;
    }
  }

  function render(Component, props) {
    hookCursor = 0;
    pendingEffects = [];
    const tree = Component(props);
    const effects = pendingEffects.slice();
    pendingEffects = [];
    for (const run of effects) {
      run();
    }
    return tree;
  }

  function emit(eventName, payload) {
    const fn = listeners.get(eventName);
    if (fn) {
      fn(payload);
    }
  }

  return {
    playerState,
    alerts,
    MockVideoView,
    getLastSource: () => lastSource,
    loadComponent,
    render,
    emit,
  };
}

function collectTexts(node, out = []) {
  if (!node) return out;
  if (typeof node === 'string' || typeof node === 'number') {
    out.push(String(node));
    return out;
  }
  if (Array.isArray(node)) {
    node.forEach((child) => collectTexts(child, out));
    return out;
  }
  if (node.children) {
    node.children.forEach((child) => collectTexts(child, out));
  }
  return out;
}

function findNodes(node, predicate, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (Array.isArray(node)) {
    node.forEach((c) => findNodes(c, predicate, out));
    return out;
  }
  if (predicate(node)) {
    out.push(node);
  }
  if (node.children) {
    node.children.forEach((c) => findNodes(c, predicate, out));
  }
  return out;
}

function runWebDomAudioTests() {
  const scriptSource = fs.readFileSync(WEB_SCRIPT_PATH, 'utf8');
  const helpersSource = extractSlice(
    scriptSource,
    '  function resolveHostMediaSource(src) {',
    '  function formatResponseMetricsParts(metrics) {',
  );

  class FakeElement {
    constructor(tagName) {
      this.tagName = tagName.toUpperCase();
      this.attributes = new Map();
      this.children = [];
      this.parentNode = null;
      this.className = '';
      this.controls = false;
      this.preload = '';
      this.playsInline = false;
      this._src = '';
      this.textContent = '';
    }
    get src() {
      return this._src || this.attributes.get('src') || '';
    }
    set src(val) {
      this._src = val;
      this.attributes.set('src', val);
    }
    getAttribute(name) {
      return this.attributes.has(name) ? this.attributes.get(name) : null;
    }
    setAttribute(name, val) {
      this.attributes.set(name, String(val));
      if (name === 'src') this._src = String(val);
    }
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    replaceWith(replacement) {
      if (!this.parentNode) return;
      const idx = this.parentNode.children.indexOf(this);
      if (idx !== -1) {
        replacement.parentNode = this.parentNode;
        this.parentNode.children[idx] = replacement;
        this.parentNode = null;
      }
    }
    insertAdjacentElement(position, el) {
      if (!this.parentNode) return null;
      const idx = this.parentNode.children.indexOf(this);
      if (idx === -1) return null;
      el.parentNode = this.parentNode;
      if (position === 'afterend') {
        this.parentNode.children.splice(idx + 1, 0, el);
      } else if (position === 'beforebegin') {
        this.parentNode.children.splice(idx, 0, el);
      }
      return el;
    }
    remove() {
      if (!this.parentNode) return;
      const idx = this.parentNode.children.indexOf(this);
      if (idx !== -1) {
        this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      }
    }
    addEventListener() {}
    querySelectorAll(selector) {
      const results = [];
      const visit = (node) => {
        for (const child of node.children) {
          if (
            (selector.includes('img[src]') && child.tagName === 'IMG' && child.getAttribute('src') !== null) ||
            (selector.includes('a[href]') && child.tagName === 'A' && child.getAttribute('href') !== null) ||
            (selector === 'audio' && child.tagName === 'AUDIO') ||
            (selector === 'img' && child.tagName === 'IMG') ||
            (selector === 'a' && child.tagName === 'A')
          ) {
            results.push(child);
          }
          visit(child);
        }
      };
      visit(this);
      return results;
    }
  }

  const sandbox = {
    window: { location: { href: 'http://127.0.0.1:8080/' } },
    URL,
    decodeURIComponent,
    encodeURIComponent,
    document: {
      createElement: (tag) => new FakeElement(tag),
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(`${helpersSource}\nthis.upgradeInlineVideoImages = upgradeInlineVideoImages;`, sandbox);

  // Case 1: Markdown link `[realistic-car-demo.wav](file:///D:/Gemini/Project/TornRacing/previews/realistic-car-demo.wav)`
  const container1 = new FakeElement('div');
  const li = container1.appendChild(new FakeElement('li'));
  const anchor = li.appendChild(new FakeElement('a'));
  anchor.setAttribute('href', 'file:///D:/Gemini/Project/TornRacing/previews/realistic-car-demo.wav');
  anchor.textContent = 'realistic-car-demo.wav';

  sandbox.upgradeInlineVideoImages(container1);
  const audios1 = container1.querySelectorAll('audio');
  assert.strictEqual(audios1.length, 1, 'Web UI must render inline <audio> player for WAV markdown links');
  assert.strictEqual(audios1[0].controls, true);
  assert(
    audios1[0].src.includes('/api/media/realistic-car-demo.wav?path='),
    `Expected /api/media URL on <audio>, got ${audios1[0].src}`,
  );
  assert.strictEqual(anchor.getAttribute('target'), '_blank', 'Audio anchor should open in new tab rather than navigating SPA');

  // Case 2: Embed `![Audio](file:///D:/.../demo.opus)` + companion `[Open](file:///D:/.../demo.opus)` must NOT render broken <img> or duplicate <audio>
  const container2 = new FakeElement('div');
  const img = container2.appendChild(new FakeElement('img'));
  img.setAttribute('src', 'file:///D:/Gemini/Project/TornRacing/previews/demo.opus');
  const companion = container2.appendChild(new FakeElement('a'));
  companion.setAttribute('href', 'file:///D:/Gemini/Project/TornRacing/previews/demo.opus');

  sandbox.upgradeInlineVideoImages(container2);
  assert.strictEqual(container2.querySelectorAll('img').length, 0, 'Audio <img> embed must be replaced by <audio>, never left as broken <img>');
  assert.strictEqual(container2.querySelectorAll('audio').length, 1, 'Embed + companion link must produce exactly one <audio> player');
}

async function main() {
  const { tmpDir, compiledPath, mediaUrlModulePath, chatSource } = compileRealAudioHarness();
  const theme = {
    bgSecondary: '#1f2937',
    borderColor: '#374151',
    textPrimary: '#f9fafb',
    textSecondary: '#9ca3af',
    accent: '#3b82f6',
  };

  try {
    // 1. Verify mediaUrl classification & Windows WAV path rewriting (including .opus / .weba)
    const { getMediaType, resolveMediaUrl } = require(mediaUrlModulePath);
    const wavUrl = resolveMediaUrl(
      'file:///D:/Gemini/Project/TornRacing/previews/realistic-car-demo.wav',
      'https://4060ti.trycloudflare.com',
    );
    assert.strictEqual(
      wavUrl,
      'https://4060ti.trycloudflare.com/api/media/realistic-car-demo.wav?path=D%3A%2FGemini%2FProject%2FTornRacing%2Fpreviews%2Frealistic-car-demo.wav',
    );
    assert.strictEqual(getMediaType(wavUrl), 'audio');
    assert.strictEqual(getMediaType('https://host.example.com/api/media/clip.opus?path=C%3A%5Cclip.opus'), 'audio');

    // 2. Reproduce exact reported TornRacing WAV playback in Mobile AudioPlayerView
    const runtime = createAudioRuntime('android');
    const { AudioPlayerView } = runtime.loadComponent(compiledPath);
    const authedWavUrl = `${wavUrl}&token=device_secret_123`;

    let tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });

    // Must configure authenticated headers on /api/media source & disable stale caching
    const source = runtime.getLastSource();
    assert(source && typeof source === 'object', 'AudioPlayerView must configure expo-video player source');
    assert.strictEqual(source.uri, authedWavUrl);
    assert.strictEqual(source.useCaching, false);
    assert.deepStrictEqual(source.headers, { Authorization: 'Bearer device_secret_123' });
    assert.strictEqual(runtime.playerState.loop, false);

    // Must display real filename `realistic-car-demo.wav` and loaded duration `0:00 / 0:15`
    let texts = collectTexts(tree).join(' | ');
    assert(
      texts.includes('realistic-car-demo.wav'),
      `Expected title 'realistic-car-demo.wav' instead of hardcoded 'Voice Recording', got: ${texts}`,
    );
    assert(
      texts.includes('0:00 / 0:15'),
      `Expected loaded duration '0:00 / 0:15', got: ${texts}`,
    );

    // Tap Play button -> must play without "Could not play audio." alert!
    const touchables = findNodes(tree, (n) => n.type === 'TouchableOpacity' && typeof n.props.onPress === 'function');
    assert(touchables.length >= 1, 'Expected Play TouchableOpacity');
    await touchables[0].props.onPress();

    assert.strictEqual(
      runtime.alerts.length,
      0,
      `Tapping Play popped up Alert: ${JSON.stringify(runtime.alerts)}`,
    );
    assert.strictEqual(runtime.playerState.playCalls, 1, 'Expected player.play() to be called');
    assert.strictEqual(runtime.playerState.playing, true);

    // Re-render while playing -> timeUpdateEventInterval enabled, pause icon shown
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    assert(runtime.playerState.timeUpdateEventInterval > 0, 'timeUpdateEventInterval should be enabled while playing');

    // Emit timeUpdate at 6.4s -> UI updates to 0:06 / 0:15
    runtime.playerState.currentTime = 6.4;
    runtime.emit('timeUpdate', {
      currentTime: 6.4,
      currentLiveTimestamp: null,
      currentOffsetFromLive: null,
      bufferedPosition: 15.0,
    });
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    texts = collectTexts(tree).join(' | ');
    assert(texts.includes('0:06 / 0:15'), `Expected progress '0:06 / 0:15', got: ${texts}`);

    // Tap-to-seek on progress bar -> updates player.currentTime proportionally
    const progressTracks = findNodes(tree, (n) => n.type === 'View' && typeof n.props.onResponderGrant === 'function');
    assert.strictEqual(progressTracks.length, 1, 'Expected seekable progress bar View');
    progressTracks[0].props.onLayout({ nativeEvent: { layout: { width: 200 } } });
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    const seekTracks = findNodes(tree, (n) => n.type === 'View' && typeof n.props.onResponderGrant === 'function');
    seekTracks[0].props.onResponderGrant({ nativeEvent: { locationX: 100 } });
    assert.strictEqual(runtime.playerState.currentTime, 7.5, 'Seeking at 50% of 15s track should seek to 7.5s');

    // Tap Pause -> pauses without resetting position and stops background interval timer
    const pauseTouchables = findNodes(tree, (n) => n.type === 'TouchableOpacity' && typeof n.props.onPress === 'function');
    await pauseTouchables[0].props.onPress();
    assert.strictEqual(runtime.playerState.pauseCalls, 1);
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    assert.strictEqual(runtime.playerState.timeUpdateEventInterval, 0, 'Paused player must stop background timer');

    // Play to end -> resets to 0:00 and replays cleanly on next tap
    runtime.playerState.playing = false;
    runtime.playerState.status = 'idle';
    runtime.emit('playToEnd');
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    const replayTouchables = findNodes(tree, (n) => n.type === 'TouchableOpacity' && typeof n.props.onPress === 'function');
    await replayTouchables[0].props.onPress();
    assert.strictEqual(runtime.playerState.replayCalls, 1, 'Expected atomic player.replay() after playToEnd');

    // Error state -> shows inline retry and recovers via replaceAsync + play
    runtime.playerState.playing = false;
    runtime.playerState.status = 'error';
    runtime.playerState.error = { message: 'Network timeout' };
    tree = runtime.render(AudioPlayerView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      label: 'realistic-car-demo.wav',
      theme,
    });
    const errorTouchables = findNodes(tree, (n) => n.type === 'TouchableOpacity' && typeof n.props.onPress === 'function');
    await errorTouchables[0].props.onPress();
    assert.strictEqual(runtime.playerState.replaceCalls, 1, 'Expected replaceAsync retry on error');

    // 3. Voice note filename still shows 'Voice Recording' and negative C.TIME_UNSET duration clamps to 0:00
    const voiceRuntime = createAudioRuntime('android');
    voiceRuntime.playerState.duration = -9223372036854.775;
    const { AudioPlayerView: VoiceAudioView } = voiceRuntime.loadComponent(compiledPath);
    const voiceTree = voiceRuntime.render(VoiceAudioView, {
      url: 'https://host.example.com/api/media/voice_1798617679.m4a?path=C%3A%5Cvoice_1798617679.m4a&token=abc',
      authToken: 'abc',
      theme,
    });
    const voiceTexts = collectTexts(voiceTree).join(' | ');
    assert(voiceTexts.includes('Voice Recording'), `Voice note should retain 'Voice Recording' label, got: ${voiceTexts}`);
    assert(voiceTexts.includes('0:00 / 0:00'), `Unset negative duration must clamp to 0:00 / 0:00, got: ${voiceTexts}`);

    // 4. Web platform mounts hidden VideoView bridge so VideoPlayerWeb has a backing HTML5 media element
    const webRuntime = createAudioRuntime('web');
    const { AudioPlayerView: WebAudioView } = webRuntime.loadComponent(compiledPath);
    const webTree = webRuntime.render(WebAudioView, {
      url: authedWavUrl,
      authToken: 'device_secret_123',
      theme,
    });
    const webVideoViews = findNodes(webTree, (n) => n.type === webRuntime.MockVideoView);
    assert.strictEqual(webVideoViews.length, 1, 'Platform.OS === web must mount hidden VideoView audio bridge');

    // 5. ChatScreen renderMessageContent passes authToken to AudioPlayerView
    assert(
      /AudioPlayerView[\s\S]{0,160}authToken=/.test(chatSource),
      'ChatScreen renderMessageContent must pass authToken to AudioPlayerView',
    );

    // 6. Web client static/script.js upgrades inline audio links & embeds
    runWebDomAudioTests();

    console.log('audioPlayback: all mobile & web audio scenario suites passed.');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('audioPlayback FAILED:', err.message);
  process.exit(1);
});
