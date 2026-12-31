const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const ts = require('../node_modules/typescript');

const MOBILE_ROOT = path.resolve(__dirname, '..');
const CHAT_SCREEN_PATH = path.join(MOBILE_ROOT, 'screens', 'ChatScreen.tsx');

function extractSlice(source, startMarker, endMarker) {
  const startIdx = source.indexOf(startMarker);
  assert(startIdx !== -1, `Could not find start marker: ${startMarker}`);
  const endIdx = source.indexOf(endMarker, startIdx);
  assert(endIdx !== -1, `Could not find end marker: ${endMarker}`);
  return source.slice(startIdx, endIdx);
}

function compileRealVideoPlayerView() {
  const chatSource = fs.readFileSync(CHAT_SCREEN_PATH, 'utf8');
  const videoComponentSource = extractSlice(
    chatSource,
    'const VideoPlayerView = ',
    'const AudioPlayerView = ',
  );
  const videoStylesSource = extractSlice(
    chatSource,
    '  videoContainer: {',
    '  audioPlayer: {',
  );

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kookai-video-fullscreen-'));
  const harnessSource = `
import React, { useState, useEffect, useRef, useMemo } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, ActivityIndicator, Platform, PanResponder } from 'react-native';
import Svg, { Path } from 'react-native-svg';
import { useEvent, useEventListener } from 'expo';
import { VideoView, useVideoPlayer } from 'expo-video';

const styles = StyleSheet.create({
${videoStylesSource}
});

${videoComponentSource}

export { VideoPlayerView, styles };
`;

  const result = ts.transpileModule(harnessSource, {
    fileName: 'videoPlayerHarness.tsx',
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
    `Unexpected TS syntax diagnostics: ${JSON.stringify(result.diagnostics)}`,
  );

  const compiledPath = path.join(tmpDir, 'videoPlayerHarness.js');
  fs.writeFileSync(compiledPath, result.outputText, 'utf8');

  return {
    tmpDir,
    compiledPath,
  };
}

function createHarnessRuntime() {
  let hooks = [];
  let hookCursor = 0;
  let pendingEffects = [];
  let currentRefInstance = null;

  const playerState = {
    status: 'readyToPlay',
    playing: false,
    error: undefined,
    currentTime: 0,
    loop: true,
    playCalls: 0,
    pauseCalls: 0,
    replaceCalls: 0,
    play() {
      this.playing = true;
      this.playCalls += 1;
    },
    pause() {
      this.playing = false;
      this.pauseCalls += 1;
    },
    async replaceAsync() {
      this.replaceCalls += 1;
    },
  };

  const videoViewController = {
    enterFullscreenCalls: 0,
    shouldRejectNext: false,
    lastProps: null,
  };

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
        hooks[idx] = { deps };
        pendingEffects.push(effect);
      }
    },
    Fragment: 'Fragment',
    createElement(type, props, ...children) {
      const flatChildren = children.flat().filter((c) => c !== null && c !== undefined && c !== false);
      const node = { type, props: props || {}, children: flatChildren };
      if (type === MockVideoView) {
        videoViewController.lastProps = node.props;
        currentRefInstance = {
          async enterFullscreen() {
            videoViewController.enterFullscreenCalls += 1;
            if (videoViewController.shouldRejectNext) {
              videoViewController.shouldRejectNext = false;
              throw new Error('Fullscreen rejected');
            }
          },
        };
        if (props && props.ref && typeof props.ref === 'object') {
          props.ref.current = currentRefInstance;
        }
      }
      return node;
    },
  };

  function MockVideoView() {}

  const stubs = {
    react: mockReact,
    'react-native': {
      StyleSheet: {
        absoluteFill: { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0 },
        create: (s) => s,
      },
      Text: 'Text',
      View: 'View',
      TouchableOpacity: 'TouchableOpacity',
      ActivityIndicator: 'ActivityIndicator',
      Platform: { OS: 'android' },
      PanResponder: {
        create: (config) => ({
          panHandlers: {
            onStartShouldSetResponder: config.onStartShouldSetPanResponder,
            onResponderTerminationRequest: config.onPanResponderTerminationRequest,
            onResponderGrant: () =>
              config.onShouldBlockNativeResponder ? config.onShouldBlockNativeResponder() : true,
          },
        }),
      },
    },
    'react-native-svg': {
      __esModule: true,
      default: 'Svg',
      Svg: 'Svg',
      Path: 'Path',
    },
    expo: {
      useEvent(_player, eventName) {
        if (eventName === 'statusChange') {
          return { status: playerState.status, error: playerState.error };
        }
        if (eventName === 'playingChange') {
          return { isPlaying: playerState.playing };
        }
        return undefined;
      },
      useEventListener() {},
    },
    'expo-video': {
      VideoView: MockVideoView,
      useVideoPlayer(_source, setup) {
        if (setup) setup(playerState);
        return playerState;
      },
    },
  };

  function render(Component, props) {
    hookCursor = 0;
    pendingEffects = [];
    const tree = Component(props);
    const effects = pendingEffects.slice();
    pendingEffects = [];
    for (const eff of effects) {
      eff();
    }
    // Re-render once if effects updated state (e.g. setHasReady(true))
    hookCursor = 0;
    pendingEffects = [];
    const settledTree = Component(props);
    for (const eff of pendingEffects) {
      eff();
    }
    return settledTree;
  }

  function resetHooks() {
    hooks = [];
    hookCursor = 0;
    pendingEffects = [];
  }

  return { stubs, playerState, videoViewController, render, resetHooks };
}

function collectNodes(node, predicate, acc = []) {
  if (!node || typeof node !== 'object') return acc;
  if (predicate(node)) acc.push(node);
  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      collectNodes(child, predicate, acc);
    }
  }
  return acc;
}

function nodeText(node) {
  if (typeof node === 'string') return node;
  if (!node || typeof node !== 'object' || !Array.isArray(node.children)) return '';
  return node.children.map(nodeText).join('');
}

async function run() {
  const { tmpDir, compiledPath } = compileRealVideoPlayerView();
  const Module = require('module');
  const originalLoad = Module._load;
  const runtime = createHarnessRuntime();

  Module._load = function (request, parent, isMain) {
    if (Object.prototype.hasOwnProperty.call(runtime.stubs, request)) {
      return runtime.stubs[request];
    }
    return originalLoad.call(this, request, parent, isMain);
  };

  let realNow = 10000;
  const originalDateNow = Date.now;
  Date.now = () => realNow;

  try {
    const { VideoPlayerView, styles } = require(compiledPath);

    // 1. Paused ready state (exact screenshot scenario)
    const pausedTree = runtime.render(VideoPlayerView, {
      url: 'https://host.example/api/media/car.mp4?path=car.mp4',
      authToken: 'secret_token',
    });

    // Container must guard against parent message-bubble TouchableOpacity WITHOUT blocking native ExoPlayer controls
    assert.strictEqual(
      pausedTree.props.onStartShouldSetResponder(),
      true,
      'videoContainer should claim JS responder before parent message bubble',
    );
    assert.strictEqual(
      pausedTree.props.onResponderGrant(),
      false,
      'videoContainer must NOT block native ExoPlayer responder (blockNativeResponder === false)',
    );
    assert.strictEqual(
      pausedTree.props.onResponderTerminationRequest(),
      true,
      'videoContainer must allow parent ScrollView vertical scroll takeover',
    );

    // Center play overlay must NOT be a full-bleed TouchableOpacity blocking bottom-right fullscreen icon
    const fullScreenTouchables = collectNodes(
      pausedTree,
      (n) =>
        n.type === 'TouchableOpacity' &&
        n.props.style &&
        n.props.style.position === 'absolute' &&
        n.props.style.left === 0 &&
        n.props.style.right === 0 &&
        n.props.style.top === 0 &&
        n.props.style.bottom === 0,
    );
    assert.strictEqual(
      fullScreenTouchables.length,
      0,
      'No full-bleed TouchableOpacity may cover VideoView native controls while paused',
    );

    const centerOverlays = collectNodes(
      pausedTree,
      (n) => n.type === 'View' && n.props.style === styles.videoCenterPlayOverlay,
    );
    assert.strictEqual(centerOverlays.length, 1, 'Expected center play overlay container');
    assert.strictEqual(
      centerOverlays[0].props.pointerEvents,
      'box-none',
      'Center play overlay must use pointerEvents="box-none" so ExoPlayer controls stay clickable',
    );

    const scrims = collectNodes(
      pausedTree,
      (n) => n.type === 'View' && n.props.style === styles.videoPausedScrim,
    );
    assert.strictEqual(scrims.length, 1, 'Expected paused scrim');
    assert.strictEqual(scrims[0].props.pointerEvents, 'none', 'Paused scrim must use pointerEvents="none"');

    // Both Play and Fullscreen buttons must be visible and functional while paused
    const touchables = collectNodes(pausedTree, (n) => n.type === 'TouchableOpacity');
    const fullscreenBtn = touchables.find((n) => nodeText(n).includes('เต็มจอ'));
    const directPlayBtn = touchables.find((n) => nodeText(n).includes('เล่นวิดีโอ'));
    const centerPlayBtn = touchables.find((n) => nodeText(n).includes('▶'));

    assert(fullscreenBtn, 'Expected Fullscreen ("เต็มจอ") button while paused');
    assert(directPlayBtn, 'Expected Play ("เล่นวิดีโอ") button while paused');
    assert(centerPlayBtn, 'Expected Center ("▶") play button while paused');

    // Tapping Fullscreen while paused enters fullscreen immediately without accidentally toggling play
    await fullscreenBtn.props.onPress();
    assert.strictEqual(runtime.videoViewController.enterFullscreenCalls, 1);
    assert.strictEqual(runtime.playerState.playCalls, 0);

    // 2. Rapid double-tap within 600ms must NOT launch duplicate FullscreenPlayerActivity
    realNow += 120;
    await fullscreenBtn.props.onPress();
    assert.strictEqual(
      runtime.videoViewController.enterFullscreenCalls,
      1,
      'Double-tap within 600ms must be debounced',
    );

    // After onFullscreenExit fires, immediate re-entry works
    runtime.videoViewController.lastProps.onFullscreenExit();
    await fullscreenBtn.props.onPress();
    assert.strictEqual(
      runtime.videoViewController.enterFullscreenCalls,
      2,
      'Fullscreen button must work immediately after exiting fullscreen',
    );

    // 3. If enterFullscreen rejects, debounce resets so immediate retry works
    realNow += 1000;
    runtime.videoViewController.shouldRejectNext = true;
    await fullscreenBtn.props.onPress();
    assert.strictEqual(runtime.videoViewController.enterFullscreenCalls, 3);
    realNow += 50;
    await fullscreenBtn.props.onPress();
    assert.strictEqual(
      runtime.videoViewController.enterFullscreenCalls,
      4,
      'Failed enterFullscreen must reset debounce for immediate retry',
    );

    // 4. Playing state keeps Fullscreen button available while hiding center play overlay
    centerPlayBtn.props.onPress();
    assert.strictEqual(runtime.playerState.playing, true);
    const playingTree = runtime.render(VideoPlayerView, {
      url: 'https://host.example/api/media/car.mp4?path=car.mp4',
      authToken: 'secret_token',
    });
    const playingTouchables = collectNodes(playingTree, (n) => n.type === 'TouchableOpacity');
    assert(
      playingTouchables.some((n) => nodeText(n).includes('หยุดชั่วคราว')),
      'Expected Pause ("หยุดชั่วคราว") label while playing',
    );
    const playingFullscreenBtn = playingTouchables.find((n) => nodeText(n).includes('เต็มจอ'));
    assert(playingFullscreenBtn, 'Expected Fullscreen ("เต็มจอ") button while playing');
    assert(
      !playingTouchables.some((n) => nodeText(n).includes('▶')),
      'Center play button must hide while playing',
    );
    realNow += 1000;
    await playingFullscreenBtn.props.onPress();
    assert.strictEqual(runtime.videoViewController.enterFullscreenCalls, 5);

    // 5. Initial loading & error states hide Fullscreen button appropriately
    runtime.resetHooks();
    runtime.playerState.playing = false;
    runtime.playerState.status = 'loading';
    const loadingTree = runtime.render(VideoPlayerView, {
      url: 'https://host.example/api/media/loading.mp4',
    });
    assert(
      !collectNodes(loadingTree, (n) => n.type === 'TouchableOpacity').some((n) =>
        nodeText(n).includes('เต็มจอ'),
      ),
      'Fullscreen button should not render during initial loading',
    );

    runtime.playerState.status = 'error';
    runtime.playerState.error = { message: 'Network failed' };
    const errorTree = runtime.render(VideoPlayerView, {
      url: 'https://host.example/api/media/loading.mp4',
    });
    const errorTouchables = collectNodes(errorTree, (n) => n.type === 'TouchableOpacity');
    assert(
      errorTouchables.some((n) => nodeText(n).includes('ลองใหม่')),
      'Retry button must render on error',
    );
    assert(
      !errorTouchables.some((n) => nodeText(n).includes('เต็มจอ')),
      'Fullscreen button must not render on error overlay',
    );

    console.log('videoFullscreen: all 5 scenario suites passed.');
  } finally {
    Date.now = originalDateNow;
    Module._load = originalLoad;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

run().catch((err) => {
  console.error('videoFullscreen test failed:', err);
  process.exit(1);
});
