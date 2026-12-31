import React, { useState, useEffect, useRef, useMemo } from 'react';
import { StyleSheet, Text, View, TextInput, TouchableOpacity, ScrollView, ActivityIndicator, Alert, KeyboardAvoidingView, Platform, StatusBar, Animated, useColorScheme, Modal, Vibration, Easing, Keyboard, Image, Linking, Switch, AppState, PanResponder } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import * as ImagePicker from 'expo-image-picker';
import * as SecureStore from 'expo-secure-store';
import { apiCall, clearConnection, uploadMedia, loadConnection, getActiveBaseUrl, getCachedBaseUrl, invalidateCachedBaseUrl, ServerNode, getSavedServers, getActiveServer, setActiveServerId, updateServerAlias, removeServer, pingAllServers } from '../utils/api';
import ServerSwitcherModal from '../components/ServerSwitcherModal';
import PairingScreen from './PairingScreen';
import {
  MAX_PROMPT_ATTACHMENTS,
  getRemainingAttachmentSlots,
  appendLocalAttachments,
  getPromptAttachments,
  PromptAttachment,
} from '../utils/promptAttachments';
import {
  isModelCatalog,
  ModelCatalog,
  readCachedModelCatalog,
  writeCachedModelCatalog,
} from '../utils/modelCatalog';
import {
  ModelUsage,
  orderModelsByUsage,
  parseModelUsage,
  recordModelSelection,
  serializeModelUsage,
} from '../utils/modelOrdering';
import { getMediaType, resolveMediaUrl } from '../utils/mediaUrl';
import {
  formatResponseMetrics,
  isValidResponseMetrics,
  ResponseMetrics,
} from '../utils/responseMetrics';
import Svg, { Circle, Path } from 'react-native-svg';
import * as DocumentPicker from 'expo-document-picker';
import { useEvent, useEventListener } from 'expo';
import { VideoView, useVideoPlayer } from 'expo-video';
// Mock Audio namespaces and classes to avoid importing deprecated expo-av
namespace Audio {
  export type Sound = any;
  export type Recording = any;
}
const Audio = {
  requestPermissionsAsync: async () => ({ granted: false }),
  setAudioModeAsync: async (...args: any[]) => {},
  Recording: {
    createAsync: async (...args: any[]) => { throw new Error("Audio recording is not supported in this version."); }
  },
  RecordingOptionsPresets: {
    HIGH_QUALITY: {}
  },
  Sound: {
    createAsync: async (...args: any[]) => { throw new Error("Audio playback is not supported in this version."); }
  }
};

interface Message {
  role: 'user' | 'assistant';
  content: string;
  disabled?: boolean;
  metrics?: ResponseMetrics | null;
}

interface Conversation {
  id: string;
  title: string;
  project: string;
  provider?: AgentProvider;
  model?: string;
  effort?: CodexEffort | ClaudeEffort;
  speed?: CodexSpeed;
  thinking?: boolean;
}

interface ChatScreenProps {
  onDisconnect: () => void;
}

interface QuestionPayload {
  type: 'question';
  question: string;
  options: string[];
  allow_other?: boolean;
}

interface PromptSuggestion {
  name: string;
  desc: string;
  type: string;
}

interface QueuedPrompt {
id: string;
content: string;
attachments: PromptAttachment[];
model: string;
provider: AgentProvider;
effort: CodexEffort | ClaudeEffort;
speed: CodexSpeed;
thinking: boolean;
target: string;
project: string;
conversationId: string;
}

interface ChatTaskEvent {
seq: number;
type: 'progress' | 'error' | 'info' | 'warning' | string;
message: string;
}

interface RunningProjectTask {
  taskId: string;
  isPendingStart?: boolean;
  batchId?: string | null;
  workspace: string;
  conversationId: string;
  originalConversationId: string;
  message: string;
  status: string;
  events: ChatTaskEvent[];
  lastSeq: number;
  provider?: AgentProvider;
}

interface HarnessProfile {
  id: string;
  cli_id: string;
  label: string;
  is_default: boolean;
  status: string;
}

type SettingsTab = 'general' | 'diagnostics';
type ThemeMode = 'system' | 'light' | 'dark';
type AgentProvider = 'agy' | 'codex' | 'claude' | 'kimi' | 'xai' | 'muse' | 'deepseek' | 'zai' | 'local';
type CodexEffort = 'Light' | 'Medium' | 'High' | 'Extra High' | 'Max' | 'Ultra' | 'Persistent';
type CodexSpeed = 'Standard' | 'Fast';
type ClaudeEffort = 'Low' | 'Medium' | 'High' | 'Extra' | 'Max';
type UsageBucketKey = 'gemini' | 'claude' | 'gpt' | 'xai' | 'muse' | 'deepseek' | 'zai' | 'local';
type UsagePeriodKey = 'Weekly' | 'Hourly';

interface ModelOption {
  supportsLocalThinking?: boolean;
  value: string;
  label?: string;
  desc: string;
  provider: AgentProvider;
  badge?: string;
  usageBucket?: UsageBucketKey;
  supportsUltra?: boolean;
  codexEfforts?: string[];
  supportsFast?: boolean;
  supportsClaudeEffort?: boolean;
  supportsClaudeExtra?: boolean;
  claudeEfforts?: ClaudeEffort[];
  thinkingRequired?: boolean;
}

const colors = {
  dark: {
    bgPrimary: '#0f1115',     // Sidebar background
    bgSecondary: '#181b22',   // Chat panel background
    bgActive: '#222630',      // Selected conversation
    bgInput: '#22262f',       // Text input container background
    borderColor: '#2e3543',
    textPrimary: '#f3f4f6',
    textSecondary: '#9ca3af',
    textMuted: '#6b7280',
    accent: '#3b82f6',
    statusGreen: '#34d399',
    statusYellow: '#fbbf24',
    statusRed: '#f87171',
  },
  light: {
    bgPrimary: '#f8f9fa',
    bgSecondary: '#ffffff',
    bgActive: '#eaeaea',
    bgInput: '#eaeaea',
    borderColor: '#e5e7eb',
    textPrimary: '#1f2937',
    textSecondary: '#4b5563',
    textMuted: '#9ca3af',
    accent: '#2563eb',
    statusGreen: '#10b981',
    statusYellow: '#d97706',
    statusRed: '#ef4444',
  }
};

const FALLBACK_MODELS: ModelOption[] = [
  { value: "Gemini 4 Hydrogen (XHigh)", desc: "Google experimental frontier model with maximum reasoning effort", provider: "agy", badge: "Hydrogen" },
  { value: "Gemini 4 Hydrogen (High)", desc: "Google experimental frontier model with high reasoning effort", provider: "agy", badge: "Hydrogen" },
  { value: "Gemini 4 Hydrogen (Medium)", desc: "Google experimental frontier model with balanced reasoning effort", provider: "agy", badge: "Hydrogen" },
  { value: "Gemini 4 Hydrogen (Low)", desc: "Google experimental frontier model with fast reasoning effort", provider: "agy", badge: "Hydrogen" },
  { value: "Gemini 4 Argon (High)", desc: "Google flagship frontier reasoning model", provider: "agy", badge: "Argon" },
  { value: "Gemini 4 Argon (Medium)", desc: "Balanced frontier reasoning model", provider: "agy", badge: "Argon" },
  { value: "Gemini 4 Argon (Low)", desc: "Fast frontier reasoning model", provider: "agy", badge: "Argon" },
  { value: "Gemini 3.8 Flash (High)", desc: "Fastest response, ideal for coding tasks", provider: "agy" },
  { value: "Gemini 3.8 Flash (Medium)", desc: "Balanced speed and performance", provider: "agy" },
  { value: "Gemini 3.8 Flash (Low)", desc: "Fast, low resource usage", provider: "agy" },
  { value: "Gemini 3.7 Flash (High)", desc: "Fastest response, ideal for coding tasks", provider: "agy" },
  { value: "Gemini 3.7 Flash (Medium)", desc: "Balanced speed and performance", provider: "agy" },
  { value: "Gemini 3.7 Flash (Low)", desc: "Fast, low resource usage", provider: "agy" },
  { value: "Gemini 3.6 Flash (High)", desc: "Fastest response, ideal for coding tasks", provider: "agy" },
  { value: "Gemini 3.6 Flash (Medium)", desc: "Balanced speed and performance", provider: "agy" },
  { value: "Gemini 3.6 Flash (Low)", desc: "Fast, low resource usage", provider: "agy" },
  { value: "Gemini 3.5 Flash (High)", desc: "Fastest response, ideal for coding tasks", provider: "agy" },
  { value: "Gemini 3.5 Flash (Medium)", desc: "Balanced speed and performance", provider: "agy" },
  { value: "Gemini 3.5 Flash (Low)", desc: "Fast, low resource usage", provider: "agy" },
  { value: "Gemini 3.1 Pro (High)", desc: "Deep reasoning, complex tasks", provider: "agy" },
  { value: "Gemini 3.1 Pro (Low)", desc: "Enhanced logic reasoning", provider: "agy" },
  { value: "Claude Opus 5.5 (High)", desc: "Anthropic Claude Opus 5.5 (High) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Opus 5.5 (Medium)", desc: "Anthropic Claude Opus 5.5 (Medium) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Opus 5.5 (Low)", desc: "Anthropic Claude Opus 5.5 (Low) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Sonnet 5.5 (High)", desc: "Anthropic Claude Sonnet 5.5 (High) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Sonnet 5.5 (Medium)", desc: "Anthropic Claude Sonnet 5.5 (Medium) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Sonnet 5.5 (Low)", desc: "Anthropic Claude Sonnet 5.5 (Low) model", provider: "claude", badge: "Claude", usageBucket: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Claude Sonnet 4.6 (Thinking)", desc: "Advanced reasoning with thinking trace", provider: "agy" },
  { value: "Claude Opus 4.6 (Thinking)", desc: "Highest reasoning capacity model", provider: "agy" },
  { value: "GPT-OSS 120B (Medium)", desc: "Open-source large scale LLM", provider: "agy" },
  { value: "GLM 5.2", desc: "Z.ai flagship agentic coding model via OpenCode", provider: "zai", badge: "GLM", usageBucket: "zai", thinkingRequired: true },
  { value: "GLM 5 Turbo", desc: "Fast Z.ai coding model for everyday development", provider: "zai", badge: "GLM", usageBucket: "zai", thinkingRequired: true },
  { value: "GLM 4.7", desc: "Balanced Z.ai coding model", provider: "zai", badge: "GLM", usageBucket: "zai", thinkingRequired: true },
  { value: "GLM 4.5 Air", desc: "Lightweight and fast Z.ai coding model", provider: "zai", badge: "GLM", usageBucket: "zai", thinkingRequired: true },
  { value: "DeepSeek Pro 0813", desc: "DeepSeek flagship reasoning and coding model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek", thinkingRequired: true },
  { value: "DeepSeek V4", desc: "DeepSeek next-generation flagship model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek" },
  { value: "DeepSeek R1", desc: "DeepSeek open reasoning model with advanced chain-of-thought", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek", thinkingRequired: true },
  { value: "DeepSeek V3", desc: "DeepSeek 671B parameter Mixture-of-Experts chat model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek" },
  { value: "DeepSeek Coder V2.5", desc: "DeepSeek specialized code generation and refactoring model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek" },
  { value: "DeepSeek Coder 33B", desc: "DeepSeek open-weights 33B code generation model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek" },
  { value: "DeepSeek Math 7B", desc: "DeepSeek specialized mathematical reasoning model", provider: "deepseek", badge: "DeepSeek", usageBucket: "deepseek" },
  { value: "Kimi K3", desc: "Native multimodal model for long-horizon coding", provider: "kimi", badge: "Kimi", usageBucket: "gpt", thinkingRequired: true },
  { value: "Grok 4.6", desc: "xAI next-generation flagship model for complex reasoning and coding", provider: "xai", badge: "Grok", usageBucket: "xai", supportsClaudeEffort: true, claudeEfforts: ["Low", "Medium", "High"], thinkingRequired: true },
  { value: "Grok 4.5", desc: "xAI flagship model for coding, agents, and knowledge work", provider: "xai", badge: "Grok", usageBucket: "xai", supportsClaudeEffort: true, claudeEfforts: ["Low", "Medium", "High"], thinkingRequired: true },
  { value: "Grok 4.20 Reasoning", desc: "High-performance Grok model with reasoning", provider: "xai", badge: "Grok", usageBucket: "xai", thinkingRequired: true },
  { value: "Grok 4.20 Non-Reasoning", desc: "Low-latency Grok 4.20 without reasoning", provider: "xai", badge: "Grok", usageBucket: "xai" },
  { value: "Grok Build 0.1", desc: "xAI model trained for agentic coding workflows", provider: "xai", badge: "Grok", usageBucket: "xai", thinkingRequired: true },
  { value: "Muse Spark 1.2", desc: "Meta flagship model for autonomous coding and multi-agent reasoning", provider: "muse", badge: "Muse", usageBucket: "muse", supportsClaudeEffort: true, claudeEfforts: ["Low", "Medium", "High"], thinkingRequired: true },
  { value: "Fable 5.1", desc: "Anthropic Fable 5.1 next-generation agent model", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true, thinkingRequired: true },
  { value: "Fable 5", desc: "For your toughest challenges", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true, thinkingRequired: true },
  { value: "Opus 5.5", desc: "For complex work and everyday tasks", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Opus 5", desc: "For complex tasks", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Sonnet 5.5", desc: "Anthropic Sonnet 5.5 balanced performance and speed", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Sonnet 5", desc: "Most efficient for everyday tasks", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Haiku 5.5", desc: "Anthropic Haiku 5.5 fast reasoning and execution", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Haiku 4.5", desc: "Fastest for quick answers", provider: "claude" },
  { value: "Opus 4.8", desc: "Previous generation Opus", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Opus 4.7", desc: "Previous generation Opus", provider: "claude", supportsClaudeEffort: true, supportsClaudeExtra: true },
  { value: "Opus 4.6", desc: "Legacy Opus model", provider: "claude", supportsClaudeEffort: true },
  { value: "Opus 3", desc: "Legacy Opus model", provider: "claude" },
  { value: "Sonnet 4.6", desc: "Previous generation Sonnet", provider: "claude", supportsClaudeEffort: true },
  { value: "6.1 Sol", desc: "Latest workhorse model for coding and everyday work", provider: "codex", supportsUltra: true, supportsFast: true },
  { value: "6 Astra", desc: "Our most capable model for complex, demanding work", provider: "codex", supportsUltra: true, supportsFast: true },
  { value: "5.6 Sol", desc: "Codex for complex, open-ended work", provider: "codex", supportsUltra: true, supportsFast: true },
  { value: "5.6 Terra", desc: "Codex everyday all-rounder", provider: "codex", supportsUltra: true, supportsFast: true },
  { value: "5.6 Luna", desc: "Codex for clear, repeatable work", provider: "codex", supportsFast: true },
  { value: "5.5", desc: "Codex GPT-5.5", provider: "codex", supportsFast: true },
  { value: "5.4", desc: "Codex GPT-5.4", provider: "codex", supportsFast: true },
  { value: "5.4 Mini", desc: "Compact Codex model", provider: "codex" },
];

let activeModelsList: ModelOption[] = FALLBACK_MODELS;
let activeDefaultModel = "Gemini 4 Argon (High)";

const catalogToModelOptions = (catalog: ModelCatalog): ModelOption[] => (
  catalog.models
    .filter((model) => model.enabled)
    .map((model) => ({
      value: model.id,
      label: model.label,
      desc: model.description,
      provider: model.provider,
      badge: model.badge,
      usageBucket: model.usage_bucket,
      supportsUltra: model.capabilities.effort.includes('Ultra'),
      codexEfforts: model.provider === 'codex' ? model.capabilities.effort : undefined,
      supportsFast: model.capabilities.speed.includes('Fast'),
      supportsClaudeEffort: ['claude', 'xai', 'muse'].includes(model.provider) && model.capabilities.effort.length > 0,
      supportsClaudeExtra: model.capabilities.effort.includes('Extra'),
      claudeEfforts: model.capabilities.effort as ClaudeEffort[],
      thinkingRequired: model.capabilities.thinking_required,
      supportsLocalThinking: model.provider === "local" && model.capabilities.thinking,
    }))
);

const codexEffortList: { value: CodexEffort; desc: string }[] = [
  { value: "Light", desc: "Quick, well-scoped tasks" },
  { value: "Medium", desc: "Balanced speed and depth" },
  { value: "High", desc: "Difficult multi-step tasks" },
  { value: "Extra High", desc: "Deep reasoning for complex tasks" },
  { value: "Max", desc: "Maximum reasoning for the hardest problems" },
  { value: "Ultra", desc: "Parallel subagents for complex work" },
  { value: "Persistent", desc: "Keep working on long-running tasks" },
];

const codexSpeedList: { value: CodexSpeed; desc: string }[] = [
  { value: "Standard", desc: "Default speed" },
  { value: "Fast", desc: "1.5x speed, more usage" },
];
const claudeEffortList: { value: ClaudeEffort; desc: string }[] = [
  { value: "Low", desc: "Quick replies to simple questions" },
  { value: "Medium", desc: "Light, casual tasks" },
  { value: "High", desc: "Balanced for everyday work" },
  { value: "Extra", desc: "Complex, detailed work" },
  { value: "Max", desc: "The hardest problems; takes longest" },
];

const getModelOption = (modelName: string) => activeModelsList.find(
  (model) => model.value === modelName || model.label === modelName
);
const getModelLabel = (modelName: string) => getModelOption(modelName)?.label || modelName;
const isCodexModel = (modelName: string) => getModelOption(modelName)?.provider === "codex";
const isClaudeModel = (modelName: string) => getModelOption(modelName)?.provider === "claude";
const isKimiModel = (modelName: string) => getModelOption(modelName)?.provider === "kimi";
const isXaiModel = (modelName: string) => getModelOption(modelName)?.provider === "xai";
const isMuseModel = (modelName: string) => getModelOption(modelName)?.provider === "muse";
const isDeepSeekModel = (modelName: string) => getModelOption(modelName)?.provider === "deepseek";
const usesClaudeStyleControls = (modelName: string) => (
  isClaudeModel(modelName) || isXaiModel(modelName) || isMuseModel(modelName) || !!getModelOption(modelName)?.supportsLocalThinking
);
const showsClaudeStyleControls = (modelName: string) => {
  const model = getModelOption(modelName);
  return isClaudeModel(modelName) || isXaiModel(modelName) || isMuseModel(modelName) || !!getModelOption(modelName)?.supportsLocalThinking || (
    !!model?.supportsClaudeEffort
  );
};
const getClaudeEfforts = (modelName: string) => {
  const model = getModelOption(modelName);
  if (!model?.supportsClaudeEffort) return [];
  if (model.claudeEfforts?.length) {
    return claudeEffortList.filter((item) => model.claudeEfforts?.includes(item.value));
  }
  return model.supportsClaudeExtra
    ? claudeEffortList
    : claudeEffortList.filter((item) => item.value !== "Extra");
};
const getCodexEfforts = (modelName: string) => {
  const model = getModelOption(modelName);
  if (model?.provider !== 'codex') return [];
  if (model.codexEfforts) {
    return codexEffortList.filter((item) => model.codexEfforts?.includes(item.value));
  }
  // Offline fallback models only advertise the original levels.
  return codexEffortList.filter(({ value }) =>
    value !== 'Persistent' && value !== 'Max' && (value !== 'Ultra' || model.supportsUltra)
  );
};
const resolveCodexEffort = (modelName: string, preferred: CodexEffort): CodexEffort => {
  const choices = getCodexEfforts(modelName);
  if (!choices.length || choices.some(({ value }) => value === preferred)) return preferred;
  return choices.some(({ value }) => value === 'Medium') ? 'Medium' : choices[0].value;
};
const getCodexSpeeds = (modelName: string) => (
  getModelOption(modelName)?.supportsFast
    ? codexSpeedList
    : codexSpeedList.filter((item) => item.value !== "Fast")
);

type ClaudeRateLimitsField = 'claudeRateLimits' | 'antigravityClaudeRateLimits';

const getUsageBucketForModel = (modelName: string, planName?: string): {
  key: UsageBucketKey;
  title: string;
  note?: string;
  rateLimitsField?: ClaudeRateLimitsField;
} => {
  const catalogBucket = getModelOption(modelName)?.usageBucket;
  if (isCodexModel(modelName)) {
    return {
      key: 'gpt',
      title: 'GPT Models (Codex / ChatGPT)',
      note: 'Codex models draw from your ChatGPT/Codex GPT usage budget.',
    };
  }
  if (isKimiModel(modelName)) {
    return {
      key: 'gpt',
      title: 'Kimi Models (KookAI)',
      note: 'Kimi usage is grouped in the KookAI model usage budget.',
    };
  }
  if (isXaiModel(modelName)) {
    return {
      key: 'xai',
      title: 'Grok Models (xAI)',
      note: 'Grok usage and billing are managed by your xAI account.',
    };
  }
  if (isMuseModel(modelName)) {
    return {
      key: 'muse',
      title: 'Muse Models (Meta AI)',
      note: 'Muse Code usage is managed by Meta Model API.',
    };
  }
  if (getModelOption(modelName)?.provider === 'zai') {
    return {
      key: 'zai',
      title: 'GLM Models (Z.ai Coding Plan)',
      note: 'GLM usage is managed by your Z.ai Coding Plan account.',
    };
  }

  const lowered = getModelLabel(modelName).toLowerCase();
  if (catalogBucket === 'gemini' || lowered.includes('gemini')) {
    const plan = planName || 'Plan unavailable';
    return { key: 'gemini', title: `Gemini Models (${plan})` };
  }
  if (catalogBucket === 'gpt' || lowered.includes('gpt') || lowered.includes('kimi')) {
    return { key: 'gpt', title: 'GPT Models (KookAI)' };
  }
  if (getModelOption(modelName)?.provider === 'agy') {
    return {
      key: 'claude',
      title: `Claude Models (Antigravity${planName ? ` · ${planName}` : ''})`,
      note: 'Claude models served through Antigravity use your Antigravity quota.',
      rateLimitsField: 'antigravityClaudeRateLimits',
    };
  }
  return {
    key: 'claude',
    title: 'Claude Models (Claude Code)',
    note: "Claude account limits as reported by Claude Code on KookAI's most recent Claude run.",
    rateLimitsField: 'claudeRateLimits',
  };
};

type UsageProviderId = 'claude' | 'codex' | 'antigravity' | 'antigravity_claude' | 'kimi' | 'grok' | 'muse' | 'deepseek' | 'zai' | 'local';

const USAGE_PROVIDER_ORDER: UsageProviderId[] = ['claude', 'codex', 'antigravity', 'antigravity_claude', 'kimi', 'grok', 'muse', 'deepseek', 'zai'];
const USAGE_PROVIDER_NAMES: Record<UsageProviderId, string> = {
  claude: 'Claude Code',
  codex: 'Codex (ChatGPT)',
  antigravity: 'Gemini (Antigravity)',
  antigravity_claude: 'Claude & GPT via Antigravity',
  kimi: 'Kimi Code',
  grok: 'Grok Build (xAI)',
  muse: 'Muse Code (Meta)',
  deepseek: 'DeepSeek',
  zai: 'GLM (Z.ai Coding Plan)',
  local: 'Local LLM',
};
const USAGE_STATUS_LABELS: Record<string, string> = {
  ok: 'Live',
  local: 'Unlimited',
  stale: 'Last run',
  not_logged_in: 'Not signed in',
  token_expired: 'Sign-in expired',
  auth_rejected: 'Key rejected',
  unsupported: 'No usage API',
  unavailable: 'Unavailable',
};

// Which provider account meters the selected model (mirrors static/script.js).
const getUsageProviderIdForModel = (modelName: string): UsageProviderId => {
  const option = getModelOption(modelName);
  const provider = option?.provider;
  if (provider === 'local') return 'local';
  if (provider === 'codex') return 'codex';
  if (provider === 'xai') return 'grok';
  if (provider === 'muse') return 'muse';
  if (provider === 'kimi') return 'kimi';
  if (provider === 'deepseek') return 'deepseek';
  if (provider === 'zai') return 'zai';
  if (provider === 'agy') {
    // Antigravity meters Gemini separately from the Claude/GPT models it serves.
    return option?.usageBucket === 'claude' || option?.usageBucket === 'gpt' ? 'antigravity_claude' : 'antigravity';
  }
  if (provider === 'claude') return 'claude';
  const lowered = getModelLabel(modelName).toLowerCase();
  if (lowered.includes('gemini')) return 'antigravity';
  if (lowered.includes('kimi')) return 'kimi';
  if (lowered.includes('glm')) return 'zai';
  if (lowered.includes('deepseek')) return 'deepseek';
  if (lowered.includes('grok')) return 'grok';
  if (lowered.includes('muse')) return 'muse';
  if (lowered.includes('gpt')) return 'codex';
  return 'claude';
};

const usageWindowDisplayPercent = (win: any, mode: 'usage' | 'remaining') => {
  const used = Number(win?.usedPercent ?? 0);
  const remaining = Number(win?.remainingPercent ?? Math.max(0, 100 - used));
  return mode === 'usage' ? used : remaining;
};

const formatUsageBalance = (balance: any) => {
  const total = Number(balance?.total);
  const amount = Number.isFinite(total) ? total.toFixed(2) : '—';
  return `${amount} ${balance?.currency || ''}`.trim();
};

const summarizeUsageProvider = (provider: any, mode: 'usage' | 'remaining') => {
  if (!provider) return 'No data';
  if (provider.available) {
    const parts: string[] = (provider.windows || []).map((win: any) => {
      const short = win.kind === 'five_hour' ? '5h' : win.kind === 'weekly' ? 'Weekly' : win.kind === 'monthly' ? 'Monthly' : (win.label || win.id);
      return `${short} ${usageWindowDisplayPercent(win, mode).toFixed(0)}%${mode === 'usage' ? '' : ' left'}`;
    });
    (provider.balances || []).forEach((balance: any) => parts.push(`Balance ${formatUsageBalance(balance)}`));
    return (parts.join(' · ') || 'No windows reported') + (provider.status === 'stale' ? " (from KookAI's last Claude run)" : '');
  }
  return provider.description || USAGE_STATUS_LABELS[provider.status] || 'Unavailable';
};

const targetsList = [
  { value: "Sandbox", desc: "Execute in a secure local sandbox" },
  { value: "Real", desc: "Execute directly on your host machine (default)" }
];

const DEFAULT_EXECUTION_TARGET = "Real";

const speechLanguageList = [
  { value: "th-TH", desc: "Thai" },
  { value: "en-US", desc: "English" }
];

const themeModeList: { value: ThemeMode; desc: string }[] = [
  { value: "system", desc: "System" },
  { value: "light", desc: "Light" },
  { value: "dark", desc: "Dark" }
];

const PREFERENCE_KEYS = {
  model: 'settings_default_model',
  target: 'settings_default_target',
  speechLang: 'settings_speech_lang',
  themeMode: 'settings_theme_mode',
  fontSize: 'settings_font_size',
  codexEffort: 'settings_codex_effort',
  codexSpeed: 'settings_codex_speed',
  claudeEffort: 'settings_claude_effort',
  claudeThinking: 'settings_claude_thinking',
  localThinking: 'settings_local_thinking',
  convoId: 'last_selected_convo_id',
  project: 'last_selected_project',
  modelUsage: 'settings_model_usage',
};

const slashCommands: PromptSuggestion[] = [
  { name: "/watch", desc: "Watch & analyze video (URL or local path)", type: "Command" },
  { name: "/fable5", desc: "Fable-5 high-reliability 8-step framework", type: "Command" },
  { name: "/impeccable", desc: "Craft out-of-distribution UI design & polish", type: "Command" },
  { name: "/impeccable audit", desc: "Technical UI checks (a11y, perf, responsive)", type: "Command" },
  { name: "/impeccable polish", desc: "Final quality pass before shipping UI", type: "Command" },
  { name: "/impeccable critique", desc: "UX review with heuristic scoring", type: "Command" },
  { name: "/impeccable bolder", desc: "Amplify safe or bland designs", type: "Command" },
  { name: "/impeccable quieter", desc: "Tone down aggressive or overstimulating UI", type: "Command" },
  { name: "/impeccable harden", desc: "Production-ready: errors, i18n, edge cases", type: "Command" },
  { name: "/goal", desc: "Initiate goal mode checklist", type: "Command" },
  { name: "/browser", desc: "Launch browser automation tool", type: "Command" },
  { name: "/grill-me", desc: "Launch requirements audit survey", type: "Command" },
  { name: "/grill-with-docs", desc: "Doc-driven architecture alignment", type: "Command" },
  { name: "/help", desc: "Show prompt help context panel", type: "Command" },
];

const USAGE_LIMIT_TIMEOUT_MS = 15000;
const DEFAULT_USAGE_LIMIT_DATA = {
  antigravityPlan: null,
  geminiWeeklyPercent: 0,
  geminiHourlyPercent: 0,
  claudeWeeklyPercent: 0,
  claudeHourlyPercent: 0,
  gptWeeklyPercent: 0,
  gptHourlyPercent: 0,
  geminiWeeklyUsed: 0,
  geminiWeeklyLimit: 10000000,
  geminiHourlyUsed: 0,
  geminiHourlyLimit: 1000000,
  claudeWeeklyUsed: 0,
  claudeWeeklyLimit: 100000000,
  claudeHourlyUsed: 0,
  claudeHourlyLimit: 10000000,
  gptWeeklyUsed: 0,
  gptWeeklyLimit: 100000000,
  gptHourlyUsed: 0,
  gptHourlyLimit: 10000000,
  codexRateLimits: null,
  codexUsageNote: "Codex GPT models use your ChatGPT/Codex account rate limit.",
};

const getSpeechRecognitionModule = () => {
  try {
    return require('expo-speech-recognition').ExpoSpeechRecognitionModule;
  } catch (err) {
    console.log("expo-speech-recognition native module not loaded:", err);
    return null;
  }
};

const parseQuestionPayload = (content: string): QuestionPayload | null => {
  try {
    let clean = content.trim();
    const jsonMatch = clean.match(/(\{[\s\S]*?"type"\s*:\s*"question"[\s\S]*?\})/);
    if (jsonMatch) {
      clean = jsonMatch[1].trim();
    } else {
      if (clean.startsWith('```json')) clean = clean.slice(7);
      if (clean.startsWith('```')) clean = clean.slice(3);
      if (clean.endsWith('```')) clean = clean.slice(0, -3);
      clean = clean.trim();
    }
    const parsed = JSON.parse(clean);
    if (
      parsed?.type === 'question' &&
      typeof parsed.question === 'string' &&
      Array.isArray(parsed.options)
    ) {
      return {
        type: 'question',
        question: parsed.question,
        options: parsed.options.filter((option: unknown) => typeof option === 'string'),
        allow_other: Boolean(parsed.allow_other),
      };
    }
  } catch {
    return null;
  }

  return null;
};

const getBadgeStyles = (modelName: string, isDark: boolean) => {
  const option = getModelOption(modelName);
  const catalogBadge = option?.badge;
  const name = getModelLabel(modelName).toLowerCase();
  if (option?.provider === 'local') {
    return isDark
      ? { text: catalogBadge || 'Local', bg: 'rgba(20, 184, 166, 0.16)', color: '#2dd4bf' }
      : { text: catalogBadge || 'Local', bg: '#ccfbf1', color: '#0f766e' };
  }
  if (isCodexModel(modelName)) {
    return isDark
      ? { text: catalogBadge || 'Codex', bg: 'rgba(16, 185, 129, 0.15)', color: '#34d399' }
      : { text: catalogBadge || 'Codex', bg: '#d1fae5', color: '#047857' };
  }
  if (isClaudeModel(modelName)) {
    return isDark
      ? { text: catalogBadge || 'Claude', bg: 'rgba(139, 92, 246, 0.15)', color: '#a78bfa' }
      : { text: catalogBadge || 'Claude', bg: '#f3e8ff', color: '#7c3aed' };
  }
  if (isXaiModel(modelName)) {
    return isDark
      ? { text: catalogBadge || 'Grok', bg: 'rgba(255, 255, 255, 0.12)', color: '#f3f4f6' }
      : { text: catalogBadge || 'Grok', bg: '#e5e7eb', color: '#111827' };
  }
  if (isMuseModel(modelName)) {
    return isDark
      ? { text: catalogBadge || 'Muse', bg: 'rgba(236, 72, 153, 0.15)', color: '#f472b6' }
      : { text: catalogBadge || 'Muse', bg: '#fce7f3', color: '#db2777' };
  }
  if (name.includes('argon')) {
    return isDark
      ? { text: catalogBadge || 'Argon', bg: 'rgba(99, 102, 241, 0.15)', color: '#818cf8' }
      : { text: catalogBadge || 'Argon', bg: '#e0e7ff', color: '#4f46e5' };
  }
  if (name.includes('hydrogen')) {
    return isDark
      ? { text: catalogBadge || 'Hydrogen', bg: 'rgba(14, 165, 233, 0.15)', color: '#38bdf8' }
      : { text: catalogBadge || 'Hydrogen', bg: '#e0f2fe', color: '#0284c7' };
  }
  if (name.includes('flash')) {
    return isDark
      ? { text: 'Flash', bg: 'rgba(245, 158, 11, 0.15)', color: '#fbbf24' }
      : { text: 'Flash', bg: '#fef3c7', color: '#d97706' };
  }
  if (name.includes('pro')) {
    return isDark
      ? { text: 'Pro', bg: 'rgba(59, 130, 246, 0.15)', color: '#60a5fa' }
      : { text: 'Pro', bg: '#dbeafe', color: '#2563eb' };
  }
  if (name.includes('claude')) {
    return isDark
      ? { text: 'Claude', bg: 'rgba(139, 92, 246, 0.15)', color: '#a78bfa' }
      : { text: 'Claude', bg: '#f3e8ff', color: '#7c3aed' };
  }
  if (name.includes('gpt')) {
    return isDark
      ? { text: 'GPT', bg: 'rgba(16, 185, 129, 0.15)', color: '#34d399' }
      : { text: 'GPT', bg: '#ecfdf5', color: '#059669' };
  }
  if (name.includes('kimi')) {
    return isDark
      ? { text: catalogBadge || 'Kimi', bg: 'rgba(6, 182, 212, 0.15)', color: '#22d3ee' }
      : { text: catalogBadge || 'Kimi', bg: '#cffafe', color: '#0e7490' };
  }
  return isDark
    ? { text: catalogBadge || 'AI', bg: 'rgba(107, 114, 128, 0.15)', color: '#9ca3af' }
    : { text: catalogBadge || 'AI', bg: '#e5e7eb', color: '#4b5563' };
};

const VideoPlayerView = ({ url, authToken }: { url: string; authToken?: string }) => {
  const videoViewRef = useRef<VideoView>(null);
  const lastFullscreenPressAtRef = useRef(0);
  const videoTouchGuard = useMemo(
    () =>
      PanResponder.create({
        onStartShouldSetPanResponder: () => true,
        onPanResponderTerminationRequest: () => true,
        onShouldBlockNativeResponder: () => false,
      }),
    [],
  );
  const source = React.useMemo(() => ({
    uri: url,
    contentType: 'progressive' as const,
    useCaching: false,
    headers: authToken && url.includes('/api/media')
      ? { Authorization: `Bearer ${authToken}` }
      : undefined,
  }), [authToken, url]);
  const player = useVideoPlayer(source, (videoPlayer) => {
    videoPlayer.loop = false;
  });
  const statusEvent = useEvent(player, 'statusChange', {
    status: player.status,
    error: undefined,
  });
  const playingEvent = useEvent(player, 'playingChange', {
    isPlaying: player.playing,
  });
  const status = statusEvent?.status ?? player.status;
  const isPlaying = playingEvent?.isPlaying ?? player.playing;
  const playerError = statusEvent?.error?.message;
  const [hasReady, setHasReady] = useState(false);

  useEffect(() => {
    setHasReady(false);
  }, [url]);

  useEffect(() => {
    if (status === 'readyToPlay') {
      setHasReady(true);
    }
  }, [status]);

  useEventListener(player, 'playToEnd', () => {
    try {
      player.currentTime = 0;
      player.pause();
    } catch {
      // Fallback for unexpected player state
    }
  });

  const retry = async () => {
    await player.replaceAsync(source);
    player.play();
  };

  const togglePlayback = () => {
    if (isPlaying) {
      player.pause();
    } else {
      if (player.status === 'idle') {
        try {
          player.currentTime = 0;
        } catch {}
      }
      player.play();
    }
  };

  const enterFullscreen = async () => {
    const view = videoViewRef.current;
    if (!view) {
      return;
    }
    const now = Date.now();
    if (now - lastFullscreenPressAtRef.current < 600) {
      return;
    }
    lastFullscreenPressAtRef.current = now;
    try {
      await view.enterFullscreen();
    } catch {
      lastFullscreenPressAtRef.current = 0;
    }
  };

  // Only show the loading spinner during initial load before reaching readyToPlay
  const isLoading = status === 'loading' || (status === 'idle' && !hasReady);
  const canControlVideo = (hasReady || status === 'readyToPlay') && status !== 'error';

  return (
    <View style={styles.videoContainer} {...videoTouchGuard.panHandlers}>
      <VideoView
        ref={videoViewRef}
        player={player}
        style={styles.videoPlayer}
        nativeControls
        contentFit="contain"
        fullscreenOptions={{ enable: true }}
        playsInline
        surfaceType={Platform.OS === 'android' ? 'textureView' : undefined}
        onFullscreenEnter={() => {
          lastFullscreenPressAtRef.current = Date.now();
        }}
        onFullscreenExit={() => {
          lastFullscreenPressAtRef.current = 0;
        }}
      />
      {isLoading && (
        <View style={styles.videoStatusOverlay} pointerEvents="none">
          <ActivityIndicator size="large" color="#ffffff" />
        </View>
      )}
      {status === 'error' && (
        <View style={styles.videoStatusOverlay}>
          <Text style={styles.videoErrorText} numberOfLines={3}>
            {playerError || 'โหลดวิดีโอไม่สำเร็จ'}
          </Text>
          <TouchableOpacity style={styles.videoRetryButton} onPress={() => void retry()}>
            <Text style={styles.videoRetryButtonText}>ลองใหม่</Text>
          </TouchableOpacity>
        </View>
      )}
      {!isPlaying && !isLoading && status !== 'error' && (
        <>
          <View style={styles.videoPausedScrim} pointerEvents="none" />
          <View style={styles.videoCenterPlayOverlay} pointerEvents="box-none">
            <TouchableOpacity
              style={styles.videoCenterPlayButton}
              activeOpacity={0.8}
              hitSlop={{ top: 10, bottom: 10, left: 10, right: 10 }}
              accessibilityRole="button"
              accessibilityLabel="เล่นวิดีโอ"
              onPress={togglePlayback}
            >
              <Text style={styles.videoCenterPlayIcon}>▶</Text>
            </TouchableOpacity>
          </View>
        </>
      )}
      {canControlVideo && (
        <View style={styles.videoTopControlsRow} pointerEvents="box-none">
          <TouchableOpacity
            style={styles.videoDirectPlayButton}
            activeOpacity={0.85}
            accessibilityRole="button"
            accessibilityLabel={isPlaying ? 'หยุดชั่วคราว' : 'เล่นวิดีโอ'}
            onPress={togglePlayback}
          >
            <Text style={styles.videoRetryButtonText}>{isPlaying ? 'หยุดชั่วคราว' : 'เล่นวิดีโอ'}</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={styles.videoFullscreenButton}
            activeOpacity={0.85}
            hitSlop={{ top: 6, bottom: 6, left: 4, right: 6 }}
            accessibilityRole="button"
            accessibilityLabel="ขยายวิดีโอเต็มจอ"
            onPress={() => void enterFullscreen()}
          >
            <Svg width={14} height={14} viewBox="0 0 24 24" fill="none">
              <Path
                d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"
                stroke="#ffffff"
                strokeWidth={2.2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </Svg>
            <Text style={styles.videoRetryButtonText}>เต็มจอ</Text>
          </TouchableOpacity>
        </View>
      )}
    </View>
  );
};

const AudioPlayerView = ({
  url,
  authToken,
  label,
  theme,
}: {
  url: string;
  authToken?: string;
  label?: string;
  theme: any;
}) => {
  const displayTitle = useMemo(() => {
    let filename = '';
    const pathMatch = url.match(/[?&]path=([^&]+)/);
    if (pathMatch?.[1]) {
      try {
        filename = decodeURIComponent(pathMatch[1]).split(/[\\/]/).pop() || '';
      } catch {
        filename = pathMatch[1].split(/[\\/]/).pop() || '';
      }
    }
    if (!filename) {
      const rawSegment = url.split('?')[0]?.split('#')[0]?.split('/').pop() || '';
      try {
        filename = decodeURIComponent(rawSegment);
      } catch {
        filename = rawSegment;
      }
    }
    const isVoiceNoteFile = /^(?:voice_\d+|media__\d+)(?:\.[a-z0-9]+)?$/i.test(filename);
    const trimmedLabel = (label || '').trim();
    if (trimmedLabel && !/^(?:audio|attached audio|generated audio)$/i.test(trimmedLabel) && !isVoiceNoteFile) {
      return trimmedLabel;
    }
    if (filename && filename !== 'media' && !isVoiceNoteFile) {
      return filename;
    }
    return 'Voice Recording';
  }, [label, url]);

  const source = useMemo(() => ({
    uri: url,
    contentType: 'progressive' as const,
    useCaching: false,
    headers: authToken && url.includes('/api/media')
      ? { Authorization: `Bearer ${authToken}` }
      : undefined,
  }), [authToken, url]);

  const player = useVideoPlayer(source, (audioPlayer) => {
    audioPlayer.loop = false;
  });
  const statusEvent = useEvent(player, 'statusChange', {
    status: player.status,
    error: undefined,
  });
  const playingEvent = useEvent(player, 'playingChange', {
    isPlaying: player.playing,
  });
  const sourceLoadEvent = useEvent(player, 'sourceLoad', null);
  const status = statusEvent?.status ?? player.status;
  const isPlaying = playingEvent?.isPlaying ?? player.playing;
  const playerError = statusEvent?.error?.message;

  const [positionSec, setPositionSec] = useState(0);
  const [durationSec, setDurationSec] = useState(0);
  const [hasReady, setHasReady] = useState(false);
  const [pendingPlay, setPendingPlay] = useState(false);
  const [trackWidth, setTrackWidth] = useState(0);
  const endedRef = useRef(false);

  useEffect(() => {
    setPositionSec(0);
    setDurationSec(0);
    setHasReady(false);
    setPendingPlay(false);
    endedRef.current = false;
  }, [url]);

  useEffect(() => {
    const loadedDur = Number(sourceLoadEvent?.duration);
    if (Number.isFinite(loadedDur) && loadedDur > 0) {
      setDurationSec(loadedDur);
    }
  }, [sourceLoadEvent]);

  useEffect(() => {
    if (status === 'readyToPlay') {
      setHasReady(true);
      const d = Number(player.duration);
      if (Number.isFinite(d) && d > 0) {
        setDurationSec(d);
      }
    }
    if (isPlaying || status === 'readyToPlay' || status === 'error') {
      setPendingPlay(false);
    }
  }, [isPlaying, player, status]);

  useEffect(() => {
    try {
      player.timeUpdateEventInterval = isPlaying ? 0.2 : 0;
    } catch {}
    return () => {
      try {
        player.timeUpdateEventInterval = 0;
      } catch {}
    };
  }, [isPlaying, player]);

  useEventListener(player, 'timeUpdate', (payload) => {
    if (Number.isFinite(payload?.currentTime) && payload.currentTime >= 0) {
      setPositionSec(payload.currentTime);
    }
    const d = Number(player.duration);
    if (Number.isFinite(d) && d > 0) {
      setDurationSec(d);
    }
  });

  useEventListener(player, 'playToEnd', () => {
    endedRef.current = true;
    try {
      player.currentTime = 0;
      player.pause();
    } catch {}
    setPositionSec(0);
  });

  const handlePlayPause = async () => {
    if (status === 'error') {
      endedRef.current = false;
      setPositionSec(0);
      setPendingPlay(true);
      try {
        await player.replaceAsync(source);
        player.play();
      } catch {
        setPendingPlay(false);
      }
      return;
    }
    if (isPlaying) {
      setPendingPlay(false);
      player.pause();
      return;
    }
    if (!hasReady && (status === 'loading' || status === 'idle')) {
      setPendingPlay(true);
    }
    const reachedEnd =
      endedRef.current ||
      (hasReady && status === 'idle') ||
      (effectiveDurationSec > 0 && positionSec >= effectiveDurationSec - 0.05);
    endedRef.current = false;
    if (reachedEnd) {
      setPositionSec(0);
      if (typeof (player as any).replay === 'function' && status !== 'loading') {
        try {
          player.replay();
          return;
        } catch {}
      }
      try {
        player.currentTime = 0;
      } catch {}
    }
    player.play();
  };

  const effectiveDurationSec = useMemo(() => {
    if (durationSec > 0) return durationSec;
    const fromEvent = Number(sourceLoadEvent?.duration);
    if (Number.isFinite(fromEvent) && fromEvent > 0) return fromEvent;
    if (status === 'readyToPlay') {
      const fromPlayer = Number(player.duration);
      if (Number.isFinite(fromPlayer) && fromPlayer > 0) return fromPlayer;
    }
    return 0;
  }, [durationSec, player, sourceLoadEvent, status]);

  const handleSeekTouch = (evt: any) => {
    if (effectiveDurationSec <= 0 || trackWidth <= 0) return;
    const touchX = evt?.nativeEvent?.locationX;
    if (typeof touchX !== 'number' || !Number.isFinite(touchX)) return;
    const ratio = Math.max(0, Math.min(1, touchX / trackWidth));
    const nextTime = ratio * effectiveDurationSec;
    endedRef.current = false;
    setPositionSec(nextTime);
    try {
      player.currentTime = nextTime;
    } catch {}
  };

  const formatTimeSec = (seconds: number) => {
    const safeSecs = Number.isFinite(seconds) && seconds > 0 ? Math.floor(seconds) : 0;
    const mins = Math.floor(safeSecs / 60);
    const secs = safeSecs % 60;
    return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
  };

  const progress = effectiveDurationSec > 0 ? Math.max(0, Math.min(1, positionSec / effectiveDurationSec)) : 0;
  const showLoading =
    (status === 'loading' && (isPlaying || pendingPlay)) ||
    (pendingPlay && !hasReady && status !== 'error');

  return (
    <View style={[styles.audioPlayer, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
      {Platform.OS === 'web' && (
        <VideoView
          player={player}
          nativeControls={false}
          playsInline
          style={styles.hiddenWebAudioBridge}
        />
      )}
      <TouchableOpacity
        onPress={() => void handlePlayPause()}
        style={styles.audioPlayButton}
        accessibilityRole="button"
        accessibilityLabel={status === 'error' ? 'ลองเล่นเสียงใหม่' : isPlaying ? 'หยุดเสียงชั่วคราว' : 'เล่นเสียง'}
      >
        {showLoading ? (
          <ActivityIndicator size="small" color={theme.accent} />
        ) : (
          <Text style={{ color: status === 'error' ? '#ef4444' : theme.accent, fontSize: 18 }}>
            {status === 'error' ? '↻' : isPlaying ? '⏸' : '▶'}
          </Text>
        )}
      </TouchableOpacity>
      <View style={styles.audioInfo}>
        <Text style={[styles.audioTitle, { color: theme.textPrimary }]} numberOfLines={1}>
          {displayTitle}
        </Text>
        <View
          style={styles.progressBarBg}
          onLayout={(evt) => setTrackWidth(evt?.nativeEvent?.layout?.width || 0)}
          onStartShouldSetResponder={() => effectiveDurationSec > 0}
          onResponderGrant={handleSeekTouch}
          onResponderMove={handleSeekTouch}
        >
          <View style={[styles.progressBarFill, { width: `${progress * 100}%`, backgroundColor: theme.accent }]} />
        </View>
        {status === 'error' ? (
          <TouchableOpacity onPress={() => void handlePlayPause()}>
            <Text style={styles.audioErrorText} numberOfLines={1}>
              {playerError ? `เล่นเสียงไม่สำเร็จ (${playerError}) · แตะเพื่อลองใหม่` : 'เล่นเสียงไม่สำเร็จ · แตะเพื่อลองใหม่'}
            </Text>
          </TouchableOpacity>
        ) : (
          <Text style={[styles.audioTime, { color: theme.textSecondary }]}>
            {`${formatTimeSec(positionSec)} / ${formatTimeSec(effectiveDurationSec)}`}
          </Text>
        )}
      </View>
    </View>
  );
};

const DocumentAttachmentView = ({ url, filename, theme }: { url: string, filename: string, theme: any }) => {
  return (
    <TouchableOpacity 
      style={[styles.documentContainer, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]} 
      onPress={() => Linking.openURL(url)}
      activeOpacity={0.8}
    >
      <Text style={styles.documentIcon}>📄</Text>
      <View style={{ flex: 1 }}>
        <Text style={[styles.documentName, { color: theme.textPrimary }]} numberOfLines={1}>{filename}</Text>
        <Text style={[styles.documentActionText, { color: theme.accent }]}>Tap to open / download</Text>
      </View>
    </TouchableOpacity>
  );
};

function QuestionCard({
  question,
  disabled,
  theme,
  isDark,
  onSubmit,
}: {
  question: QuestionPayload;
  disabled: boolean;
  theme: typeof colors.light;
  isDark: boolean;
  onSubmit: (answer: string) => void;
}) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [otherText, setOtherText] = useState('');
  const otherIndex = question.options.length;

  const selectedAnswer = selectedIndex === otherIndex
    ? otherText.trim()
    : selectedIndex !== null
      ? question.options[selectedIndex]
      : '';

  const handleSubmit = () => {
    if (disabled) return;
    if (!selectedAnswer.trim()) {
      Alert.alert("Choose an answer", "Please select an option or write an answer.");
      return;
    }
    onSubmit(selectedAnswer);
  };

  const renderOption = (option: string, index: number) => {
    const selected = selectedIndex === index;
    return (
      <TouchableOpacity
        key={`${index}-${option}`}
        activeOpacity={0.8}
        disabled={disabled}
        style={[
          styles.questionOptionRow,
          { backgroundColor: theme.bgSecondary, borderColor: selected ? theme.accent : theme.borderColor },
          selected && { backgroundColor: isDark ? 'rgba(59, 130, 246, 0.14)' : 'rgba(37, 99, 235, 0.06)' },
        ]}
        onPress={() => setSelectedIndex(index)}
      >
        <View style={[styles.questionOptionNum, { backgroundColor: selected ? theme.accent : theme.bgActive }]}>
          <Text style={[styles.questionOptionNumText, { color: selected ? '#ffffff' : theme.textSecondary }]}>{index + 1}</Text>
        </View>
        <Text style={[styles.questionOptionText, { color: theme.textPrimary }]}>{option}</Text>
      </TouchableOpacity>
    );
  };

  return (
    <View
      style={[
        styles.questionCardContainer,
        { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor },
        disabled && styles.questionCardDisabled,
      ]}
    >
      <Text style={[styles.questionTitleText, { color: theme.textPrimary }]}>{question.question}</Text>

      {question.options.map(renderOption)}

      {question.allow_other && (
        <TouchableOpacity
          activeOpacity={0.8}
          disabled={disabled}
          style={[
            styles.questionOptionRow,
            { backgroundColor: theme.bgSecondary, borderColor: selectedIndex === otherIndex ? theme.accent : theme.borderColor },
            selectedIndex === otherIndex && { backgroundColor: isDark ? 'rgba(59, 130, 246, 0.14)' : 'rgba(37, 99, 235, 0.06)' },
          ]}
          onPress={() => setSelectedIndex(otherIndex)}
        >
          <View style={[styles.questionOptionNum, { backgroundColor: selectedIndex === otherIndex ? theme.accent : theme.bgActive }]}>
            <Text style={[styles.questionOptionNumText, { color: selectedIndex === otherIndex ? '#ffffff' : theme.textSecondary }]}>
              {otherIndex + 1}
            </Text>
          </View>
          <Text style={[styles.questionOtherLabel, { color: theme.textPrimary }]}>Other:</Text>
          <TextInput
            editable={!disabled}
            style={[styles.questionOtherInput, { color: theme.textPrimary, borderBottomColor: selectedIndex === otherIndex ? theme.accent : theme.borderColor }]}
            placeholder="Write your answer..."
            placeholderTextColor={theme.textMuted}
            value={otherText}
            onFocus={() => setSelectedIndex(otherIndex)}
            onChangeText={(value) => {
              setOtherText(value);
              setSelectedIndex(otherIndex);
            }}
          />
        </TouchableOpacity>
      )}

      {!disabled && (
        <View style={styles.questionActionsRow}>
          <TouchableOpacity style={styles.questionSkipBtn} onPress={() => onSubmit("Skip")}>
            <Text style={[styles.questionSkipText, { color: theme.textSecondary }]}>Skip</Text>
          </TouchableOpacity>
          <TouchableOpacity style={[styles.questionSubmitBtn, { backgroundColor: theme.accent }]} onPress={handleSubmit}>
            <Text style={styles.questionSubmitText}>Submit ↵</Text>
          </TouchableOpacity>
        </View>
      )}
    </View>
  );
}

interface MessageSegment {
  type: 'text' | 'details';
  summary?: string;
  body?: string;
  text?: string;
}

const parseMessageSegments = (content: string): MessageSegment[] => {
  const segments: MessageSegment[] = [];
  let remaining = content;
  
  while (remaining.length > 0) {
    const detailsStartIdx = remaining.indexOf('<details>');
    if (detailsStartIdx === -1) {
      segments.push({ type: 'text', text: remaining });
      break;
    }
    
    if (detailsStartIdx > 0) {
      segments.push({ type: 'text', text: remaining.substring(0, detailsStartIdx) });
    }
    
    const detailsEndIdx = remaining.indexOf('</details>', detailsStartIdx);
    if (detailsEndIdx === -1) {
      segments.push({ type: 'text', text: remaining.substring(detailsStartIdx) });
      break;
    }
    
    const detailsBlock = remaining.substring(detailsStartIdx + 9, detailsEndIdx);
    let summaryText = 'Details';
    let bodyText = detailsBlock;
    
    const summaryStartIdx = detailsBlock.indexOf('<summary>');
    const summaryEndIdx = detailsBlock.indexOf('</summary>');
    if (summaryStartIdx !== -1 && summaryEndIdx !== -1 && summaryEndIdx > summaryStartIdx) {
      summaryText = detailsBlock.substring(summaryStartIdx + 9, summaryEndIdx);
      bodyText = detailsBlock.substring(0, summaryStartIdx) + detailsBlock.substring(summaryEndIdx + 10);
    }
    
    segments.push({
      type: 'details',
      summary: summaryText.trim(),
      body: bodyText.trim()
    });
    
    remaining = remaining.substring(detailsEndIdx + 10);
  }
  
  return segments;
};

const CollapsibleDetailsCard = ({ summary, body, theme, fontSize = 14 }: { summary: string; body: string; theme: any; fontSize?: number }) => {
  const [expanded, setExpanded] = useState(false);
  
  return (
    <View style={[styles.collapsibleCard, { borderColor: theme.borderColor }]}>
      <TouchableOpacity 
        style={[styles.collapsibleHeader, { backgroundColor: theme.bgSecondary }]} 
        onPress={() => setExpanded(!expanded)}
      >
        <Text style={[styles.collapsibleTitle, { color: theme.textPrimary }]}>
          {summary}
        </Text>
        <Text style={{ color: theme.textSecondary, fontSize: 12 }}>
          {expanded ? '▼' : '►'}
        </Text>
      </TouchableOpacity>
      
      {expanded && (
        <View style={[styles.collapsibleBody, { backgroundColor: theme.bgActive }]}>
          <Text style={[styles.collapsibleBodyText, { color: theme.textPrimary, fontSize: fontSize - 2, lineHeight: (fontSize - 2) * 1.4 }]}>
            {body}
          </Text>
        </View>
      )}
    </View>
  );
};

const FontSizeSlider = ({
  value,
  onChange,
  theme,
}: {
  value: number;
  onChange: (val: number) => void;
  theme: any;
}) => {
  const min = 10;
  const max = 22;
  const trackWidth = 250;

  const handleTouch = (evt: any) => {
    const touchX = evt.nativeEvent.locationX;
    const ratio = Math.max(0, Math.min(1, touchX / trackWidth));
    const calculatedValue = Math.round(min + ratio * (max - min));
    onChange(calculatedValue);
  };

  const percentage = ((value - min) / (max - min)) * 100;

  return (
    <View style={styles.customSliderContainer}>
      <Text style={[styles.customSliderValueText, { color: theme.textPrimary }]}>
        {value}px
      </Text>
      <View
        style={[styles.customSliderTrack, { width: trackWidth, backgroundColor: theme.borderColor }]}
        onStartShouldSetResponder={() => true}
        onResponderGrant={handleTouch}
        onResponderMove={handleTouch}
      >
        <View
          style={[
            styles.customSliderActiveTrack,
            {
              width: `${percentage}%`,
              backgroundColor: theme.accent,
            },
          ]}
        />
        <View
          style={[
            styles.customSliderKnob,
            {
              left: `${percentage}%`,
              backgroundColor: '#ffffff',
              borderColor: theme.accent,
            },
          ]}
        />
      </View>
      <View style={[styles.customSliderLabels, { width: trackWidth }]}>
        <Text style={[styles.customSliderLabelText, { color: theme.textMuted }]}>{min}px</Text>
        <Text style={[styles.customSliderLabelText, { color: theme.textMuted }]}>{max}px</Text>
      </View>
    </View>
  );
};

export default function ChatScreen({ onDisconnect }: ChatScreenProps) {
  const scheme = useColorScheme();
  const insets = useSafeAreaInsets();
  const [isKeyboardVisible, setIsKeyboardVisible] = useState(false);
  const [keyboardHeight, setKeyboardHeight] = useState(0);
  const promptBottomPadding = Platform.OS === 'android'
    ? isKeyboardVisible
      ? 6
      : Math.max(insets.bottom, 12)
    : insets.bottom + 10;
  const promptKeyboardOffset = Platform.OS === 'android' && isKeyboardVisible ? keyboardHeight : 0;

  const [messages, setMessages] = useState<Message[]>([]);
  const [localAttachments, setLocalAttachments] = useState<PromptAttachment[]>([]);
  const localAttachmentsRef = useRef<PromptAttachment[]>([]);
  const [inputText, setInputText] = useState('');

  useEffect(() => {
    localAttachmentsRef.current = localAttachments;
  }, [localAttachments]);

  const addLocalAttachments = (items: Omit<PromptAttachment, 'id'>[]) => {
    if (items.length === 0) return;
    const { next, added, skippedCount } = appendLocalAttachments(
      localAttachmentsRef.current,
      items,
      MAX_PROMPT_ATTACHMENTS,
    );
    if (added.length === 0) {
      Alert.alert("Limit Reached", `You can attach a maximum of ${MAX_PROMPT_ATTACHMENTS} files.`);
      return;
    }

    localAttachmentsRef.current = next;
    setLocalAttachments(next);

    if (skippedCount > 0) {
      Alert.alert(
        "Limit Reached",
        `Attached ${added.length} of ${items.length} files (maximum ${MAX_PROMPT_ATTACHMENTS} per message).`,
      );
    } else if (added.length === 1) {
      const single = added[0];
      showToast(`${single.type.charAt(0).toUpperCase() + single.type.slice(1)} attached`);
    } else {
      const allImages = added.every((item) => item.type === 'image');
      showToast(`${added.length} ${allImages ? 'images' : 'files'} attached`);
    }
  };

  const addLocalAttachment = (uri: string, name: string, type: 'image' | 'video' | 'document' | 'audio') => {
    addLocalAttachments([{ uri, name, type }]);
  };

  const removeLocalAttachment = (id: string) => {
    const next = localAttachmentsRef.current.filter(item => item.id !== id);
    localAttachmentsRef.current = next;
    setLocalAttachments(next);
  };
const [loading, setLoading] = useState(false);
const [taskProgressEvents, setTaskProgressEvents] = useState<ChatTaskEvent[]>([]);
const [activeConvoId, setActiveConvoId] = useState<string>('');
const [activeConvoProject, setActiveConvoProject] = useState<string>('agy');
const [activeConvoProvider, setActiveConvoProvider] = useState<AgentProvider>('agy');
const [conversations, setConversations] = useState<Conversation[]>([]);
  const [queuedPrompts, setQueuedPrompts] = useState<QueuedPrompt[]>([]);
  const [isInitializingChat, setIsInitializingChat] = useState(true);
  const [loadingConvList, setLoadingConvList] = useState(false);

  // Toast notification state
  const [toastMessage, setToastMessage] = useState('');
  const [toastVisible, setToastVisible] = useState(false);
  const toastOpacity = useRef(new Animated.Value(0)).current;
  const toastTranslateY = useRef(new Animated.Value(20)).current;
  const toastTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [isVoiceRecording, setIsVoiceRecording] = useState(false);
  const lastVoiceTranscriptRef = useRef('');
  const voiceWaveAnim = useRef(new Animated.Value(0)).current;

// Model, Target & Project Pickers
const [modelsList, setModelsList] = useState<ModelOption[]>(FALLBACK_MODELS);
const [modelUsage, setModelUsage] = useState<ModelUsage>({});
const [modelCatalogVersion, setModelCatalogVersion] = useState('built-in');
const [selectedModel, setSelectedModel] = useState("Gemini 4 Argon (High)");
const [preferredCodexEffort, setSelectedCodexEffort] = useState<CodexEffort>("Medium");
const selectedCodexEffort = resolveCodexEffort(selectedModel, preferredCodexEffort);
const [selectedCodexSpeed, setSelectedCodexSpeed] = useState<CodexSpeed>("Standard");
const [selectedClaudeEffort, setSelectedClaudeEffort] = useState<ClaudeEffort>("Medium");
const [selectedClaudeThinking, setSelectedClaudeThinking] = useState(true);
const [selectedLocalThinking, setSelectedLocalThinking] = useState(false);
const [selectedTarget, setSelectedTarget] = useState(DEFAULT_EXECUTION_TARGET);
const [selectedSpeechLang, setSelectedSpeechLang] = useState("th-TH");
const [selectedThemeMode, setSelectedThemeMode] = useState<ThemeMode>("system");
const [selectedFontSize, setSelectedFontSize] = useState<number>(14);
const [selectedProject, setSelectedProject] = useState("");
const [projects, setProjects] = useState<string[]>([]);
const [loadingProjects, setLoadingProjects] = useState(false);
const [projectLoadError, setProjectLoadError] = useState('');
const [expandedProjects, setExpandedProjects] = useState<{ [key: string]: boolean }>({});

const [activeServer, setActiveServer] = useState<ServerNode | null>(null);
const [savedServers, setSavedServers] = useState<ServerNode[]>([]);
const [isServerSwitcherOpen, setIsServerSwitcherOpen] = useState(false);
const [isPairingModalOpen, setIsPairingModalOpen] = useState(false);
const [loadingWorkspaces, setLoadingWorkspaces] = useState(false);

const chatFadeAnim = useRef(new Animated.Value(1)).current;
const chatTranslateY = useRef(new Animated.Value(0)).current;

const animateChatTransition = () => {
  chatFadeAnim.setValue(0);
  chatTranslateY.setValue(15);
  Animated.parallel([
    Animated.timing(chatFadeAnim, {
      toValue: 1,
      duration: 350,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: true,
    }),
    Animated.timing(chatTranslateY, {
      toValue: 0,
      duration: 350,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: true,
    }),
  ]).start();
};

const toggleThemeMode = async () => {
  const nextMode = effectiveScheme === 'light' ? 'dark' : 'light';
  setSelectedThemeMode(nextMode);
  setDraftSettingsThemeMode(nextMode);
  try {
    await SecureStore.setItemAsync(PREFERENCE_KEYS.themeMode, nextMode);
    showToast(`Switched to ${nextMode} theme`);
  } catch (err) {
    console.error("Error saving toggled theme:", err);
  }
};


// Modal Overlays
const [isModelModalOpen, setIsModelModalOpen] = useState(false);
const [isProfileModalOpen, setIsProfileModalOpen] = useState(false);
const [harnessProfiles, setHarnessProfiles] = useState<HarnessProfile[]>([]);
const [selectedProfileId, setSelectedProfileId] = useState<string | null>(null);
const [isEffortModalOpen, setIsEffortModalOpen] = useState(false);
const [isSpeedModalOpen, setIsSpeedModalOpen] = useState(false);
const [isTargetModalOpen, setIsTargetModalOpen] = useState(false);
const [isProjectModalOpen, setIsProjectModalOpen] = useState(false);
const [isMultiProjectMode, setIsMultiProjectMode] = useState(false);
const [selectedBatchProjects, setSelectedBatchProjects] = useState<string[]>([]);
const [runningTasks, setRunningTasks] = useState<RunningProjectTask[]>([]);
const [isNewProjectFormOpen, setIsNewProjectFormOpen] = useState(false);
const [newProjectName, setNewProjectName] = useState('');
const [newProjectError, setNewProjectError] = useState('');
const [creatingProject, setCreatingProject] = useState(false);
const [isPlusModalOpen, setIsPlusModalOpen] = useState(false);
const [isUsageModalOpen, setIsUsageModalOpen] = useState(false);
const [isSettingsModalOpen, setIsSettingsModalOpen] = useState(false);
const [settingsTab, setSettingsTab] = useState<SettingsTab>('general');
const [draftSettingsModel, setDraftSettingsModel] = useState(selectedModel);
const [draftSettingsCodexEffort, setDraftSettingsCodexEffort] = useState<CodexEffort>(selectedCodexEffort);
const [draftSettingsCodexSpeed, setDraftSettingsCodexSpeed] = useState<CodexSpeed>(selectedCodexSpeed);
const [draftSettingsClaudeEffort, setDraftSettingsClaudeEffort] = useState<ClaudeEffort>(selectedClaudeEffort);
const [draftSettingsClaudeThinking, setDraftSettingsClaudeThinking] = useState(selectedClaudeThinking);
const [draftSettingsLocalThinking, setDraftSettingsLocalThinking] = useState(selectedLocalThinking);
const [draftSettingsTarget, setDraftSettingsTarget] = useState(selectedTarget);
const [draftSettingsSpeechLang, setDraftSettingsSpeechLang] = useState(selectedSpeechLang);
const [draftSettingsThemeMode, setDraftSettingsThemeMode] = useState<ThemeMode>(selectedThemeMode);
const [draftSettingsFontSize, setDraftSettingsFontSize] = useState<number>(selectedFontSize);
const [uploadingMedia, setUploadingMedia] = useState(false);
const [hostBaseUrl, setHostBaseUrl] = useState<string>('');
const [authToken, setAuthToken] = useState<string>('');
const [audioRecording, setAudioRecording] = useState<Audio.Recording | null>(null);
const [isRecordingAudio, setIsRecordingAudio] = useState(false);
  const [usageLimitData, setUsageLimitData] = useState<any>(DEFAULT_USAGE_LIMIT_DATA);
  const [usageMode, setUsageMode] = useState<'usage' | 'remaining'>('usage');
  const [pinnedUsageProvider, setPinnedUsageProvider] = useState<UsageProviderId | null>(null);
  useEffect(() => { setPinnedUsageProvider(null); }, [selectedModel]);
  const [loadingUsage, setLoadingUsage] = useState(false);
  const [usageLimitError, setUsageLimitError] = useState('');
  const [isConnected, setIsConnected] = useState(true);

  const scrollViewRef = useRef<ScrollView>(null);
  const promptInputRef = useRef<TextInput>(null);
  const inputSelectionRef = useRef({ start: 0, end: 0 });
  const [inputSelection, setInputSelection] = useState({ start: 0, end: 0 });
  const messagesRef = useRef<Message[]>([]);
  const loadingRef = useRef(false);
  const activeConvoIdRef = useRef('');
  const activeConvoProjectRef = useRef('');
  const activeConvoProviderRef = useRef<AgentProvider>('agy');
  const selectedProjectRef = useRef('');
  const projectsRef = useRef<string[]>([]);
  const queuedPromptsRef = useRef<QueuedPrompt[]>([]);
  const pendingConversationScrollRef = useRef(false);
  const usageLimitControllerRef = useRef<AbortController | null>(null);
  const selectedProfileIdRef = useRef<string | null>(selectedProfileId);
  const didMountProfileUsageRef = useRef(false);
  const activeTaskIdRef = useRef<string | null>(null);
  const runningTasksRef = useRef<Record<string, RunningProjectTask>>({});
  const taskPollerTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const taskPollBusyRef = useRef(false);
  const convoViewSeqRef = useRef(0);
  const savedConvoIdRef = useRef<string | null>(null);
  const selectedModelRef = useRef<string>(selectedModel);
  const modelUsageRef = useRef<ModelUsage>({});
  const pendingSavedModelRef = useRef<string | null>(null);

  // Sidebar expand/collapse state & animation
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const sidebarAnim = useRef(new Animated.Value(-280)).current; // Sidebar width is 280
  const sidebarOpacity = useRef(new Animated.Value(0)).current;
  const backdropOpacity = useRef(new Animated.Value(0)).current;
  const effectiveScheme = selectedThemeMode === 'system' ? scheme : selectedThemeMode;
  const theme = effectiveScheme === 'light' ? colors.light : colors.dark;
  const orderedModelsList = useMemo(
    () => orderModelsByUsage(modelsList, modelUsage),
    [modelsList, modelUsage],
  );
  const isDark = effectiveScheme === 'dark';
  const connectionStatusColor = isConnected ? theme.statusGreen : theme.statusRed;

const updateMessages = (nextMessages: Message[]) => {
messagesRef.current = nextMessages;
setMessages(nextMessages);
};

const setLoadingState = (nextLoading: boolean) => {
loadingRef.current = nextLoading;
setLoading(nextLoading);
};

const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

const getEventIconAndCleanMessage = (message: string) => {
  const lower = message.toLowerCase();
  let icon = '⚙️';
  let cleanMessage = message;

  if (lower.includes('thinking') || lower.includes('planning') || lower.includes('brainstorming')) {
    icon = '💭';
  } else if (lower.includes('read_file') || lower.includes('reading') || lower.includes('view_file')) {
    icon = '📄';
  } else if (lower.includes('write_file') || lower.includes('writing') || lower.includes('editing') || lower.includes('replace_file')) {
    icon = '✏️';
  } else if (lower.includes('tool') || lower.includes('executing')) {
    icon = '🛠️';
  } else if (lower.includes('command') || lower.includes('running') || lower.includes('executing command')) {
    icon = '💻';
  } else if (lower.includes('complete') || lower.includes('finished') || lower.includes('done')) {
    icon = '✓';
  }

  cleanMessage = message.replace(/^(progress|error):\s*/i, '').trim();
  return { icon, cleanMessage };
};

const setPromptCursor = (cursor: number) => {
const nextSelection = { start: cursor, end: cursor };
inputSelectionRef.current = nextSelection;
setInputSelection(nextSelection);

requestAnimationFrame(() => {
promptInputRef.current?.focus();
(promptInputRef.current as any)?.setNativeProps?.({ selection: nextSelection });
});
};

const scrollMessagesToBottom = (animated = true) => {
requestAnimationFrame(() => {
scrollViewRef.current?.scrollToEnd({ animated });
});
};

const isConnectionError = (err: unknown) => {
const message = err instanceof Error ? err.message : String(err);
return /Cannot reach (?:host|server)|No paired connection|Network request failed|Failed to fetch|aborted|401/i.test(message);
};

const callHostApi = async (endpoint: string, options: RequestInit = {}) => {
  try {
    const data = await apiCall(endpoint, options);
    setIsConnected(true);
    const activeUrl = getCachedBaseUrl(activeServer?.id);
    if (activeUrl && activeUrl !== hostBaseUrl) {
      setHostBaseUrl(activeUrl);
    }
    return data;
  } catch (err) {
    setIsConnected(!isConnectionError(err));
    throw err;
  }
};

const updateActiveConversation = (
  conversationId: string,
  project: string,
  provider: AgentProvider = activeConvoProviderRef.current,
) => {
  activeConvoIdRef.current = conversationId;
  activeConvoProjectRef.current = project;
  activeConvoProviderRef.current = provider;
  selectedProjectRef.current = project;
  setActiveConvoId(conversationId);
  setActiveConvoProject(project);
  setActiveConvoProvider(provider);
  setSelectedProject(project);

  if (conversationId && !conversationId.startsWith('temp_')) {
    SecureStore.setItemAsync(PREFERENCE_KEYS.convoId, conversationId).catch((err) => {
      console.error("Error saving active conversation ID:", err);
    });
  } else {
    SecureStore.deleteItemAsync(PREFERENCE_KEYS.convoId).catch(() => {});
  }
  if (project) {
    SecureStore.setItemAsync(PREFERENCE_KEYS.project, project).catch((err) => {
      console.error("Error saving active project:", err);
    });
  }
};

const setQueuedPromptList = (nextQueue: QueuedPrompt[]) => {
  queuedPromptsRef.current = nextQueue;
  setQueuedPrompts(nextQueue);
};

const persistModelUsage = (nextUsage: ModelUsage) => {
  modelUsageRef.current = nextUsage;
  setModelUsage(nextUsage);
  SecureStore.setItemAsync(PREFERENCE_KEYS.modelUsage, serializeModelUsage(nextUsage)).catch((err) => {
    console.error("Error saving model usage preference:", err);
  });
};

const recordModelUsage = (modelName: string) => {
  if (!modelName) return;
  persistModelUsage(recordModelSelection(modelUsageRef.current, modelName));
};

const applySelectedModel = (modelName: string, options?: { recordUsage?: boolean }) => {
  const nextModel = getModelOption(modelName);
  if (!nextModel) return;
  const currentProvider = getModelOption(selectedModel)?.provider || 'agy';

  if (!nextModel.supportsFast && selectedCodexSpeed === 'Fast') {
    setSelectedCodexSpeed('Standard');
  }
  if (
    nextModel.supportsClaudeEffort
    && !getClaudeEfforts(modelName).some((item) => item.value === selectedClaudeEffort)
  ) {
    setSelectedClaudeEffort(
      getClaudeEfforts(modelName).some((item) => item.value === 'Medium') ? 'Medium' : 'High'
    );
  }
  if (nextModel.thinkingRequired && nextModel.provider !== 'local') {
    setSelectedClaudeThinking(true);
  }

  if (currentProvider !== nextModel.provider && activeConvoIdRef.current) {
    activeConvoProviderRef.current = nextModel.provider;
    setActiveConvoProvider(nextModel.provider);
  }

  pendingSavedModelRef.current = null;
  selectedModelRef.current = modelName;
  setSelectedModel(modelName);
  if (options?.recordUsage) {
    recordModelUsage(modelName);
  }
  SecureStore.setItemAsync(PREFERENCE_KEYS.model, modelName).catch((err) => {
    console.error("Error saving selected model preference:", err);
  });
};

const applyModelCatalog = (catalog: ModelCatalog) => {
  const nextModels = catalogToModelOptions(catalog);
  if (!nextModels.length) return;
  activeModelsList = nextModels;
  activeDefaultModel = nextModels.some((model) => model.value === catalog.default_model)
    ? catalog.default_model
    : nextModels[0].value;
  setModelsList(nextModels);
  setModelCatalogVersion(catalog.catalog_version);

  const pendingSaved = pendingSavedModelRef.current;
  if (pendingSaved && nextModels.some((model) => model.value === pendingSaved)) {
    pendingSavedModelRef.current = null;
    selectedModelRef.current = pendingSaved;
    setSelectedModel(pendingSaved);
    setDraftSettingsModel(pendingSaved);
    return;
  }

  if (!nextModels.some((model) => model.value === selectedModelRef.current)) {
    selectedModelRef.current = activeDefaultModel;
    setSelectedModel(activeDefaultModel);
    setDraftSettingsModel(activeDefaultModel);
  }
};

const refreshModelCatalog = async () => {
  try {
    const freshCatalog = await apiCall('/api/models?include_local=true');
    if (!isModelCatalog(freshCatalog)) {
      throw new Error('Host returned an invalid model catalog');
    }
    applyModelCatalog(freshCatalog);
    await writeCachedModelCatalog(freshCatalog);
    return true;
  } catch (catalogError) {
    console.warn("Using cached or built-in model catalog:", catalogError);
    return false;
  }
};

useEffect(() => {
  selectedModelRef.current = selectedModel;
}, [selectedModel]);

useEffect(() => {
messagesRef.current = messages;
}, [messages]);

useEffect(() => {
loadingRef.current = loading;
}, [loading]);

useEffect(() => {
activeConvoIdRef.current = activeConvoId;
animateChatTransition();
}, [activeConvoId]);

useEffect(() => {
activeConvoProjectRef.current = activeConvoProject;
}, [activeConvoProject]);

useEffect(() => {
activeConvoProviderRef.current = activeConvoProvider;
}, [activeConvoProvider]);

useEffect(() => {
selectedProjectRef.current = selectedProject;
}, [selectedProject]);

useEffect(() => {
projectsRef.current = projects;
}, [projects]);

useEffect(() => {
  return () => {
    if (taskPollerTimerRef.current) {
      clearInterval(taskPollerTimerRef.current);
      taskPollerTimerRef.current = null;
    }
  };
}, []);

  const loadSavedPreferences = async () => {
    try {
      const [
        savedModel,
        savedTarget,
        savedSpeechLang,
        savedThemeMode,
        savedFontSize,
        savedCodexEffort,
        savedCodexSpeed,
        savedClaudeEffort,
        savedClaudeThinking,
        savedLocalThinking,
        savedConvoId,
        savedProject,
        savedModelUsage,
      ] = await Promise.all([
        SecureStore.getItemAsync(PREFERENCE_KEYS.model),
        SecureStore.getItemAsync(PREFERENCE_KEYS.target),
        SecureStore.getItemAsync(PREFERENCE_KEYS.speechLang),
        SecureStore.getItemAsync(PREFERENCE_KEYS.themeMode),
        SecureStore.getItemAsync(PREFERENCE_KEYS.fontSize),
        SecureStore.getItemAsync(PREFERENCE_KEYS.codexEffort),
        SecureStore.getItemAsync(PREFERENCE_KEYS.codexSpeed),
        SecureStore.getItemAsync(PREFERENCE_KEYS.claudeEffort),
        SecureStore.getItemAsync(PREFERENCE_KEYS.claudeThinking),
        SecureStore.getItemAsync(PREFERENCE_KEYS.localThinking),
        SecureStore.getItemAsync(PREFERENCE_KEYS.convoId),
        SecureStore.getItemAsync(PREFERENCE_KEYS.project),
        SecureStore.getItemAsync(PREFERENCE_KEYS.modelUsage),
      ]);

      if (savedProject) {
        setSelectedProject(savedProject);
        selectedProjectRef.current = savedProject;
        activeConvoProjectRef.current = savedProject;
        setActiveConvoProject(savedProject);
      }
      if (savedConvoId) {
        savedConvoIdRef.current = savedConvoId;
      }

      const effectiveModel = savedModel && activeModelsList.some((model) => model.value === savedModel)
        ? savedModel
        : activeDefaultModel;
      if (savedModel && activeModelsList.some((model) => model.value === savedModel)) {
        pendingSavedModelRef.current = null;
        selectedModelRef.current = savedModel;
        setSelectedModel(savedModel);
        setDraftSettingsModel(savedModel);
      } else {
        if (savedModel) {
          pendingSavedModelRef.current = savedModel;
        }
        selectedModelRef.current = effectiveModel;
        setSelectedModel(effectiveModel);
        setDraftSettingsModel(effectiveModel);
      }
      const parsedModelUsage = parseModelUsage(savedModelUsage);
      const restoredModelUsage = Object.keys(parsedModelUsage).length === 0 && savedModel
        ? recordModelSelection(parsedModelUsage, savedModel)
        : parsedModelUsage;
      modelUsageRef.current = restoredModelUsage;
      setModelUsage(restoredModelUsage);
      if (restoredModelUsage !== parsedModelUsage) {
        SecureStore.setItemAsync(PREFERENCE_KEYS.modelUsage, serializeModelUsage(restoredModelUsage)).catch(() => {});
      }
      if (
        savedCodexEffort
        && codexEffortList.some((item) => item.value === savedCodexEffort)
      ) {
        setSelectedCodexEffort(savedCodexEffort as CodexEffort);
      }
      if (
        savedCodexSpeed
        && getCodexSpeeds(effectiveModel).some((item) => item.value === savedCodexSpeed)
      ) {
        setSelectedCodexSpeed(savedCodexSpeed as CodexSpeed);
      }
      if (
        savedClaudeEffort
        && getClaudeEfforts(effectiveModel).some((item) => item.value === savedClaudeEffort)
      ) {
        setSelectedClaudeEffort(savedClaudeEffort as ClaudeEffort);
      }
      if (savedClaudeThinking === 'true' || savedClaudeThinking === 'false') {
        setSelectedClaudeThinking(savedClaudeThinking === 'true');
      }
      if (savedLocalThinking === 'true' || savedLocalThinking === 'false') {
        setSelectedLocalThinking(savedLocalThinking === 'true');
      }
      if (savedTarget && targetsList.some((target) => target.value === savedTarget)) {
        setSelectedTarget(savedTarget);
      }
      if (savedSpeechLang && speechLanguageList.some((language) => language.value === savedSpeechLang)) {
        setSelectedSpeechLang(savedSpeechLang);
      }
      if (savedThemeMode && themeModeList.some((mode) => mode.value === savedThemeMode)) {
        setSelectedThemeMode(savedThemeMode as ThemeMode);
      }
      if (savedFontSize) {
        const size = parseInt(savedFontSize, 10);
        if (!isNaN(size) && size >= 10 && size <= 22) {
          setSelectedFontSize(size);
        }
      }
    } catch (err) {
      console.error("Error loading saved settings:", err);
    }
  };

  useEffect(() => {
    selectedProfileIdRef.current = selectedProfileId;
  }, [selectedProfileId]);

  const loadHarnessProfiles = async (): Promise<string | null> => {
    try {
      const data = await callHostApi('/api/harness/profiles');
      if (data && Array.isArray(data.profiles)) {
        setHarnessProfiles(data.profiles);
        const currentProf = selectedProfileIdRef.current;
        const resolvedId = (currentProf && data.profiles.some((p: any) => p.id === currentProf))
          ? currentProf
          : (data.profiles.find((p: any) => p.is_default)?.id || data.profiles[0]?.id || null);
        selectedProfileIdRef.current = resolvedId;
        setSelectedProfileId(resolvedId);
        return resolvedId;
      } else {
        setHarnessProfiles([]);
        selectedProfileIdRef.current = null;
        setSelectedProfileId(null);
        return null;
      }
    } catch (err) {
      console.warn("Failed to load harness profiles:", err);
      return selectedProfileIdRef.current;
    }
  };

  useEffect(() => {
    let isMounted = true;
    const INITIAL_WORKSPACE_UNLOCK_TIMEOUT_MS = 2500;

    const initializeChat = async () => {
      setIsInitializingChat(true);
      const unlockTimer = setTimeout(() => {
        if (isMounted) {
          setIsInitializingChat(false);
        }
      }, INITIAL_WORKSPACE_UNLOCK_TIMEOUT_MS);

      try {
        // Phase 0: Local storage reads in parallel (no network I/O)
        const [cachedCatalog, , conn, servers, currentActive] = await Promise.all([
          readCachedModelCatalog(),
          loadSavedPreferences(),
          loadConnection(),
          getSavedServers(),
          getActiveServer(),
        ]);

        if (!isMounted) return;
        if (cachedCatalog) {
          applyModelCatalog(cachedCatalog);
        }
        setSavedServers(servers);
        setActiveServer(currentActive);
        if (conn?.token) {
          setAuthToken(conn.token);
        }

        // Phase 1: Resolve active base URL once (LAN + WAN probed concurrently)
        const activeUrl = conn ? await getActiveBaseUrl(conn) : null;
        if (!isMounted) return;

        if (!activeUrl) {
          setIsConnected(false);
          setIsInitializingChat(false);
          void refreshServerList();
          return;
        }

        setHostBaseUrl(activeUrl);
        setIsConnected(true);

        // Phase 2: Fetch workspace projects & conversations (plus speculative saved conversation) in parallel
        const savedCid = savedConvoIdRef.current;
        const prefetchedSavedConvo = (savedCid && !savedCid.startsWith('temp_'))
          ? {
              id: savedCid,
              promise: apiCall(`/api/conversation/${savedCid}`).catch(() => null),
            }
          : undefined;

        const projectsPromise = loadProjects();
        const conversationsPromise = loadConversations(true, {
          prefetchedSavedConvo,
          waitForProjects: projectsPromise,
        });

        await Promise.all([projectsPromise, conversationsPromise]);
      } finally {
        clearTimeout(unlockTimer);
        if (isMounted) {
          setIsInitializingChat(false);
        }
        // Phase 4: Non-blocking background hydration after workspace is interactive
        if (isMounted) {
          void refreshModelCatalog();
          void checkAndAttachActiveTask();
          void loadHarnessProfiles().then((resolvedProfileId) => {
            if (isMounted) {
              fetchUsageLimits(resolvedProfileId);
            }
          });
          void refreshServerList({ skipActivePing: true });
        }
      }
    };

    initializeChat();

    return () => {
      isMounted = false;
      usageLimitControllerRef.current?.abort();
      if (toastTimeoutRef.current) {
        clearTimeout(toastTimeoutRef.current);
      }
    };
  }, []);

  // Check and reconnect to active background CLI tasks and refresh usage when app returns to foreground
  useEffect(() => {
    const subscription = AppState.addEventListener('change', (nextAppState) => {
      if (nextAppState === 'active') {
        void refreshServerList();
        if (projectsRef.current.length === 0) {
          void loadProjects();
        }
        checkAndAttachActiveTask();
        fetchUsageLimits();
      }
    });
    return () => {
      subscription.remove();
    };
  }, []);

  useEffect(() => {
    const interval = setInterval(() => {
      if (isConnected) {
        refreshModelCatalog();
      }
    }, 10 * 60 * 1000);
    return () => clearInterval(interval);
  }, [isConnected]);

  useEffect(() => {
    const showSubscription = Keyboard.addListener('keyboardDidShow', (event) => {
      setIsKeyboardVisible(true);
      setKeyboardHeight(event.endCoordinates?.height ?? 0);
    });
    const hideSubscription = Keyboard.addListener('keyboardDidHide', () => {
      setIsKeyboardVisible(false);
      setKeyboardHeight(0);
    });

    return () => {
      showSubscription.remove();
      hideSubscription.remove();
    };
  }, []);

  // Periodic auto-reconnect effect when disconnected
  useEffect(() => {
    if (isConnected) return;

    const interval = setInterval(async () => {
      try {
        const conn = await loadConnection();
        if (conn && conn.token) {
          const baseUrl = await getActiveBaseUrl(conn, true); // forceRefresh IP/URL from registry
          if (baseUrl) {
            // Ping projects to confirm connection
            const response = await fetch(`${baseUrl}/api/projects`, {
              headers: { 
                'Authorization': `Bearer ${conn.token}`,
                'Bypass-Tunnel-Reminder': 'true'
              }
            });
            if (response.status === 200) {
              const data = await response.json().catch(() => null);
              if (data && Array.isArray(data.projects)) {
                console.log("Auto-reconnected successfully to base URL:", baseUrl);
                setHostBaseUrl(baseUrl);
                setIsConnected(true);
                setProjectLoadError('');
                const list = normalizeProjectList(data.projects);
                projectsRef.current = list;
                setProjects(list);
                if (list.length > 0) {
                  const targetProject = selectedProjectRef.current;
                  if (targetProject && list.includes(targetProject)) {
                    setSelectedProject(targetProject);
                  } else {
                    setSelectedProject(list[0]);
                    selectedProjectRef.current = list[0];
                    SecureStore.setItemAsync(PREFERENCE_KEYS.project, list[0]).catch(() => {});
                  }
                } else {
                  setSelectedProject('');
                  selectedProjectRef.current = '';
                }
                void refreshServerList();
                // Reload profiles, and conversations list
                void loadHarnessProfiles();
                loadConversations(true);
                fetchUsageLimits();
                refreshModelCatalog();
              }
            }
          }
        }
      } catch (err) {
        console.log("Auto-reconnect attempt failed:", err);
      }
    }, 10000); // Try every 10 seconds

    return () => clearInterval(interval);
  }, [isConnected]);

  const showToast = (message: string) => {
    if (toastTimeoutRef.current) {
      clearTimeout(toastTimeoutRef.current);
    }
    setToastMessage(message);
    setToastVisible(true);

    toastOpacity.setValue(0);
    toastTranslateY.setValue(20);

    Animated.parallel([
      Animated.timing(toastOpacity, {
        toValue: 1,
        duration: 200,
        useNativeDriver: true,
      }),
      Animated.timing(toastTranslateY, {
        toValue: 0,
        duration: 200,
        useNativeDriver: true,
      }),
    ]).start(() => {
      toastTimeoutRef.current = setTimeout(() => {
        Animated.parallel([
          Animated.timing(toastOpacity, {
            toValue: 0,
            duration: 200,
            useNativeDriver: true,
          }),
          Animated.timing(toastTranslateY, {
            toValue: -10,
            duration: 200,
            useNativeDriver: true,
          }),
        ]).start(({ finished }) => {
          if (finished) {
            setToastVisible(false);
          }
        });
      }, 1500);
    });
};

const openSettingsModal = () => {
setDraftSettingsModel(selectedModel);
setDraftSettingsCodexEffort(selectedCodexEffort);
setDraftSettingsCodexSpeed(selectedCodexSpeed);
setDraftSettingsClaudeEffort(selectedClaudeEffort);
setDraftSettingsClaudeThinking(selectedClaudeThinking);
setDraftSettingsLocalThinking(selectedLocalThinking);
setDraftSettingsTarget(selectedTarget);
setDraftSettingsSpeechLang(selectedSpeechLang);
setDraftSettingsThemeMode(selectedThemeMode);
setDraftSettingsFontSize(selectedFontSize);
setSettingsTab('general');
setIsSettingsModalOpen(true);
};

const saveSettings = async () => {
applySelectedModel(draftSettingsModel, { recordUsage: draftSettingsModel !== selectedModelRef.current });
const draftModelOption = getModelOption(draftSettingsModel);
const nextEffort = resolveCodexEffort(draftSettingsModel, draftSettingsCodexEffort);
const nextSpeed = draftModelOption?.supportsFast || draftSettingsCodexSpeed !== 'Fast'
  ? draftSettingsCodexSpeed
  : 'Standard';
const draftClaudeEfforts = getClaudeEfforts(draftSettingsModel);
const nextClaudeEffort = !draftModelOption?.supportsClaudeEffort
  || draftClaudeEfforts.some((item) => item.value === draftSettingsClaudeEffort)
  ? draftSettingsClaudeEffort
  : (draftClaudeEfforts.some((item) => item.value === 'Medium') ? 'Medium' : 'High');
const nextClaudeThinking = (draftModelOption?.thinkingRequired && draftModelOption?.provider !== 'local')
  ? true
  : draftSettingsClaudeThinking;
const nextLocalThinking = draftSettingsLocalThinking;
setSelectedCodexEffort(nextEffort);
setSelectedCodexSpeed(nextSpeed);
setSelectedClaudeEffort(nextClaudeEffort);
setSelectedClaudeThinking(nextClaudeThinking);
setSelectedLocalThinking(nextLocalThinking);
setSelectedTarget(draftSettingsTarget);
setSelectedSpeechLang(draftSettingsSpeechLang);
setSelectedThemeMode(draftSettingsThemeMode);
setSelectedFontSize(draftSettingsFontSize);

try {
await Promise.all([
SecureStore.setItemAsync(PREFERENCE_KEYS.model, draftSettingsModel),
SecureStore.setItemAsync(PREFERENCE_KEYS.codexEffort, nextEffort),
SecureStore.setItemAsync(PREFERENCE_KEYS.codexSpeed, nextSpeed),
SecureStore.setItemAsync(PREFERENCE_KEYS.claudeEffort, nextClaudeEffort),
SecureStore.setItemAsync(PREFERENCE_KEYS.claudeThinking, String(nextClaudeThinking)),
SecureStore.setItemAsync(PREFERENCE_KEYS.localThinking, String(nextLocalThinking)),
SecureStore.setItemAsync(PREFERENCE_KEYS.target, draftSettingsTarget),
SecureStore.setItemAsync(PREFERENCE_KEYS.speechLang, draftSettingsSpeechLang),
SecureStore.setItemAsync(PREFERENCE_KEYS.themeMode, draftSettingsThemeMode),
SecureStore.setItemAsync(PREFERENCE_KEYS.fontSize, String(draftSettingsFontSize)),
]);
showToast("Settings saved");
} catch (err) {
console.error("Error saving settings:", err);
Alert.alert("Settings", "Could not save settings on this device.");
}

setIsSettingsModalOpen(false);
fetchUsageLimits();
};

  const normalizeProjectList = (rawProjects: unknown): string[] => {
    if (!Array.isArray(rawProjects)) return [];
    return rawProjects.filter((p): p is string => typeof p === 'string' && p.trim().length > 0);
  };

  const formatProjectLoadError = (err: unknown, serverName?: string): string => {
    const raw = err instanceof Error ? err.message : String(err);
    if (/401|unauthorized|token/i.test(raw)) {
      return `Authentication failed on "${serverName || 'host'}". The pairing token may be expired or revoked — please re-pair this server.`;
    }
    if (/No paired connection/i.test(raw)) {
      return 'No paired server connection found. Pair a server to load projects.';
    }
    return raw || `Could not load projects from "${serverName || 'host'}".`;
  };

  const refreshServerList = async (options?: { skipActivePing?: boolean }) => {
    const servers = await getSavedServers();
    const currentActive = await getActiveServer();
    setSavedServers(servers);
    setActiveServer(currentActive);

    const skipServerIds = options?.skipActivePing && currentActive ? [currentActive.id] : [];
    const serversToPing = skipServerIds.length > 0
      ? servers.filter((s) => !skipServerIds.includes(s.id))
      : servers;

    if (serversToPing.length > 0) {
      const prevUrl = currentActive?.url || '';
      void pingAllServers({ skipServerIds }).then(async () => {
        const updatedServers = await getSavedServers();
        const updatedActive = await getActiveServer();
        setSavedServers(updatedServers);
        setActiveServer(updatedActive);
        if (updatedActive && (updatedActive.connectionState === 'local' || updatedActive.connectionState === 'wan')) {
          setIsConnected(true);
          if (updatedActive.token && updatedActive.token !== authToken) {
            setAuthToken(updatedActive.token);
          }
          if (updatedActive.url && updatedActive.url !== prevUrl) {
            setHostBaseUrl(updatedActive.url);
            fetchUsageLimits();
          }
          if (projectsRef.current.length === 0 || updatedActive.url !== prevUrl) {
            void loadProjects();
          }
        } else if (updatedActive && updatedActive.connectionState === 'offline') {
          setIsConnected(false);
        }
      });
    }
  };

  const handleSwitchServer = async (server: ServerNode) => {
    await setActiveServerId(server.id);
    setActiveServer(server);
    setAuthToken(server.token || '');
    await refreshServerList();

    // Context Reset (Task 5.1 & 5.2)
    convoViewSeqRef.current += 1;
    setIsMultiProjectMode(false);
    setSelectedBatchProjects([]);
    projectsRef.current = [];
    setProjects([]);
    setProjectLoadError('');
    setSelectedProject('');
    selectedProjectRef.current = '';
    setActiveConvoProject('');
    activeConvoProjectRef.current = '';
    setMessages([]);
    setLocalAttachments([]);
    setQueuedPrompts([]);
    setTaskProgressEvents([]);
    setActiveConvoId('');
    activeConvoIdRef.current = '';
    setSelectedProfileId(null);
    setHarnessProfiles([]);

    setLoadingWorkspaces(true);
    setLoadingProjects(true);
    setLoadingConvList(true);

    try {
      const data = await apiCall('/api/projects');
      setIsConnected(true);
      const list = normalizeProjectList(data?.projects);
      projectsRef.current = list;
      setProjects(list);
      if (list.length > 0) {
        setSelectedProject(list[0]);
        selectedProjectRef.current = list[0];
        setActiveConvoProject(list[0]);
        activeConvoProjectRef.current = list[0];
        SecureStore.setItemAsync(PREFERENCE_KEYS.project, list[0]).catch(() => {});
      }
      await loadConversations(true);
      await loadHarnessProfiles();
      fetchUsageLimits(null);
      refreshModelCatalog();
      showToast(`Switched to "${server.name}"`);
    } catch (err) {
      console.error("Error switching server:", err);
      setIsConnected(false);
      setProjectLoadError(formatProjectLoadError(err, server.name));
      showToast(`Error connecting to server ${server.name}`);
    } finally {
      setLoadingWorkspaces(false);
      setLoadingProjects(false);
      setLoadingConvList(false);
    }
  };

  const handleSelectWorkspace = async (workspaceId: string) => {
    convoViewSeqRef.current += 1;
    setIsMultiProjectMode(false);
    setSelectedBatchProjects([]);
    setSelectedProject(workspaceId);
    selectedProjectRef.current = workspaceId;
    activeConvoIdRef.current = '';
    setActiveConvoId('');
    setActiveConvoProject(workspaceId);
    activeConvoProjectRef.current = workspaceId;
    updateMessages([]);
    syncActiveViewTaskState('');
    checkAndAttachActiveTask('', workspaceId);
    SecureStore.setItemAsync(PREFERENCE_KEYS.project, workspaceId).catch(() => {});
    SecureStore.deleteItemAsync(PREFERENCE_KEYS.convoId).catch(() => {});
    showToast(`Switched workspace to "${workspaceId}"`);
    setIsServerSwitcherOpen(false);
  };

  const handleDeleteServer = async (serverId: string) => {
    await removeServer(serverId);
    const remaining = await getSavedServers();
    const nextActive = await getActiveServer();
    setSavedServers(remaining);
    if (nextActive) {
      await handleSwitchServer(nextActive);
    } else {
      setActiveServer(null);
      onDisconnect();
    }
  };

  const handleUpdateServerAlias = async (serverId: string, newAlias: string) => {
    await updateServerAlias(serverId, newAlias);
    await refreshServerList();
    showToast("Server alias updated");
  };

  const loadProjects = async (options?: { forceRefresh?: boolean }) => {
    setLoadingProjects(true);
    setProjectLoadError('');
    try {
      if (options?.forceRefresh) {
        invalidateCachedBaseUrl(activeServer?.id);
      }
      const data = await callHostApi('/api/projects');
      const list = normalizeProjectList(data?.projects);
      projectsRef.current = list;
      setProjects(list);
      if (list.length > 0) {
        const targetProject = selectedProjectRef.current;
        if (targetProject && list.includes(targetProject)) {
          setSelectedProject(targetProject);
        } else {
          setSelectedProject(list[0]);
          selectedProjectRef.current = list[0];
          SecureStore.setItemAsync(PREFERENCE_KEYS.project, list[0]).catch(() => {});
        }
        setSelectedBatchProjects((prev) => prev.filter((p) => list.includes(p)));
        if (list.length <= 1) {
          setIsMultiProjectMode(false);
        }
      } else {
        setSelectedProject('');
        selectedProjectRef.current = '';
        setIsMultiProjectMode(false);
        setSelectedBatchProjects([]);
      }
    } catch (err) {
      console.error("Error loading projects:", err);
      setProjectLoadError(formatProjectLoadError(err, activeServer?.name));
    } finally {
      setLoadingProjects(false);
    }
  };

const closeProjectModal = () => {
if (creatingProject) return;
setIsProjectModalOpen(false);
setIsNewProjectFormOpen(false);
setNewProjectName('');
setNewProjectError('');
};

const openProjectModal = () => {
setNewProjectError('');
setIsProjectModalOpen(true);
void loadProjects({ forceRefresh: !isConnected || projectsRef.current.length === 0 });
};

const handleCreateProject = async () => {
const name = newProjectName.trim();
if (!name) {
setNewProjectError('Enter a project name.');
return;
}
if (name.length > 100) {
setNewProjectError('Project name must be 100 characters or fewer.');
return;
}

setCreatingProject(true);
setNewProjectError('');
try {
const data = await callHostApi('/api/projects', {
method: 'POST',
body: JSON.stringify({ name }),
});
const createdProject = typeof data.project === 'string' ? data.project : name;
const updatedProjects = Array.isArray(data.projects)
? normalizeProjectList(data.projects)
: [...projects, createdProject];
projectsRef.current = updatedProjects;
setProjects(updatedProjects);
setProjectLoadError('');
setNewProjectName('');
setIsNewProjectFormOpen(false);
handleSelectProject(createdProject);
showToast(`Created project "${createdProject}"`);
} catch (err) {
const message = err instanceof Error ? err.message : 'Could not create the project.';
setNewProjectError(message);
} finally {
setCreatingProject(false);
}
};

  useEffect(() => {
    const speechModule = getSpeechRecognitionModule();
    if (!speechModule) return;

    const subscriptions = [
      speechModule.addListener("start", () => {
        lastVoiceTranscriptRef.current = '';
        setIsVoiceRecording(true);
      }),
      speechModule.addListener("end", () => {
        setIsVoiceRecording(false);
      }),
      speechModule.addListener("result", (event: any) => {
        if (event.isFinal === false) return;

        const transcript = event.results?.[0]?.transcript?.trim();
        if (!transcript || transcript === lastVoiceTranscriptRef.current) return;

        lastVoiceTranscriptRef.current = transcript;
        setInputText((current) => {
          const start = Math.max(0, Math.min(inputSelectionRef.current.start, current.length));
          const end = Math.max(start, Math.min(inputSelectionRef.current.end, current.length));
          const prefix = current.substring(0, start);
          const suffix = current.substring(end);
          const needsLeadingSpace = prefix.length > 0 && !/\s$/.test(prefix);
          const needsTrailingSpace = suffix.length > 0 && !/^\s/.test(suffix);
          const insertedText = `${needsLeadingSpace ? ' ' : ''}${transcript}${needsTrailingSpace ? ' ' : ''}`;
          const nextCursor = start + insertedText.length;
          const nextText = prefix + insertedText + suffix;

          setPromptCursor(nextCursor);

          return nextText;
        });
      }),
      speechModule.addListener("error", (event: any) => {
        setIsVoiceRecording(false);

        if (event.error === "aborted") return;
        if (event.error === "no-speech" || event.error === "speech-timeout") {
          showToast("No speech detected");
          return;
        }

        const message = event.message || "Speech recognition could not start on this device.";
        Alert.alert("Voice Input", message);
      }),
    ];

    return () => {
      subscriptions.forEach((subscription) => subscription.remove());
    };
  }, []);

  useEffect(() => {
    if (!isVoiceRecording) {
      voiceWaveAnim.stopAnimation();
      voiceWaveAnim.setValue(0);
      return;
    }

    const loop = Animated.loop(
      Animated.timing(voiceWaveAnim, {
        toValue: 1,
        duration: 900,
        easing: Easing.inOut(Easing.quad),
        useNativeDriver: true,
      })
    );
    loop.start();

    return () => loop.stop();
  }, [isVoiceRecording, voiceWaveAnim]);

  const renderVoiceListeningIndicator = () => {
    const rippleScale = voiceWaveAnim.interpolate({
      inputRange: [0, 1],
      outputRange: [1, 1.9],
    });
    const rippleOpacity = voiceWaveAnim.interpolate({
      inputRange: [0, 0.75, 1],
      outputRange: [0.35, 0.12, 0],
    });
    const barScales = [
      voiceWaveAnim.interpolate({ inputRange: [0, 0.5, 1], outputRange: [0.45, 1, 0.45] }),
      voiceWaveAnim.interpolate({ inputRange: [0, 0.25, 0.75, 1], outputRange: [0.75, 0.45, 1, 0.75] }),
      voiceWaveAnim.interpolate({ inputRange: [0, 0.5, 1], outputRange: [1, 0.45, 1] }),
    ];

    return (
      <>
        <Animated.View
          pointerEvents="none"
          style={[
            styles.voiceRipple,
            {
              backgroundColor: theme.accent,
              opacity: rippleOpacity,
              transform: [{ scale: rippleScale }],
            },
          ]}
        />
        <View style={styles.voiceWaveBars}>
          {barScales.map((scaleY, index) => (
            <Animated.View
              key={index}
              style={[
                styles.voiceWaveBar,
                {
                  backgroundColor: '#ffffff',
                  transform: [{ scaleY }],
                },
              ]}
            />
          ))}
        </View>
      </>
    );
  };

  const handleToggleVoiceInput = async () => {
    const speechModule = getSpeechRecognitionModule();

    if (!speechModule) {
      Alert.alert(
        "Voice Input",
        "Voice input needs a rebuilt development app. Run npm run android so the native speech module is installed."
      );
      return;
    }

    if (isVoiceRecording) {
      speechModule.stop();
      return;
    }

    try {
      if (typeof speechModule.isRecognitionAvailable === 'function' && !speechModule.isRecognitionAvailable()) {
        Alert.alert(
          "Voice Input",
          "Speech recognition is not available on this device. Please enable or install a speech recognition service."
        );
        return;
      }

      const permission = await speechModule.requestPermissionsAsync();
      if (!permission.granted) {
        Alert.alert("Microphone Permission", "Please allow microphone access to use voice input.");
        return;
      }

      speechModule.start({
        lang: selectedSpeechLang,
        interimResults: false,
        continuous: false,
        maxAlternatives: 1,
      });
    } catch (err: any) {
      setIsVoiceRecording(false);
      Alert.alert("Voice Input", err?.message || "Failed to start voice input.");
    }
  };

  const handleCopyMessage = async (content: string) => {
    try {
      let copied = false;

      try {
        // Safely check if native module exists before requiring expo-clipboard
        const { requireNativeModule } = require('expo-modules-core');
        if (requireNativeModule('ExpoClipboard')) {
          const ExpoClipboard = require('expo-clipboard');
          await ExpoClipboard.setStringAsync(content);
          copied = true;
        }
      } catch (err) {
        console.log("expo-clipboard native module not loaded, trying fallback:", err);
      }

      if (!copied) {
        // Fallback to deprecated react-native Clipboard
        const { Clipboard: RNClipboard } = require('react-native');
        if (RNClipboard && typeof RNClipboard.setString === 'function') {
          RNClipboard.setString(content);
          copied = true;
        }
      }

      if (copied) {
        showToast("Copied");
        Vibration.vibrate(35);
      } else {
        throw new Error("No clipboard module available. Please rebuild the app.");
      }
    } catch (err: any) {
      console.error("Failed to copy message:", err);
      Alert.alert(
        "Copy Failed",
        "Please rebuild the app using 'npm run android' or 'npm run ios' to enable native clipboard support."
      );
    }
  };

  const toggleSidebar = () => {
    if (isSidebarOpen) {
      Animated.parallel([
        Animated.timing(sidebarAnim, {
          toValue: -280,
          duration: 230,
          easing: Easing.in(Easing.cubic),
          useNativeDriver: true,
        }),
        Animated.timing(sidebarOpacity, {
          toValue: 0,
          duration: 180,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
        Animated.timing(backdropOpacity, {
          toValue: 0,
          duration: 200,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
      ]).start(() => setIsSidebarOpen(false));
    } else {
      loadConversations(false);
      sidebarAnim.setValue(-280);
      sidebarOpacity.setValue(0);
      backdropOpacity.setValue(0);
      setIsSidebarOpen(true);
      Animated.parallel([
        Animated.timing(sidebarAnim, {
          toValue: 0,
          duration: 280,
          easing: Easing.out(Easing.cubic),
          useNativeDriver: true,
        }),
        Animated.timing(sidebarOpacity, {
          toValue: 1,
          duration: 220,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
        Animated.timing(backdropOpacity, {
          toValue: 1,
          duration: 260,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
      ]).start();
    }
  };

const loadConversations = async (
  autoSelect = true,
  options?: {
    prefetchedSavedConvo?: { id: string; promise: Promise<any> };
    waitForProjects?: Promise<void>;
  }
) => {
  if (autoSelect) {
    setLoadingConvList(true);
  }
  try {
    const data = await callHostApi('/api/chat-history');
    const list = data.conversations || [];
    setConversations(list);

    // Auto-select conversation on initial load: attempt saved conversation first, fallback to current project's conversation or fresh chat
    if (autoSelect && !activeConvoIdRef.current && messagesRef.current.length === 0) {
      const targetSavedId = savedConvoIdRef.current;
      const targetConvo = targetSavedId ? list.find((c: Conversation) => c.id === targetSavedId) : null;
      if (targetConvo) {
        const prefetchedPromise = (
          options?.prefetchedSavedConvo
          && options.prefetchedSavedConvo.id === targetConvo.id
        )
          ? options.prefetchedSavedConvo.promise
          : undefined;
        await selectConversation(targetConvo.id, targetConvo.project, false, prefetchedPromise);
      } else {
        if (!selectedProjectRef.current && options?.waitForProjects) {
          await options.waitForProjects;
        }
        const currentProj = selectedProjectRef.current;
        const matchingConvo = list.find((c: Conversation) => c.project === currentProj);
        if (matchingConvo) {
          await selectConversation(matchingConvo.id, matchingConvo.project, false);
        } else {
          startNewChat();
        }
      }
    }
  } catch (err) {
    console.error("Error loading conversations:", err);
  } finally {
    if (autoSelect) {
      setLoadingConvList(false);
    }
  }
};

const selectConversation = async (
  cid: string,
  projectName?: string,
  updateModelPreference = false,
  prefetchedDataPromise?: Promise<any>
) => {
  const mySeq = ++convoViewSeqRef.current;
  const selectedConversation = conversations.find((convo) => convo.id === cid);
  const conversationProject = projectName || selectedConversation?.project;
  const conversationProvider = selectedConversation?.provider
    || (
      cid.startsWith('codex_')
        ? 'codex'
        : cid.startsWith('claude_')
          ? 'claude'
          : cid.startsWith('kimi_')
            ? 'kimi'
            : cid.startsWith('grok_')
              ? 'xai'
              : cid.startsWith('muse_')
                ? 'muse'
                : cid.startsWith('deepseek_')
                  ? 'deepseek'
                  : cid.startsWith('zai_')
                    ? 'zai'
                  : 'agy'
    );
  if (conversationProject) {
    setSelectedProject(conversationProject);
    selectedProjectRef.current = conversationProject;
    updateActiveConversation(cid, conversationProject, conversationProvider);
  } else {
    activeConvoIdRef.current = cid;
    setActiveConvoId(cid);
    if (!cid.startsWith('temp_')) {
      SecureStore.setItemAsync(PREFERENCE_KEYS.convoId, cid).catch(() => {});
    }
  }
  updateMessages([]);
  syncActiveViewTaskState(cid);
  setLoadingState(true);
  try {
    const prefetched = prefetchedDataPromise ? await prefetchedDataPromise : null;
    const data = prefetched ?? await callHostApi(`/api/conversation/${cid}`);
    if (convoViewSeqRef.current !== mySeq || activeConvoIdRef.current !== cid) {
      return;
    }
    const resolvedProject = data.project || conversationProject;
    const resolvedProvider: AgentProvider = ['codex', 'claude', 'kimi', 'xai', 'muse', 'deepseek', 'zai', 'local'].includes(data.provider)
      ? data.provider
      : conversationProvider;
    if (resolvedProject) {
      setSelectedProject(resolvedProject);
      selectedProjectRef.current = resolvedProject;
      updateActiveConversation(cid, resolvedProject, resolvedProvider);
    }
    if (data.model && getModelOption(data.model)) {
      selectedModelRef.current = data.model;
      pendingSavedModelRef.current = null;
      setSelectedModel(data.model);
      if (updateModelPreference) {
        SecureStore.setItemAsync(PREFERENCE_KEYS.model, data.model).catch(() => {});
      }
      if (data.effort) {
        if (getCodexEfforts(data.model).some((item) => item.value === data.effort)) {
          setSelectedCodexEffort(data.effort);
          if (updateModelPreference) {
            SecureStore.setItemAsync(PREFERENCE_KEYS.codexEffort, data.effort).catch(() => {});
          }
        }
        if (getClaudeEfforts(data.model).some((item) => item.value === data.effort)) {
          setSelectedClaudeEffort(data.effort);
          if (updateModelPreference) {
            SecureStore.setItemAsync(PREFERENCE_KEYS.claudeEffort, data.effort).catch(() => {});
          }
        }
      }
      if (data.speed && getCodexSpeeds(data.model).some((item) => item.value === data.speed)) {
        setSelectedCodexSpeed(data.speed);
        if (updateModelPreference) {
          SecureStore.setItemAsync(PREFERENCE_KEYS.codexSpeed, data.speed).catch(() => {});
        }
      }
      if (data.thinking !== undefined) {
        const isLocalConvoModel = resolvedProvider === 'local' || getModelOption(data.model)?.provider === 'local';
        if (isLocalConvoModel) {
          const nextLocal = data.thinking === true;
          setSelectedLocalThinking(nextLocal);
          if (updateModelPreference) {
            SecureStore.setItemAsync(PREFERENCE_KEYS.localThinking, String(nextLocal)).catch(() => {});
          }
        } else {
          setSelectedClaudeThinking(data.thinking !== false);
          if (updateModelPreference) {
            SecureStore.setItemAsync(PREFERENCE_KEYS.claudeThinking, String(data.thinking !== false)).catch(() => {});
          }
        }
      }
    }
    pendingConversationScrollRef.current = true;
    updateMessages(data.messages || []);
    setTimeout(() => scrollMessagesToBottom(false), 250);
  } catch (err: any) {
    if (convoViewSeqRef.current === mySeq && activeConvoIdRef.current === cid) {
      Alert.alert("Error", "Failed to load chat logs.");
    }
  } finally {
    if (convoViewSeqRef.current === mySeq && activeConvoIdRef.current === cid) {
      syncActiveViewTaskState(cid);
      checkAndAttachActiveTask(cid, conversationProject);
    }
  }
};

  const startNewChat = async () => {
  const mySeq = ++convoViewSeqRef.current;
  setIsMultiProjectMode(false);
  setSelectedBatchProjects([]);
  const project = selectedProjectRef.current || selectedProject;
  const safeProj = (project || 'agy').replace(/[^a-zA-Z0-9_-]/g, '').substring(0, 30) || 'agy';
  const newId = `temp_${safeProj}_${Math.random().toString(36).substring(2, 11)}`;
  updateActiveConversation(newId, project, getModelOption(selectedModel)?.provider || 'agy');
  updateMessages([]);
  syncActiveViewTaskState(newId);
  try {
    const savedModel = await SecureStore.getItemAsync(PREFERENCE_KEYS.model);
    if (
      convoViewSeqRef.current === mySeq
      && activeConvoIdRef.current === newId
      && savedModel
      && activeModelsList.some((m) => m.value === savedModel)
    ) {
      selectedModelRef.current = savedModel;
      pendingSavedModelRef.current = null;
      setSelectedModel(savedModel);
      const savedProvider = getModelOption(savedModel)?.provider || 'agy';
      activeConvoProviderRef.current = savedProvider;
      setActiveConvoProvider(savedProvider);
    }
  } catch {}
};

const handleSelectProject = (project: string) => {
  if (isMultiProjectMode) {
    setSelectedBatchProjects((prev) =>
      prev.includes(project) ? prev.filter((p) => p !== project) : [...prev, project]
    );
    return;
  }
  convoViewSeqRef.current += 1;
  setSelectedProject(project);
  selectedProjectRef.current = project;
  activeConvoIdRef.current = '';
  activeConvoProjectRef.current = project;
  activeConvoProviderRef.current = getModelOption(selectedModel)?.provider || 'agy';
  setActiveConvoId('');
  setActiveConvoProject(project);
  setActiveConvoProvider(activeConvoProviderRef.current);
  updateMessages([]);
  syncActiveViewTaskState('');
  setIsProjectModalOpen(false);
  checkAndAttachActiveTask('', project);
  SecureStore.setItemAsync(PREFERENCE_KEYS.project, project).catch(() => {});
  SecureStore.deleteItemAsync(PREFERENCE_KEYS.convoId).catch(() => {});
};

const ensureActiveConversationForContext = () => {
const safeProj = (selectedProject || 'agy').replace(/[^a-zA-Z0-9_-]/g, '').substring(0, 30) || 'agy';
const conversationId = activeConvoId || `temp_${safeProj}_${Math.random().toString(36).substring(2, 11)}`;
if (!activeConvoId) {
updateActiveConversation(conversationId, selectedProject, getModelOption(selectedModel)?.provider || 'agy');
}
return conversationId;
};

const insertPromptText = (textToInsert: string) => {
setIsPlusModalOpen(false);
setInputText((current) => {
const start = Math.max(0, Math.min(inputSelectionRef.current.start, current.length));
const end = Math.max(start, Math.min(inputSelectionRef.current.end, current.length));
const next = current.substring(0, start) + textToInsert + current.substring(end);
const nextCursor = start + textToInsert.length;
setPromptCursor(nextCursor);
return next;
});
};

const getSlashSuggestions = () => {
const cursor = Math.max(0, Math.min(inputSelection.start, inputText.length));
const textBeforeCursor = inputText.substring(0, cursor);
const lastWord = textBeforeCursor.split(/\s+/).pop() || "";
if (!lastWord.startsWith("/")) return [];
return slashCommands.filter((command) => command.name.startsWith(lastWord));
};

const slashSuggestions = getSlashSuggestions();

const selectPromptSuggestion = (item: PromptSuggestion) => {
const cursor = Math.max(0, Math.min(inputSelection.start, inputText.length));
const textBeforeCursor = inputText.substring(0, cursor);
const triggerIndex = textBeforeCursor.lastIndexOf("/");
if (triggerIndex === -1) return;

const nextText = textBeforeCursor.substring(0, triggerIndex) + item.name + " " + inputText.substring(cursor);
const nextCursor = triggerIndex + item.name.length + 1;
setInputText(nextText);
setPromptCursor(nextCursor);
};

  const handleCameraCapture = async () => {
    setIsPlusModalOpen(false);
    try {
      const permission = await ImagePicker.requestCameraPermissionsAsync();
      if (!permission.granted) {
        Alert.alert("Camera Permission", "Please allow camera access to take photos/videos.");
        return;
      }

      const result = await ImagePicker.launchCameraAsync({
        mediaTypes: ['images', 'videos'],
        quality: 0.9,
      });

      if (result.canceled || result.assets.length === 0) return;

      const asset = result.assets[0];
      const isVid = asset.type === 'video' || Boolean(asset.uri.match(/\.(mp4|mov|mkv|webm)$/i));
      const mediaType = isVid ? 'video' : 'image';
      const ext = asset.uri.split('.').pop() || (isVid ? 'mp4' : 'jpg');
      const filename = `camera_${Date.now()}.${ext}`;

      addLocalAttachment(asset.uri, filename, mediaType as any);
    } catch (err: any) {
      Alert.alert("Error", err?.message || "Could not capture media.");
    }
  };

  const handleGalleryPick = async () => {
    setIsPlusModalOpen(false);
    const remainingSlots = getRemainingAttachmentSlots(localAttachmentsRef.current.length);
    if (remainingSlots <= 0) {
      Alert.alert("Limit Reached", `You can attach a maximum of ${MAX_PROMPT_ATTACHMENTS} files.`);
      return;
    }
    try {
      const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (!permission.granted) {
        Alert.alert("Photos Permission", "Please allow photo access to attach media context.");
        return;
      }

      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images', 'videos'],
        quality: 0.9,
        allowsMultipleSelection: remainingSlots > 1,
        selectionLimit: remainingSlots,
        orderedSelection: true,
      });

      if (result.canceled || result.assets.length === 0) return;

      const baseTimestamp = Date.now();
      const pickedItems: Omit<PromptAttachment, 'id'>[] = result.assets.map((asset, index) => {
        const isVid = asset.type === 'video' || Boolean(asset.uri.match(/\.(mp4|mov|mkv|webm)$/i));
        const mediaType: PromptAttachment['type'] = isVid ? 'video' : 'image';
        const ext = asset.uri.split('.').pop() || (isVid ? 'mp4' : 'jpg');
        const filename = asset.fileName || `gallery_${baseTimestamp}_${index + 1}.${ext}`;
        return {
          uri: asset.uri,
          name: filename,
          type: mediaType,
        };
      });

      addLocalAttachments(pickedItems);
    } catch (err: any) {
      Alert.alert("Error", err?.message || "Could not select media.");
    }
  };

  const handleDocumentPick = async () => {
    setIsPlusModalOpen(false);
    try {
      const result = await DocumentPicker.getDocumentAsync({
        type: '*/*',
        copyToCacheDirectory: true,
      });

      if (result.canceled || result.assets.length === 0) return;

      const asset = result.assets[0];
      const filename = asset.name || `doc_${Date.now()}`;

      addLocalAttachment(asset.uri, filename, 'document');
    } catch (err: any) {
      Alert.alert("Error", err?.message || "Could not select document.");
    }
  };

  const startAudioRecording = async () => {
    setIsPlusModalOpen(false);
    try {
      const permission = await Audio.requestPermissionsAsync();
      if (!permission.granted) {
        Alert.alert("Permission Required", "Please allow microphone access to record audio.");
        return;
      }
      await Audio.setAudioModeAsync({
        allowsRecordingIOS: true,
        playsInSilentModeIOS: true,
      });

      const { recording } = await Audio.Recording.createAsync(
        Audio.RecordingOptionsPresets.HIGH_QUALITY
      );
      setAudioRecording(recording);
      setIsRecordingAudio(true);
      showToast("Recording started...");
    } catch (err: any) {
      Alert.alert("Recording Error", err.message || "Failed to start recording.");
    }
  };

  const stopAudioRecording = async () => {
    if (!audioRecording) return;
    setIsRecordingAudio(false);
    try {
      await audioRecording.stopAndUnloadAsync();
      const uri = audioRecording.getURI();
      setAudioRecording(null);
      if (!uri) throw new Error("No recording URI found");

      const filename = `voice_${Date.now()}.m4a`;
      addLocalAttachment(uri, filename, 'audio');
    } catch (err: any) {
      Alert.alert("Recording Failed", err.message || "Failed to stop recording.");
    }
  };

const enqueuePrompt = (messageText: string, attachments: PromptAttachment[]) => {
const userMsg = messageText.trim();
if (!userMsg && attachments.length === 0) return;

if (inputText === messageText) {
setInputText('');
}
setLocalAttachments([]);

const conversationId = activeConvoIdRef.current || ensureActiveConversationForContext();
const queuedProvider = getModelOption(selectedModel)?.provider || 'agy';
const nextQueue = [
...queuedPromptsRef.current,
{
id: `${Date.now()}_${Math.random().toString(36).substring(2, 8)}`,
content: userMsg,
attachments: [...attachments],
model: selectedModel,
provider: queuedProvider,
effort: ['claude', 'xai', 'muse'].includes(queuedProvider) ? selectedClaudeEffort : selectedCodexEffort,
speed: selectedCodexSpeed,
thinking: queuedProvider === 'local' ? selectedLocalThinking : selectedClaudeThinking,
target: selectedTarget,
project: selectedProjectRef.current,
conversationId,
},
];
setQueuedPromptList(nextQueue);
showToast("Prompt queued");
setTimeout(() => scrollViewRef.current?.scrollToEnd({ animated: true }), 100);
};

const cancelQueuedPrompt = (promptId: string) => {
const nextQueue = queuedPromptsRef.current.filter((item) => item.id !== promptId);
setQueuedPromptList(nextQueue);
showToast("Queued prompt cancelled");
};

const replaceQueuedConversationId = (oldConversationId: string, nextConversationId: string) => {
const nextQueue = queuedPromptsRef.current.map((item) =>
item.conversationId === oldConversationId ? { ...item, conversationId: nextConversationId } : item
);
setQueuedPromptList(nextQueue);
};

  const getRunningTaskForConversation = (convoId?: string | null): RunningProjectTask | null => {
    if (!convoId) return null;
    const all = Object.values(runningTasksRef.current);
    return (
      all.find(
        (t) =>
          (t.status === 'running' || t.status === 'queued') &&
          (t.conversationId === convoId || t.originalConversationId === convoId)
      ) || null
    );
  };

  const syncRunningTasksListState = () => {
    const active = Object.values(runningTasksRef.current).filter(
      (t) => t.status === 'running' || t.status === 'queued'
    );
    setRunningTasks(active);
  };

  const syncActiveViewTaskState = (convoIdOverride?: string) => {
    const targetCid = convoIdOverride !== undefined ? convoIdOverride : activeConvoIdRef.current;
    const currentTask = getRunningTaskForConversation(targetCid);
    if (currentTask) {
      activeTaskIdRef.current = currentTask.taskId;
      setLoadingState(true);
      setTaskProgressEvents([...currentTask.events]);
    } else {
      activeTaskIdRef.current = null;
      setLoadingState(false);
      setTaskProgressEvents([]);
    }
  };

  const processNextQueuedPrompt = (targetConversationId?: string) => {
    if (queuedPromptsRef.current.length === 0) return;
    const candidateIdx = queuedPromptsRef.current.findIndex((item) => {
      if (targetConversationId && item.conversationId !== targetConversationId) return false;
      return !getRunningTaskForConversation(item.conversationId);
    });
    if (candidateIdx === -1) return;

    const nextPrompt = queuedPromptsRef.current[candidateIdx];
    const remainingQueue = queuedPromptsRef.current.filter((_, idx) => idx !== candidateIdx);
    setQueuedPromptList(remainingQueue);
    const isCurrentView = activeConvoIdRef.current === nextPrompt.conversationId;
    sendChatMessage(nextPrompt.content, isCurrentView ? messagesRef.current : [], false, {
      attachments: nextPrompt.attachments,
      model: nextPrompt.model,
      provider: nextPrompt.provider,
      effort: nextPrompt.effort,
      speed: nextPrompt.speed,
      thinking: nextPrompt.thinking,
      target: nextPrompt.target,
      project: nextPrompt.project,
      conversationId: nextPrompt.conversationId,
      allowQueue: false,
    });
  };

  const pollAllRunningTasksTick = async () => {
    if (taskPollBusyRef.current) return;
    const activeIds = Object.keys(runningTasksRef.current);
    if (activeIds.length === 0) {
      if (taskPollerTimerRef.current) {
        clearInterval(taskPollerTimerRef.current);
        taskPollerTimerRef.current = null;
      }
      return;
    }

    taskPollBusyRef.current = true;
    try {
      await Promise.all(
        activeIds.map(async (taskId) => {
          const rec = runningTasksRef.current[taskId];
          if (!rec || rec.isPendingStart) return;
          try {
            const taskResponse = await callHostApi(`/api/chat-tasks/${taskId}?after=${rec.lastSeq}`);
            if (!taskResponse) return;

            rec.status = taskResponse.status || rec.status;
            if (taskResponse.conversation_id) {
              rec.conversationId = taskResponse.conversation_id;
            }
            if (Array.isArray(taskResponse.events) && taskResponse.events.length > 0) {
              taskResponse.events.forEach((ev: ChatTaskEvent) => {
                rec.events.push(ev);
                rec.lastSeq = Math.max(rec.lastSeq, ev.seq);
              });
              const viewingThis =
                activeConvoIdRef.current === rec.conversationId ||
                activeConvoIdRef.current === rec.originalConversationId;
              if (viewingThis) {
                setTaskProgressEvents([...rec.events]);
                setTimeout(() => scrollViewRef.current?.scrollToEnd({ animated: true }), 100);
              }
            }

            if (
              taskResponse.status === 'success' ||
              taskResponse.status === 'error' ||
              taskResponse.status === 'cancelled'
            ) {
              delete runningTasksRef.current[taskId];
              const response = taskResponse.result || {
                status: taskResponse.status,
                reply:
                  taskResponse.status === 'cancelled'
                    ? '⏹️ **Prompt cancelled by user**'
                    : '⚠️ Task ended.',
                conversation_id: rec.conversationId,
              };
              const resolvedCid = response.conversation_id || rec.conversationId || rec.originalConversationId;
              const isViewingThisConvo =
                activeConvoIdRef.current === rec.originalConversationId ||
                activeConvoIdRef.current === rec.conversationId ||
                (Boolean(resolvedCid) && activeConvoIdRef.current === resolvedCid);

              if (resolvedCid && resolvedCid !== rec.originalConversationId) {
                replaceQueuedConversationId(rec.originalConversationId, resolvedCid);
              }

              if (isViewingThisConvo) {
                if (response && response.reply) {
                  const validMetrics = isValidResponseMetrics(response.metrics)
                    ? response.metrics
                    : undefined;
                  setMessages((prevMsgs) => {
                    const lastMsg = prevMsgs[prevMsgs.length - 1];
                    if (lastMsg && lastMsg.role === 'assistant' && lastMsg.content === response.reply) {
                      if (validMetrics && !isValidResponseMetrics(lastMsg.metrics)) {
                        const upgraded = [
                          ...prevMsgs.slice(0, -1),
                          { ...lastMsg, metrics: validMetrics },
                        ];
                        messagesRef.current = upgraded;
                        return upgraded;
                      }
                      return prevMsgs;
                    }
                    const updated: Message[] = [
                      ...prevMsgs,
                      {
                        role: 'assistant',
                        content: String(response.reply),
                        ...(validMetrics ? { metrics: validMetrics } : {}),
                      },
                    ];
                    messagesRef.current = updated;
                    return updated;
                  });
                }
                if (resolvedCid && resolvedCid !== activeConvoIdRef.current) {
                  updateActiveConversation(
                    resolvedCid,
                    rec.workspace || selectedProjectRef.current,
                    rec.provider || activeConvoProviderRef.current
                  );
                }
                syncActiveViewTaskState(resolvedCid);
                setTimeout(() => scrollViewRef.current?.scrollToEnd({ animated: true }), 100);
              } else {
                const icon = taskResponse.status === 'success' ? '✓' : taskResponse.status === 'cancelled' ? '⏹' : '⚠️';
                showToast(`${icon} [${rec.workspace}] ${taskResponse.status === 'success' ? 'Task completed' : 'Task finished'}`);
              }

              loadConversations(false);
              fetchUsageLimits();
              setTimeout(() => processNextQueuedPrompt(resolvedCid), 0);
            }
          } catch (err) {
            console.warn('Error polling task', taskId, err);
          }
        })
      );

      syncRunningTasksListState();
      syncActiveViewTaskState();

      if (Object.keys(runningTasksRef.current).length === 0 && taskPollerTimerRef.current) {
        clearInterval(taskPollerTimerRef.current);
        taskPollerTimerRef.current = null;
      }
    } finally {
      taskPollBusyRef.current = false;
    }
  };

  const ensureRunningTaskPoller = () => {
    syncRunningTasksListState();
    syncActiveViewTaskState();
    if (!taskPollerTimerRef.current && Object.keys(runningTasksRef.current).length > 0) {
      taskPollerTimerRef.current = setInterval(pollAllRunningTasksTick, 1300);
    }
  };

  const registerRunningTask = (task: RunningProjectTask) => {
    runningTasksRef.current[task.taskId] = task;
    ensureRunningTaskPoller();
  };

  const checkAndAttachActiveTask = async (currentConvoId?: string, currentProject?: string) => {
    const expectedSeq = convoViewSeqRef.current;
    const convoId = currentConvoId !== undefined ? currentConvoId : activeConvoIdRef.current;
    const project = currentProject !== undefined ? currentProject : selectedProjectRef.current;

    try {
      const res = await callHostApi('/api/chat-tasks?active_only=true');
      if (!res || !Array.isArray(res.tasks)) {
        if (convoViewSeqRef.current === expectedSeq && activeConvoIdRef.current === convoId) {
          syncActiveViewTaskState(convoId);
        }
        return;
      }

      res.tasks.forEach((t: any) => {
        if (!t.task_id || runningTasksRef.current[t.task_id]) return;
        const evs: ChatTaskEvent[] = Array.isArray(t.events) ? t.events : [];
        const lastSeq = evs.reduce((max, ev) => Math.max(max, ev.seq ?? -1), -1);
        runningTasksRef.current[t.task_id] = {
          taskId: t.task_id,
          batchId: t.batch_id || null,
          workspace: t.workspace || 'agy',
          conversationId: t.conversation_id || '',
          originalConversationId: t.original_conversation_id || t.conversation_id || '',
          message: t.message || '',
          status: t.status || 'running',
          events: evs,
          lastSeq,
          provider: t.provider || 'agy',
        };
      });

      syncRunningTasksListState();
      if (Object.keys(runningTasksRef.current).length > 0) {
        ensureRunningTaskPoller();
      }

      // If the user switched to a New Conversation or another chat while this request was in flight,
      // never inject the previous working conversation's messages or loading state into the new view.
      if (convoViewSeqRef.current !== expectedSeq || activeConvoIdRef.current !== convoId) {
        syncActiveViewTaskState();
        return;
      }

      const activeTask = Object.values(runningTasksRef.current).find((t) => {
        if (convoId && (t.conversationId === convoId || t.originalConversationId === convoId)) {
          return true;
        }
        return false;
      });

      if (!activeTask) {
        syncActiveViewTaskState(convoId);
        return;
      }

      if (activeTask.message) {
        setMessages((prevMsgs) => {
          if (activeConvoIdRef.current !== convoId && activeConvoIdRef.current !== activeTask.conversationId) {
            return prevMsgs;
          }
          const hasUserMsg = prevMsgs.some(
            (m) => m.role === 'user' && (m.content === activeTask.message || m.content.includes(activeTask.message))
          );
          if (!hasUserMsg) {
            const updated: Message[] = [
              ...prevMsgs,
              { role: 'user', content: String(activeTask.message) },
            ];
            messagesRef.current = updated;
            return updated;
          }
          return prevMsgs;
        });
      }

      if (activeTask.conversationId && activeTask.conversationId !== convoId && !activeTask.conversationId.startsWith('temp_')) {
        updateActiveConversation(activeTask.conversationId, project || activeTask.workspace || 'agy', activeTask.provider || 'agy');
      }
      syncActiveViewTaskState(activeTask.conversationId || convoId);
    } catch (err) {
      console.error("Error checking active task:", err);
    }
  };

  const sendBatchProjectsMessage = async (
    userMsg: string,
    targetProjects: string[],
    requestModel: string,
    requestProvider: AgentProvider,
    requestEffort: string,
    requestSpeed: string,
    requestThinking: boolean,
    requestTarget: string,
  ) => {
    const summaryPrompt = `[Multi-Project → ${targetProjects.join(', ')}]\n\n${userMsg}`;
    const updatedMessages = [...messagesRef.current, { role: 'user', content: summaryPrompt } as Message];
    updateMessages(updatedMessages);
    setTimeout(() => scrollViewRef.current?.scrollToEnd({ animated: true }), 100);

    try {
      const batchRes = await callHostApi('/api/chat-tasks/batch', {
        method: 'POST',
        body: JSON.stringify({
          message: userMsg,
          model: requestModel,
          provider: requestProvider,
          effort: requestEffort,
          speed: requestSpeed,
          thinking: requestThinking,
          workspaces: targetProjects,
          target: requestTarget,
          profile_id: selectedProfileId || undefined,
        }),
      });
      if (!batchRes || !Array.isArray(batchRes.tasks)) {
        throw new Error('Failed to start multi-project batch tasks');
      }
      batchRes.tasks.forEach((t: any) => {
        runningTasksRef.current[t.task_id] = {
          taskId: t.task_id,
          batchId: batchRes.batch_id,
          workspace: t.workspace,
          conversationId: t.conversation_id,
          originalConversationId: t.conversation_id,
          message: userMsg,
          status: t.status || 'running',
          events: [],
          lastSeq: -1,
          provider: requestProvider,
        };
      });
      ensureRunningTaskPoller();
      const statusCard = `🚀 **Dispatched simultaneously to ${batchRes.tasks.length} projects**: ${batchRes.tasks
        .map((t: any) => `\`${t.workspace}\``)
        .join(', ')}\n\nTap any running project chip above to inspect its live progress or switch workspaces freely.`;
      updateMessages([...updatedMessages, { role: 'assistant', content: statusCard }]);
      showToast(`Running across ${batchRes.tasks.length} projects`);
    } catch (err: any) {
      Alert.alert('Multi-Project Dispatch Failed', err.message || 'Could not start parallel tasks.');
    }
  };

  const sendChatMessage = async (
    messageText: string,
    baseMessages = messagesRef.current,
    clearPrompt = false,
    options?: Partial<QueuedPrompt> & { allowQueue?: boolean }
  ) => {
    const attachmentsForPrompt = getPromptAttachments(options?.attachments, localAttachments);
    const hasAttachments = attachmentsForPrompt.length > 0;
    if (!messageText.trim() && !hasAttachments) return;

    const userMsg = messageText.trim();
    if (clearPrompt) {
      setInputText('');
    }

    const requestModel = options?.model || selectedModel;
    const requestProvider = options?.provider || getModelOption(requestModel)?.provider || 'agy';
    const requestEffort = options?.effort
      || (['claude', 'xai', 'muse'].includes(requestProvider) ? selectedClaudeEffort : selectedCodexEffort);
    const requestSpeed = options?.speed || selectedCodexSpeed;
    const defaultModelThinking = requestProvider === 'local' ? selectedLocalThinking : selectedClaudeThinking;
    const requestThinking = options?.thinking ?? defaultModelThinking;
    const requestTarget = options?.target || selectedTarget;

    // Support `/multi proj1,proj2 <prompt>` or Multi-Project Mode selection
    const multiCmdMatch = !options?.conversationId ? userMsg.match(/^\/multi\s+([^\s]+)\s+([\s\S]+)$/i) : null;
    if (multiCmdMatch) {
      const cmdProjects = multiCmdMatch[1].split(',').map((s) => s.trim()).filter(Boolean);
      const cmdPrompt = multiCmdMatch[2].trim();
      if (cmdProjects.length > 0 && cmdPrompt) {
        await sendBatchProjectsMessage(
          cmdPrompt,
          cmdProjects,
          requestModel,
          requestProvider,
          requestEffort,
          requestSpeed,
          requestThinking,
          requestTarget
        );
        return;
      }
    }

    if (!options?.conversationId && isMultiProjectMode && selectedBatchProjects.length > 1) {
      await sendBatchProjectsMessage(
        userMsg,
        selectedBatchProjects,
        requestModel,
        requestProvider,
        requestEffort,
        requestSpeed,
        requestThinking,
        requestTarget
      );
      return;
    }

    const effectiveSelectedProject =
      !options?.project && isMultiProjectMode && selectedBatchProjects.length === 1
        ? selectedBatchProjects[0]
        : (options?.project || selectedProjectRef.current);
    const requestProject = (effectiveSelectedProject && effectiveSelectedProject.length <= 100 && !effectiveSelectedProject.includes('\n'))
      ? effectiveSelectedProject
      : 'agy';
    const safeProj = requestProject.replace(/[^a-zA-Z0-9_-]/g, '').substring(0, 30) || 'agy';

    const shouldReuseConversation = activeConvoIdRef.current
      && activeConvoProjectRef.current === requestProject
      && activeConvoProviderRef.current === requestProvider;
    const candidateConvoId = options?.conversationId || (shouldReuseConversation
      ? activeConvoIdRef.current
      : `temp_${safeProj}_${Math.random().toString(36).substring(2, 11)}`);

    // Only queue if THIS specific conversation already has a running task!
    // Other projects/conversations execute immediately in parallel.
    if (getRunningTaskForConversation(candidateConvoId) && options?.allowQueue !== false) {
      enqueuePrompt(userMsg, attachmentsForPrompt);
      return;
    }

    const isSendingForCurrentView =
      !options?.conversationId || options.conversationId === activeConvoIdRef.current;

    // Add user message to display instantly when viewing this conversation
    const displayMsg = hasAttachments
      ? (attachmentsForPrompt.map(a => `![Attached Image](${a.uri}?type=${a.type})`).join('\n') + '\n\n' + userMsg).trim()
      : userMsg;

    if (isSendingForCurrentView) {
      const updatedMessages = [...baseMessages, { role: 'user', content: displayMsg } as Message];
      updateMessages(updatedMessages);
      setTimeout(() => scrollViewRef.current?.scrollToEnd({ animated: true }), 100);
    }

    const attachmentsToUpload = [...attachmentsForPrompt];
    // A queued send must not clear attachments being composed for a later prompt.
    if (options?.attachments === undefined) {
      setLocalAttachments([]);
    }

    const pendingTaskKey = `pending_${Date.now()}_${Math.random().toString(36).substring(2, 8)}`;
    try {
      const convoId = candidateConvoId;
      if (isSendingForCurrentView && (!shouldReuseConversation || activeConvoIdRef.current !== convoId)) {
        updateActiveConversation(convoId, requestProject, requestProvider);
      }

      runningTasksRef.current[pendingTaskKey] = {
        taskId: pendingTaskKey,
        isPendingStart: true,
        batchId: null,
        workspace: requestProject,
        conversationId: convoId,
        originalConversationId: convoId,
        message: userMsg,
        status: 'running',
        events: [{ seq: -1, type: 'progress', message: `Starting in ${requestProject}...` }],
        lastSeq: -1,
        provider: requestProvider,
      };
      syncRunningTasksListState();
      if (activeConvoIdRef.current === convoId) {
        setLoadingState(true);
        setTaskProgressEvents([{ seq: -1, type: 'progress', message: `Starting in ${requestProject}...` }]);
      }

      // Upload local attachments if any right before posting task
      if (attachmentsToUpload.length > 0) {
        setUploadingMedia(true);
        try {
          for (const attachment of attachmentsToUpload) {
            await uploadMedia(attachment.uri, attachment.name, convoId);
          }
        } catch (uploadErr: any) {
          if (activeConvoIdRef.current === convoId) {
            setLocalAttachments(attachmentsToUpload);
          }
          throw uploadErr;
        } finally {
          setUploadingMedia(false);
        }
      }

      const startResponse = await callHostApi('/api/chat-tasks', {
        method: 'POST',
        body: JSON.stringify({
          message: userMsg,
          model: requestModel,
          provider: requestProvider,
          effort: requestEffort,
          speed: requestSpeed,
          thinking: requestThinking,
          workspace: requestProject,
          target: requestTarget,
          conversation_id: convoId,
          profile_id: selectedProfileId || undefined,
        })
      });

      if (!startResponse?.task_id) {
        throw new Error('Failed to start chat task');
      }

      delete runningTasksRef.current[pendingTaskKey];
      registerRunningTask({
        taskId: startResponse.task_id,
        batchId: null,
        workspace: requestProject,
        conversationId: convoId,
        originalConversationId: convoId,
        message: userMsg,
        status: startResponse.status || 'running',
        events: [],
        lastSeq: -1,
        provider: requestProvider,
      });
    } catch (err: any) {
      delete runningTasksRef.current[pendingTaskKey];
      syncRunningTasksListState();
      syncActiveViewTaskState();
      Alert.alert("Failed to send", err.message || "Failed to submit message to host.");
      if (clearPrompt && activeConvoIdRef.current === candidateConvoId) {
        setInputText(userMsg); // Restore prompt text only if still viewing the same conversation
      }
    }
  };

  const handleCancelTaskById = async (taskId: string) => {
    try {
      await callHostApi(`/api/chat-tasks/${taskId}/cancel`, {
        method: 'POST',
      });
      await pollAllRunningTasksTick();
    } catch (err: any) {
      console.warn('Failed to cancel task:', err);
    }
  };

  const handleCancelPrompt = async () => {
    const currentTask = getRunningTaskForConversation(activeConvoIdRef.current || activeConvoId);
    const taskId = currentTask?.taskId || activeTaskIdRef.current;
    if (!taskId) {
      const convoId = activeConvoIdRef.current || activeConvoId;
      if (convoId) {
        try {
          await callHostApi('/api/chat-tasks/cancel', {
            method: 'POST',
            body: JSON.stringify({ conversation_id: convoId })
          });
          await pollAllRunningTasksTick();
        } catch (err) {
          console.warn("Error cancelling chat task by conversation:", err);
        }
      }
      return;
    }
    await handleCancelTaskById(taskId);
  };

  const handleSend = async () => {
    sendChatMessage(inputText, messagesRef.current, true);
  };

  const handleQuestionResponse = (messageIndex: number, answer: string) => {
    const disabledMessages = messages.map((msg, index) =>
      index === messageIndex ? { ...msg, disabled: true } : msg
    );
    updateMessages(disabledMessages);
    sendChatMessage(answer, disabledMessages, false);
  };

  const handleDisconnect = () => {
    Alert.alert("Disconnect", "Are you sure you want to disconnect from this workspace?", [
      { text: "Cancel", style: "cancel" },
      { text: "Disconnect", style: "destructive", onPress: async () => {
        setIsConnected(false);
        await clearConnection();
        onDisconnect();
      }}
    ]);
  };

  const fetchUsageLimits = async (overrideProfileId?: string | null, forceRefresh: boolean = false) => {
    usageLimitControllerRef.current?.abort();
    const controller = new AbortController();
    usageLimitControllerRef.current = controller;
    const timeoutId = setTimeout(() => controller.abort(), USAGE_LIMIT_TIMEOUT_MS);

    setLoadingUsage(true);
    setUsageLimitError('');
    try {
      const activeProf = overrideProfileId !== undefined ? overrideProfileId : selectedProfileIdRef.current;
      const normalizedProf = typeof activeProf === 'string' ? activeProf.trim() : '';
      const validProf = normalizedProf && !['null', 'undefined', 'none', 'default'].includes(normalizedProf.toLowerCase())
        ? normalizedProf
        : null;
      const queryParts: string[] = [];
      if (validProf) queryParts.push(`profile_id=${encodeURIComponent(validProf)}`);
      if (forceRefresh) queryParts.push('refresh=true');
      const queryString = queryParts.length > 0 ? `?${queryParts.join('&')}` : '';
      let data: any;
      try {
        data = await callHostApi(`/api/usage-limits${queryString}`, { signal: controller.signal });
      } catch (apiErr: any) {
        // Self-heal: If the requested profile was deleted or does not exist on the current host,
        // clear selected profile, reload profiles, and fallback to default host usage.
        const isProfileNotFound = apiErr?.status === 404
          && typeof apiErr?.message === 'string'
          && /profile not found/i.test(apiErr.message);
        if (validProf && isProfileNotFound && !controller.signal.aborted) {
          console.warn(`Profile "${validProf}" not found on host. Falling back to default host usage.`);
          data = await callHostApi(`/api/usage-limits${forceRefresh ? '?refresh=true' : ''}`, { signal: controller.signal });
          selectedProfileIdRef.current = null;
          setSelectedProfileId(null);
          void loadHarnessProfiles();
          showToast('Account profile was unavailable. Showing default account usage.');
        } else if (isConnectionError(apiErr) && !controller.signal.aborted) {
          // Transient tunnel swap / reconnect retry once before surfacing failure.
          await new Promise((resolve) => setTimeout(resolve, 1500));
          if (controller.signal.aborted) throw apiErr;
          data = await callHostApi(`/api/usage-limits${queryString}`, { signal: controller.signal });
        } else {
          throw apiErr;
        }
      }
      if (usageLimitControllerRef.current !== controller || controller.signal.aborted) return;
      setUsageLimitData(data);
    } catch (err: any) {
      console.error("Error loading usage limits:", err);
      if (usageLimitControllerRef.current !== controller) {
        return;
      }
      if (controller.signal.aborted) {
        setUsageLimitError("Showing cached usage data. Refresh is taking longer than usual while the current task is running.");
      } else {
        setUsageLimitError(err?.message || "Showing cached usage data. Refresh failed.");
      }
    } finally {
      clearTimeout(timeoutId);
      if (usageLimitControllerRef.current === controller) {
        usageLimitControllerRef.current = null;
        setLoadingUsage(false);
      }
    }
  };

  useEffect(() => {
    if (!didMountProfileUsageRef.current) {
      didMountProfileUsageRef.current = true;
      return;
    }
    fetchUsageLimits(selectedProfileId, true);
  }, [selectedProfileId]);

  const getActiveUsagePercentage = () => {
    if (!usageLimitData) return 0;
    if (usageLimitData.providers) {
      const entry = usageLimitData.providers[pinnedUsageProvider || getUsageProviderIdForModel(selectedModel)];
      if (!entry?.available || !Number.isFinite(Number(entry.usedPercent))) return 0;
      return usageMode === 'usage'
        ? Number(entry.usedPercent)
        : Number(entry.remainingPercent ?? Math.max(0, 100 - Number(entry.usedPercent)));
    }
    if (isCodexModel(selectedModel)) {
      const primary = usageLimitData.codexRateLimits?.primary;
      if (primary) {
        return usageMode === 'usage'
          ? Number(primary.usedPercent ?? 0)
          : Number(primary.remainingPercent ?? Math.max(0, 100 - (primary.usedPercent ?? 0)));
      }
    }
    const bucket = getUsageBucketForModel(selectedModel);
    if (bucket.key === 'gemini') {
      const hourly = usageLimitData.geminiRateLimits?.hourly;
      if (usageLimitData.geminiRateLimits?.source !== "antigravity" || usageLimitData.geminiRateLimits?.available !== true || !Number.isFinite(hourly?.usedPercent)) return 0;
      return usageMode === 'usage'
        ? Number(hourly.usedPercent ?? 0)
        : Number(hourly.remainingPercent ?? Math.max(0, 100 - (hourly.usedPercent ?? 0)));
    }
    if (bucket.key === 'claude' && bucket.rateLimitsField) {
      const claudeLimits = usageLimitData[bucket.rateLimitsField];
      if (claudeLimits?.available !== true) return 0;
      const hourly = claudeLimits.hourly || claudeLimits;
      return usageMode === 'usage'
        ? Number(hourly.usedPercent ?? 0)
        : Number(hourly.remainingPercent ?? Math.max(0, 100 - (hourly.usedPercent ?? 0)));
    }
    const activeHourlyPercent = Number(usageLimitData[`${bucket.key}HourlyPercent`] ?? 0);
    return usageMode === 'usage' ? activeHourlyPercent : Math.max(0, 100 - activeHourlyPercent);
  };

  const renderCircularChart = (percent: number, color: string) => {
    const size = 28;
    const strokeWidth = 3;
    const radius = (size - strokeWidth) / 2;
    const circumference = 2 * Math.PI * radius;
    const strokeDashoffset = circumference - (Math.min(100, Math.max(0, percent)) / 100) * circumference;

    return (
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
        <Text style={[styles.usageRowPercent, { color: theme.textPrimary }]}>{percent.toFixed(1)}%</Text>
        <Svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
          <Circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke={isDark ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'}
            strokeWidth={strokeWidth}
            fill="none"
          />
          <Circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke={color}
            strokeWidth={strokeWidth}
            fill="none"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            strokeLinecap="round"
            transform={`rotate(-90 ${size / 2} ${size / 2})`}
          />
        </Svg>
      </View>
    );
  };

  const formatResetDuration = (resetIso?: string) => {
    if (!resetIso) return '';
    try {
      const resetMs = new Date(resetIso).getTime();
      const diffMs = resetMs - Date.now();
      if (diffMs <= 0) return 'shortly';
      const diffMins = Math.round(diffMs / 60000);
      if (diffMins < 60) return `in ${diffMins} minutes`;
      const diffHours = Math.floor(diffMins / 60);
      const remainingMins = diffMins % 60;
      if (diffHours < 24) return remainingMins > 0 ? `in ${diffHours}h ${remainingMins}m` : `in ${diffHours} hours`;
      const diffDays = Math.floor(diffHours / 24);
      return `in ${diffDays} days`;
    } catch {
      return '';
    }
  };

  const renderUsageLimitRow = (
    bucket: UsageBucketKey,
    period: UsagePeriodKey,
    label: string,
    rateLimitsField?: ClaudeRateLimitsField,
  ) => {
    const rateLimits = bucket === 'gemini'
      ? usageLimitData?.geminiRateLimits
      : bucket === 'claude'
        ? usageLimitData?.[rateLimitsField || 'claudeRateLimits']
        : null;

    const reportedWindow = period === 'Weekly' ? rateLimits?.weekly : rateLimits?.hourly;
    if ((bucket === 'gemini' || rateLimits) &&
        ((bucket === 'gemini' && rateLimits?.source !== 'antigravity') || rateLimits?.available !== true || !Number.isFinite(reportedWindow?.usedPercent))) {
      return (
        <View style={styles.usageRow}>
          <View style={styles.usageRowLabel}>
            <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{label}</Text>
            <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>
              {(rateLimits?.available !== true && rateLimits?.description) ||
                'Quota unavailable. Check Antigravity for account limits.'}
            </Text>
          </View>
          <Text style={{ color: theme.textSecondary }}>—</Text>
        </View>
      );
    }

    if (rateLimits) {
      const bucketData = reportedWindow;
      const usedPercent = Number(bucketData?.usedPercent ?? rateLimits.usedPercent ?? 0);
      const remainingPercent = Number(bucketData?.remainingPercent ?? rateLimits.remainingPercent ?? Math.max(0, 100 - usedPercent));
      const displayPercent = usageMode === 'usage' ? usedPercent : remainingPercent;
      const resetTime = bucketData?.resetTime ?? rateLimits.resetTime;
      const resetText = formatResetDuration(resetTime);
      const customDesc = bucketData?.description;

      let periodDesc = '';
      if (usageMode === 'usage') {
        periodDesc = period === 'Weekly'
          ? `Used ${usedPercent.toFixed(0)}% of your weekly quota`
          : `Used ${usedPercent.toFixed(0)}% of your 5-hour limit`;
      } else {
        if (customDesc) {
          periodDesc = customDesc;
        } else if (remainingPercent >= 100) {
          periodDesc = period === 'Weekly'
            ? 'You have 100% of your weekly limit remaining'
            : 'You have 100% of your 5-hour limit remaining';
        } else {
          periodDesc = period === 'Weekly'
            ? `You have used some of your weekly limit${resetText ? `, it will fully refresh ${resetText}` : ''}`
            : `You have used some of your 5-hour limit${resetText ? `, it will fully refresh ${resetText}` : ''}`;
        }
      }

      return (
        <View style={styles.usageRow}>
          <View style={styles.usageRowLabel}>
            <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{label}</Text>
            <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>
              {periodDesc}
            </Text>
          </View>
          {renderCircularChart(displayPercent, theme.statusGreen)}
        </View>
      );
    }

    // Older KookAI servers only sent estimated token budgets for this bucket.
    // Those were never account quota, so show the gap instead of a number.
    return (
      <View style={styles.usageRow}>
        <View style={styles.usageRowLabel}>
          <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{label}</Text>
          <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>
            This KookAI server does not report live account usage for this provider. Update the server to see it.
          </Text>
        </View>
        <Text style={{ color: theme.textSecondary }}>—</Text>
      </View>
    );
  };

  const formatCodexResetDate = (timestampSeconds?: number | null) => {
    if (!timestampSeconds) return '';
    try {
      return new Date(timestampSeconds * 1000).toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
      });
    } catch {
      return '';
    }
  };

  const formatCodexWindowLabel = (windowDurationMins?: number | null) => {
    if (windowDurationMins === 10080) return 'Weekly Limit';
    if (windowDurationMins === 300) return 'Five Hour Limit';
    if (windowDurationMins && windowDurationMins >= 60) {
      const hours = windowDurationMins / 60;
      return `${Number.isInteger(hours) ? hours : hours.toFixed(1)} Hour Limit`;
    }
    return 'Usage Limit';
  };

  const renderCodexRateLimitRow = (windowData: any, fallbackLabel: string) => {
    if (!windowData) return null;
    const usedPercent = Number(windowData.usedPercent ?? 0);
    const remainingPercent = Number(windowData.remainingPercent ?? Math.max(0, 100 - usedPercent));
    const displayPercent = usageMode === 'usage' ? usedPercent : remainingPercent;
    const resetDate = formatCodexResetDate(windowData.resetsAt);

    return (
      <View style={styles.usageRow}>
        <View style={styles.usageRowLabel}>
          <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>
            {formatCodexWindowLabel(windowData.windowDurationMins) || fallbackLabel}
          </Text>
          <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>
            {usageMode === 'usage'
              ? `Used ${usedPercent.toFixed(0)}% of your Codex account limit${resetDate ? `; resets ${resetDate}` : ''}`
              : `${remainingPercent.toFixed(0)}% remaining${resetDate ? `; resets ${resetDate}` : ''}`
            }
          </Text>
        </View>
        {renderCircularChart(displayPercent, theme.statusGreen)}
      </View>
    );
  };

  const renderProviderWindowRow = (win: any) => {
    const displayPercent = usageWindowDisplayPercent(win, usageMode);
    const used = Number(win?.usedPercent ?? 0);
    const remaining = Number(win?.remainingPercent ?? Math.max(0, 100 - used));
    const resetText = formatResetDuration(win?.resetTime);
    const resetSuffix = resetText ? `, resets ${resetText}` : '';
    const detail = String(win?.description || '').trim();
    const detailIsSentence = /[.!]$/.test(detail);
    let desc: string;
    if (usageMode === 'usage') {
      desc = `Used ${used.toFixed(0)}% of this limit${resetSuffix}.${detail && !detailIsSentence ? ` (${detail})` : ''}`;
    } else if (detailIsSentence) {
      desc = detail;
    } else {
      desc = `${remaining.toFixed(0)}% remaining${resetSuffix}.${detail ? ` (${detail})` : ''}`;
    }
    return (
      <View key={win?.id || win?.label} style={styles.usageRow}>
        <View style={styles.usageRowLabel}>
          <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{win?.label || win?.id || 'Usage Limit'}</Text>
          <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>{desc}</Text>
        </View>
        {renderCircularChart(displayPercent, theme.statusGreen)}
      </View>
    );
  };

  const renderProviderBalanceRow = (balance: any, index: number) => {
    const breakdown: string[] = [];
    if (Number.isFinite(Number(balance?.granted))) breakdown.push(`granted ${Number(balance.granted).toFixed(2)}`);
    if (Number.isFinite(Number(balance?.toppedUp))) breakdown.push(`topped up ${Number(balance.toppedUp).toFixed(2)}`);
    return (
      <View key={`balance-${index}`} style={styles.usageRow}>
        <View style={styles.usageRowLabel}>
          <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{`Balance (${balance?.currency || 'credits'})`}</Text>
          <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>{breakdown.join(' · ') || 'Prepaid balance reported by the provider.'}</Text>
        </View>
        <Text style={[styles.usageRowPercent, { color: theme.textPrimary }]}>{formatUsageBalance(balance)}</Text>
      </View>
    );
  };

  // Rendered when the server reports per-provider live usage (`providers`).
  const renderProviderUsagePanel = () => {
    const providers = usageLimitData?.providers || {};
    const modelProviderId = getUsageProviderIdForModel(selectedModel);
    const primaryId: UsageProviderId = pinnedUsageProvider || modelProviderId;
    const primary = providers[primaryId] || {
      id: primaryId,
      name: USAGE_PROVIDER_NAMES[primaryId],
      status: primaryId === 'local' ? 'local' : 'unavailable',
      available: false,
      windows: [],
      balances: [],
      description: primaryId === 'local' ? 'Runs on your inference server; no cloud account quota.' : 'The KookAI server did not report this provider.',
    };
    const account = primary.account || {};
    const badge = primaryId === 'local' ? 'Local' : primary.available
      ? (account.plan || account.label || account.email || USAGE_STATUS_LABELS[primary.status] || 'Live')
      : (USAGE_STATUS_LABELS[primary.status] || 'Unavailable');
    const noteParts: string[] = [];
    if (account.email) {
      noteParts.push(`Signed in as ${account.email}${account.organization ? ` · ${account.organization}` : ''}`);
    } else if (account.label && primary.available) {
      noteParts.push(account.label);
    }
    if (primary.available && primary.description) noteParts.push(primary.description);
    return (
      <>
        <View style={styles.usageSection}>
          <TouchableOpacity activeOpacity={pinnedUsageProvider ? 0.6 : 1} onPress={() => { if (pinnedUsageProvider) setPinnedUsageProvider(null); }}>
            <Text style={[styles.usageSectionTitle, { color: theme.accent }]}>
              {`${primary.name || USAGE_PROVIDER_NAMES[primaryId]}${primaryId !== modelProviderId ? ' (pinned)' : ''} · ${badge}`}
            </Text>
          </TouchableOpacity>
          {noteParts.length > 0 ? (
            <Text style={[styles.usageRowDesc, styles.usageSectionNote, { color: theme.textMuted }]}>{noteParts.join(' — ')}</Text>
          ) : null}
          {primary.available ? (
            <>
              {(primary.windows || []).map((win: any) => renderProviderWindowRow(win))}
              {(primary.balances || []).map((balance: any, index: number) => renderProviderBalanceRow(balance, index))}
            </>
          ) : (
            <View style={styles.usageRow}>
              <View style={styles.usageRowLabel}>
                <Text style={[styles.usageRowName, { color: theme.textPrimary }]}>{USAGE_STATUS_LABELS[primary.status] || 'Unavailable'}</Text>
                <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]}>{primary.description || ''}</Text>
                {primary.signInHint ? (
                  <Text style={[styles.usageRowDesc, { color: theme.textMuted }]}>{primary.signInHint}</Text>
                ) : null}
              </View>
              <Text style={{ color: theme.textSecondary }}>—</Text>
            </View>
          )}
        </View>
        <View style={styles.usageSection}>
          <Text style={[styles.usageSectionTitle, { color: theme.textSecondary }]}>Other providers</Text>
          {USAGE_PROVIDER_ORDER.filter((id) => id !== primaryId).map((id) => {
            const provider = providers[id];
            const status: string = provider?.status || 'unavailable';
            return (
              <TouchableOpacity key={id} style={[styles.usageOtherRow, { borderColor: theme.borderColor }]} onPress={() => setPinnedUsageProvider(id)}>
                <View style={styles.usageOtherHeader}>
                  <Text style={[styles.usageOtherName, { color: theme.textPrimary }]} numberOfLines={1}>{provider?.name || USAGE_PROVIDER_NAMES[id]}</Text>
                  <View style={[styles.usageOtherPill, { backgroundColor: theme.bgSecondary }]}>
                    <Text style={[styles.usageOtherPillText, { color: status === 'ok' ? theme.statusGreen : theme.textSecondary }]}>{USAGE_STATUS_LABELS[status] || status}</Text>
                  </View>
                </View>
                <Text style={[styles.usageRowDesc, { color: theme.textSecondary }]} numberOfLines={2}>{summarizeUsageProvider(provider, usageMode)}</Text>
              </TouchableOpacity>
            );
          })}
          {usageLimitData?.generatedAt ? (
            <Text style={[styles.usageRowDesc, styles.usageSectionNote, { color: theme.textMuted }]}>{`Updated ${new Date(usageLimitData.generatedAt).toLocaleTimeString()}`}</Text>
          ) : null}
        </View>
      </>
    );
  };

  const openUsageModal = () => {
    setIsUsageModalOpen(true);
    void loadHarnessProfiles();
    fetchUsageLimits(undefined, true);
  };

  const closeUsageModal = () => {
    usageLimitControllerRef.current?.abort();
    usageLimitControllerRef.current = null;
    setLoadingUsage(false);
    setIsUsageModalOpen(false);
  };

  // Group conversations by project, including any in-flight conversations not yet persisted
  const knownConversationIds = new Set(conversations.map((c) => c.id));
  const liveRunningConversations: Conversation[] = runningTasks
    .filter((rt) => rt.conversationId && !knownConversationIds.has(rt.conversationId))
    .map((rt) => ({
      id: rt.conversationId,
      title: (rt.message || 'Running task...').slice(0, 40),
      project: rt.workspace || 'agy',
      provider: rt.provider || 'agy',
    }));
  const mergedSidebarConversations = [...liveRunningConversations, ...conversations];
  const groupedConversations = mergedSidebarConversations.reduce((acc, convo) => {
    const proj = convo.project || 'Other';
    if (!acc[proj]) acc[proj] = [];
    acc[proj].push(convo);
    return acc;
  }, {} as { [key: string]: Conversation[] });
  const activeConversation = mergedSidebarConversations.find((convo) => convo.id === activeConvoId);
  const headerConversationTitle = activeConversation?.title || "Untitled Conversation";
  const activeQueuedPrompts = queuedPrompts.filter((item) => item.conversationId === activeConvoId);
  const isPromptDisabled = isInitializingChat;

  const renderMessageContent = (content: string, role: 'user' | 'assistant') => {
    // Generated media can arrive as either image-style Markdown
    // (`![Generated video](...)`) or a regular link (`[Open video](...)`).
    // Treat regular links as media only when their destination has a known
    // media extension, so ordinary web links remain in the message body.
    const markdownLinkRegex = /(!?)\[[^\]]*\]\((<[^>\r\n]+>|[^)\s]+)\)/g;
    const allMatches = [...content.matchAll(markdownLinkRegex)].filter((match) => {
      const destination = match[2].trim().replace(/^<|>$/g, '');
      return match[1] === '!' || getMediaType(destination) !== 'document';
    });

    const getCanonicalKey = (dest: string) => {
      let d = dest.trim().replace(/^<|>$/g, '');
      if (d.startsWith('file:///')) d = d.slice('file://'.length);
      else if (d.startsWith('file://')) d = d.slice('file://'.length);
      if (d.includes('/api/media')) {
        const pathMatch = d.match(/[?&]path=([^&]+)/);
        if (pathMatch?.[1]) {
          try {
            return decodeURIComponent(pathMatch[1]);
          } catch {
            return pathMatch[1];
          }
        }
      }
      try {
        return decodeURIComponent(d);
      } catch {
        return d;
      }
    };

    const embedKeys = new Set(
      allMatches
        .filter((m) => m[1] === '!')
        .map((m) => getCanonicalKey(m[2]))
    );

    const seenCanonicalKeys = new Set<string>();
    const matches: RegExpExecArray[] = [];

    for (const match of allMatches) {
      const isEmbed = match[1] === '!';
      const canonicalKey = getCanonicalKey(match[2]);

      // If this is a regular link without '!', but an explicit embed already exists for this media,
      // treat it as a companion link rather than a duplicate media player.
      if (!isEmbed && embedKeys.has(canonicalKey)) {
        continue;
      }

      // If we've already included a player for this canonical media in the same message, skip duplicates
      if (seenCanonicalKeys.has(canonicalKey)) {
        continue;
      }

      seenCanonicalKeys.add(canonicalKey);
      matches.push(match);
    }

    const mediaMarkdown = new Set(allMatches.map((match) => match[0]));

    // Remove rendered media tags from the text body. Also hide a companion
    // Markdown link to the same host-side image/video so an unresolved
    // filesystem path or redundant link is never shown in the chat text.
    const localMediaLinkRegex = /\[[^\]]+\]\((?:<(?:file:\/\/|\/)[^>]+>|(?:file:\/\/|\/)[^)\s]+)\)/g;
    const cleanText = content
      .replace(markdownLinkRegex, (match) => mediaMarkdown.has(match) ? '' : match)
      .replace(localMediaLinkRegex, '')
      .replace(/^\s*[-*]\s*\*\*[^*]+\*\*:\s*$/gm, '')
      .replace(/\n{3,}/g, '\n\n')
      .trim();

    const renderTextContent = (text: string) => {
      const segments = parseMessageSegments(text);
      return segments.map((segment, idx) => {
        if (segment.type === 'details') {
          return (
            <CollapsibleDetailsCard
              key={idx}
              summary={segment.summary || 'Details'}
              body={segment.body || ''}
              theme={theme}
              fontSize={selectedFontSize}
            />
          );
        } else {
          return segment.text?.trim() ? (
            <Text
              key={idx}
              style={
                role === 'user'
                  ? [styles.userText, { fontSize: selectedFontSize, lineHeight: selectedFontSize * 1.4 }]
                  : [styles.assistantText, { color: theme.textPrimary, fontSize: selectedFontSize, lineHeight: selectedFontSize * 1.4 }]
              }
            >
              {segment.text}
            </Text>
          ) : null;
        }
      });
    };

    if (matches.length === 0) {
      return (
        <View style={{ gap: 8 }}>
          {renderTextContent(content)}
        </View>
      );
    }

    return (
      <View style={{ gap: 8 }}>
        {matches.map((match, idx) => {
          const relativeUrl = match[2];
          const normalizedUrl = relativeUrl.trim().startsWith('<') && relativeUrl.trim().endsWith('>')
            ? relativeUrl.trim().slice(1, -1).trim()
            : relativeUrl.trim();
          const isLocal = normalizedUrl.startsWith('content://') || normalizedUrl.startsWith('ph://');
          let absoluteUrl = resolveMediaUrl(normalizedUrl, hostBaseUrl);
          if (normalizedUrl.startsWith('http://') || normalizedUrl.startsWith('https://') || isLocal) {
            absoluteUrl = normalizedUrl;
          } else if (!absoluteUrl.startsWith('http://') && !absoluteUrl.startsWith('https://') && !absoluteUrl.startsWith('file://')) {
            absoluteUrl = `${hostBaseUrl}${absoluteUrl.startsWith('/') ? '' : '/'}${absoluteUrl}`;
          }

          if (absoluteUrl.includes('/api/media') && authToken && !absoluteUrl.includes('token=')) {
            const separator = absoluteUrl.includes('?') ? '&' : '?';
            absoluteUrl = `${absoluteUrl}${separator}token=${encodeURIComponent(authToken)}`;
          }

          const mediaType = getMediaType(absoluteUrl);

          if (mediaType === 'image') {
            return (
              <Image
                key={idx}
                source={{
                  uri: absoluteUrl,
                  headers: (absoluteUrl.startsWith('http') && authToken) ? {
                    Authorization: `Bearer ${authToken}`
                  } : undefined
                }}
                style={styles.chatImage}
                resizeMode="cover"
              />
            );
          } else if (mediaType === 'video') {
            return (
              <VideoPlayerView key={idx} url={absoluteUrl} authToken={authToken || undefined} />
            );
          } else if (mediaType === 'audio') {
            const rawLabel = match[0].match(/^!?\[([^\]]*)\]/)?.[1]?.trim();
            return (
              <AudioPlayerView
                key={idx}
                url={absoluteUrl}
                authToken={authToken || undefined}
                label={rawLabel}
                theme={theme}
              />
            );
          } else {
            const filename = absoluteUrl.split('/').pop()?.split('?')[0] || 'attachment';
            const cleanName = filename.replace('media__', '');
            return (
              <DocumentAttachmentView key={idx} url={absoluteUrl} filename={cleanName} theme={theme} />
            );
          }
        })}
        {cleanText ? renderTextContent(cleanText) : null}
      </View>
    );
  };

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: theme.bgSecondary }]} edges={['top', 'left', 'right']}>
      <StatusBar barStyle={isDark ? 'light-content' : 'dark-content'} backgroundColor={theme.bgPrimary} />

      {/* Sidebar Backdrop Overlay */}
      {isSidebarOpen && (
        <Animated.View style={[styles.sidebarBackdrop, { opacity: backdropOpacity }]}>
          <TouchableOpacity
            style={styles.sidebarBackdropTouchable}
            activeOpacity={1}
            onPress={toggleSidebar}
          />
        </Animated.View>
      )}

      {/* Slide-in Left Sidebar */}
      <Animated.View style={[styles.sidebar, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor, opacity: sidebarOpacity, transform: [{ translateX: sidebarAnim }] }]}>
        <View style={[styles.sidebarHeader, { borderBottomColor: theme.borderColor }]}>
<Text style={[styles.sidebarLogo, { color: theme.accent }]}>{'\u25B2'} KookAI</Text>
          <TouchableOpacity style={styles.closeSidebarBtn} onPress={toggleSidebar}>
            <Text style={{ color: theme.textSecondary, fontSize: 20 }}>✕</Text>
          </TouchableOpacity>
        </View>

        <TouchableOpacity style={[styles.newChatBtn, { backgroundColor: theme.accent }]} onPress={() => { startNewChat(); toggleSidebar(); }}>
          <Text style={styles.newChatBtnText}>+ New Conversation</Text>
        </TouchableOpacity>

        <ScrollView style={styles.sidebarScroll} contentContainerStyle={styles.sidebarContent}>
          {loadingConvList ? (
            <ActivityIndicator size="small" color={theme.accent} style={{ marginTop: 20 }} />
          ) : Object.keys(groupedConversations).length === 0 ? (
            <Text style={[styles.emptyConvoText, { color: theme.textMuted }]}>No conversations found</Text>
          ) : (
            Object.keys(groupedConversations).map((projName) => (
              <View key={projName} style={styles.projectGroup}>
                <Text style={[styles.projectHeader, { color: theme.textSecondary }]}>{projName.toUpperCase()}</Text>
                <View style={styles.projectItems}>
                  {(() => {
                    const allItems = groupedConversations[projName];
                    const displayedItems = expandedProjects[projName] ? allItems : allItems.slice(0, 5);
                    const hasMore = allItems.length > 5;
                    return (
                      <>
                        {displayedItems.map((convo) => (
                          <TouchableOpacity
                            key={convo.id}
                            style={[
                              styles.sidebarConvoItem,
                              activeConvoId === convo.id && { backgroundColor: theme.bgActive }
                            ]}
                            onPress={() => {
                              selectConversation(convo.id, convo.project);
                              toggleSidebar();
                            }}
                          >
                            <Text
                              style={[
                                styles.sidebarConvoText,
                                { color: activeConvoId === convo.id ? theme.textPrimary : theme.textSecondary },
                                activeConvoId === convo.id && { fontWeight: '700' }
                              ]}
                              numberOfLines={1}
                            >
                              💬 {convo.title || "Untitled Conversation"}
                            </Text>
                          </TouchableOpacity>
                        ))}
                        {hasMore && !expandedProjects[projName] && (
                          <TouchableOpacity
                            style={styles.seeAllBtn}
                            onPress={() => setExpandedProjects(prev => ({ ...prev, [projName]: true }))}
                          >
                            <Text style={[styles.seeAllText, { color: theme.accent }]}>See all ({allItems.length - 5} more)</Text>
                          </TouchableOpacity>
                        )}
                        {hasMore && expandedProjects[projName] && (
                          <TouchableOpacity
                            style={styles.seeAllBtn}
                            onPress={() => setExpandedProjects(prev => ({ ...prev, [projName]: false }))}
                          >
                            <Text style={[styles.seeAllText, { color: theme.accent }]}>Show less</Text>
                          </TouchableOpacity>
                        )}
                      </>
                    );
                  })()}
                </View>
              </View>
            ))
          )}
        </ScrollView>

        {/* Bottom actions inside sidebar */}
        <View style={[styles.sidebarFooter, { borderTopColor: theme.borderColor }]}>
          <TouchableOpacity style={[styles.sidebarSettingsBtn, { borderColor: theme.borderColor }]} onPress={openSettingsModal}>
            <Text style={[styles.sidebarSettingsIcon, { color: theme.textSecondary }]}>⚙</Text>
            <Text style={[styles.sidebarSettingsText, { color: theme.textPrimary }]}>Settings</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.sidebarDisconnectBtn} onPress={handleDisconnect}>
            <Text style={styles.sidebarDisconnectText}>Disconnect</Text>
          </TouchableOpacity>
        </View>
      </Animated.View>

      {/* Main Chat Area */}
      <View style={[styles.header, { backgroundColor: theme.bgPrimary, borderBottomWidth: 1, borderBottomColor: theme.borderColor }]}>
        <View style={styles.headerLeft}>
          <TouchableOpacity style={styles.menuBtn} onPress={toggleSidebar}>
            <Text style={{ color: theme.textPrimary, fontSize: 24 }}>☰</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.serverHeaderSelector}
            onPress={() => {
              void refreshServerList();
              void loadProjects({ forceRefresh: !isConnected });
              setIsServerSwitcherOpen(true);
            }}
            activeOpacity={0.7}
          >
            <View style={[
              styles.headerStatusDot,
              {
                backgroundColor: activeServer?.connectionState === 'local'
                  ? theme.statusGreen
                  : activeServer?.connectionState === 'wan'
                    ? theme.statusYellow
                    : theme.statusRed
              }
            ]} />
            <View style={styles.headerTitleTextGroup}>
              <Text style={[styles.headerServerTitle, { color: theme.textPrimary }]} numberOfLines={1}>
                {activeServer?.name || 'Primary Server'}
              </Text>
              <Text style={[styles.headerWorkspaceSub, { color: theme.textSecondary }]} numberOfLines={1}>
                {isMultiProjectMode && selectedBatchProjects.length > 1
                  ? `${selectedBatchProjects.length} Projects Selected`
                  : (selectedProject || (isConnected ? 'No project' : 'Offline'))}
              </Text>
            </View>
            <Text style={[styles.headerChevron, { color: theme.textSecondary }]}>▼</Text>
          </TouchableOpacity>
        </View>

        <TouchableOpacity style={styles.themeToggleBtn} onPress={toggleThemeMode}>
          <Text style={{ fontSize: 20 }}>{selectedThemeMode === 'light' ? '🌙' : '☀️'}</Text>
        </TouchableOpacity>
      </View>

      {runningTasks.length > 0 && (
        <View style={{ borderBottomWidth: 1, borderBottomColor: theme.borderColor, backgroundColor: theme.bgPrimary, paddingVertical: 6 }}>
          <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={{ paddingHorizontal: 12, gap: 8, alignItems: 'center' }}>
            <Text style={{ fontSize: 11, fontWeight: '700', color: theme.textSecondary }}>
              Running ({runningTasks.length}):
            </Text>
            {runningTasks.map((rt) => {
              const isCurrent = activeConvoId === rt.conversationId || activeConvoId === rt.originalConversationId;
              return (
                <View
                  key={rt.taskId}
                  style={{
                    flexDirection: 'row',
                    alignItems: 'center',
                    gap: 6,
                    paddingHorizontal: 10,
                    paddingVertical: 4,
                    borderRadius: 999,
                    borderWidth: 1,
                    borderColor: isCurrent ? theme.accent : theme.borderColor,
                    backgroundColor: isCurrent ? (isDark ? 'rgba(59, 130, 246, 0.16)' : 'rgba(37, 99, 235, 0.08)') : theme.bgSecondary,
                  }}
                >
                  <TouchableOpacity
                    style={{ flexDirection: 'row', alignItems: 'center', gap: 5 }}
                    onPress={() => {
                      setIsMultiProjectMode(false);
                      selectConversation(rt.conversationId || rt.originalConversationId, rt.workspace);
                    }}
                  >
                    <ActivityIndicator size="small" color={theme.accent} style={{ transform: [{ scale: 0.65 }] }} />
                    <Text style={{ fontSize: 11, fontWeight: '600', color: theme.textPrimary }} numberOfLines={1}>
                      {rt.workspace}
                    </Text>
                  </TouchableOpacity>
                  <TouchableOpacity
                    hitSlop={{ top: 6, bottom: 6, left: 6, right: 6 }}
                    onPress={() => handleCancelTaskById(rt.taskId)}
                  >
                    <Text style={{ fontSize: 12, fontWeight: '700', color: theme.statusRed }}>✕</Text>
                  </TouchableOpacity>
                </View>
              );
            })}
          </ScrollView>
        </View>
      )}

      <KeyboardAvoidingView
        style={styles.chatArea}
        enabled={Platform.OS === 'ios'}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        keyboardVerticalOffset={Platform.OS === 'ios' ? 90 : 0}
      >
        <Animated.View style={{ opacity: chatFadeAnim, transform: [{ translateY: chatTranslateY }], flex: 1 }}>
          <ScrollView
            ref={scrollViewRef}
            style={styles.messageScroll}
            contentContainerStyle={styles.messageContent}
            onContentSizeChange={() => {
              if (pendingConversationScrollRef.current) {
                pendingConversationScrollRef.current = false;
                scrollMessagesToBottom(false);
              }
            }}
          >
          {isInitializingChat ? (
            <View style={styles.initializingView}>
              <ActivityIndicator size="small" color={theme.accent} />
              <Text style={[styles.initializingTitle, { color: theme.textPrimary }]}>Preparing workspace</Text>
              <Text style={[styles.initializingSubtitle, { color: theme.textSecondary }]}>Loading your latest conversation...</Text>
            </View>
          ) : messages.length === 0 && activeQueuedPrompts.length === 0 ? (
            <View style={styles.emptyView}>
              <Text style={[styles.emptyTitle, { color: theme.textPrimary }]}>What should we build today?</Text>
              <Text style={[styles.emptySubtitle, { color: theme.textSecondary }]}>Interact with your desktop files, run workspace tasks, or audit goals directly from your mobile device.</Text>
            </View>
          ) : (
            messages.map((msg, index) => {
              const question = msg.role === 'assistant' ? parseQuestionPayload(msg.content) : null;

              if (question) {
                return (
                  <QuestionCard
                    key={index}
                    question={question}
                    disabled={loading || Boolean(msg.disabled) || index !== messages.length - 1}
                    theme={theme}
                    isDark={isDark}
                    onSubmit={(answer) => handleQuestionResponse(index, answer)}
                  />
                );
              }

              const formattedMetrics =
                msg.role === 'assistant' ? formatResponseMetrics(msg.metrics) : null;

              return (
                <TouchableOpacity
                  key={index}
                  activeOpacity={0.9}
                  onLongPress={() => handleCopyMessage(msg.content)}
                  delayLongPress={400}
                  style={[
                    styles.messageBubble,
                    msg.role === 'user'
                      ? [styles.userBubble, { backgroundColor: theme.accent }]
                      : [styles.assistantBubble, { backgroundColor: theme.bgActive, borderColor: theme.borderColor }]
                  ]}
                >
                  {renderMessageContent(msg.content, msg.role)}
                  {formattedMetrics ? (
                    <View
                      style={[
                        styles.responseMetricsFooter,
                        {
                          borderColor: theme.borderColor,
                          backgroundColor: isDark ? 'rgba(15, 17, 21, 0.55)' : 'rgba(255, 255, 255, 0.72)',
                        },
                      ]}
                    >
                      <Text style={[styles.responseMetricsSpeedText, { color: theme.textPrimary }]}>
                        {formattedMetrics.speedText}
                      </Text>
                      <Text style={[styles.responseMetricsDetailText, { color: theme.textSecondary }]}>
                        · {formattedMetrics.detailText}
                      </Text>
                    </View>
                  ) : null}
                </TouchableOpacity>
              );
            })
          )}
          {loading && !isInitializingChat && (
            taskProgressEvents.length === 0 ? (
              <View 
                style={[
                  styles.messageBubble, 
                  styles.assistantBubble, 
                  { 
                    backgroundColor: theme.bgActive, 
                    borderColor: theme.borderColor,
                    flexDirection: 'row',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    alignSelf: 'flex-start',
                    marginVertical: 4,
                    minWidth: 160
                  }
                ]}
              >
                <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
                  <ActivityIndicator size="small" color={theme.accent} />
                  <Text style={[styles.assistantText, { color: theme.textSecondary, fontSize: selectedFontSize }]}>
                    Thinking...
                  </Text>
                </View>
                <TouchableOpacity
                  onPress={handleCancelPrompt}
                  hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
                  style={{
                    backgroundColor: 'rgba(234, 67, 53, 0.15)',
                    paddingHorizontal: 8,
                    paddingVertical: 3,
                    borderRadius: 10,
                    marginLeft: 12
                  }}
                >
                  <Text style={{ color: theme.statusRed || '#ea4335', fontSize: 11, fontWeight: '700' }}>⏹ Stop</Text>
                </TouchableOpacity>
              </View>
            ) : (
              <View 
                style={[
                  styles.messageBubble, 
                  styles.assistantBubble, 
                  { 
                    backgroundColor: theme.bgActive, 
                    borderColor: theme.borderColor,
                    alignSelf: 'flex-start',
                    marginVertical: 4,
                    width: '85%'
                  }
                ]}
              >
                <View style={{ gap: 8 }}>
                  <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                      <ActivityIndicator size="small" color={theme.accent} />
                      <Text style={[styles.runningTaskTitle, { color: theme.textPrimary, fontSize: selectedFontSize, fontWeight: '700' }]}>
                        Running task...
                      </Text>
                    </View>
                    <TouchableOpacity
                      onPress={handleCancelPrompt}
                      hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
                      style={{
                        backgroundColor: 'rgba(234, 67, 53, 0.15)',
                        paddingHorizontal: 8,
                        paddingVertical: 3,
                        borderRadius: 10,
                      }}
                    >
                      <Text style={{ color: theme.statusRed || '#ea4335', fontSize: 11, fontWeight: '700' }}>⏹ Stop</Text>
                    </TouchableOpacity>
                  </View>
                  <View style={{ gap: 6, marginTop: 4 }}>
                    {taskProgressEvents.slice(-8).map((event, idx) => {
                      const { icon, cleanMessage } = getEventIconAndCleanMessage(event.message);
                      return (
                        <Text 
                          key={event.seq !== undefined && event.seq !== null ? event.seq : idx}
                          style={[
                            styles.progressLogLine, 
                            { 
                              color: event.type === 'error' ? theme.statusRed : theme.textSecondary, 
                              fontSize: Math.max(11, selectedFontSize - 1),
                              lineHeight: Math.max(11, selectedFontSize - 1) * 1.4
                            }
                          ]}
                          numberOfLines={2}
                        >
                          • {icon} {cleanMessage}
                        </Text>
                      );
                    })}
                  </View>
                </View>
              </View>
            )
          )}
          {activeQueuedPrompts.map((item, index) => (
            <View
              key={item.id}
              style={[
                styles.queuedPromptBubble,
                {
                  backgroundColor: isDark ? 'rgba(59, 130, 246, 0.1)' : 'rgba(37, 99, 235, 0.06)',
                  borderColor: isDark ? 'rgba(59, 130, 246, 0.35)' : 'rgba(37, 99, 235, 0.22)',
                },
              ]}
            >
              <View style={styles.queuedPromptHeader}>
                <Text style={[styles.queuedPromptStatus, { color: theme.accent }]}>
                  Queued #{index + 1}
                </Text>
                <TouchableOpacity
                  style={styles.queuedPromptCancelBtn}
                  onPress={() => cancelQueuedPrompt(item.id)}
                >
                  <Text style={[styles.queuedPromptCancelText, { color: theme.statusRed }]}>Cancel</Text>
                </TouchableOpacity>
              </View>
              <Text style={[styles.queuedPromptText, { color: theme.textPrimary }]}>{item.content}</Text>
              <Text style={[styles.queuedPromptMeta, { color: theme.textMuted }]} numberOfLines={1}>
                {item.model}
                {item.provider === 'codex' ? ` · ${item.effort} · ${item.speed}` : ''}
                {item.provider === 'claude' ? ` · ${item.effort} · Thinking ${item.thinking ? 'On' : 'Off'}` : ''}
                {item.provider === 'kimi' ? ' · Thinking On' : ''}
                {item.provider === 'xai'
                  ? `${getModelOption(item.model)?.supportsClaudeEffort ? ` · ${item.effort}` : ''} · Grok`
                  : ''}
                {item.provider === 'muse'
                  ? `${getModelOption(item.model)?.supportsClaudeEffort ? ` · ${item.effort}` : ''} · Muse`
                  : ''}
                {` · ${item.target}`}
              </Text>
            </View>
          ))}
          </ScrollView>
        </Animated.View>

        {/* Web-matching Input Bar Area */}
        <View style={[styles.promptSection, { backgroundColor: theme.bgSecondary, paddingBottom: promptBottomPadding, marginBottom: promptKeyboardOffset }]}>
          {slashSuggestions.length > 0 && (
            <View style={[styles.autocompletePopup, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
              {slashSuggestions.map((item, index) => (
                <TouchableOpacity
                  key={item.name}
                  activeOpacity={0.85}
                  style={[
                    styles.autocompleteItem,
                    index === 0 && { backgroundColor: isDark ? 'rgba(255, 255, 255, 0.07)' : 'rgba(0, 0, 0, 0.04)' },
                  ]}
                  onPress={() => selectPromptSuggestion(item)}
                >
                  <View style={styles.autocompleteItemLeft}>
                    <Text style={[styles.autocompleteSymbol, { color: theme.accent }]}>{item.name.charAt(0)}</Text>
                    <Text style={[styles.autocompleteText, { color: theme.textPrimary }]}>{item.name.slice(1)}</Text>
                    <Text style={[styles.autocompleteDesc, { color: theme.textMuted }]} numberOfLines={1}>— {item.desc}</Text>
                  </View>
                  <Text style={[styles.autocompleteItemRight, { color: theme.textMuted }]}>{item.type}</Text>
                </TouchableOpacity>
              ))}
            </View>
          )}
          <View style={[styles.promptInputCard, isPromptDisabled && styles.promptInputCardDisabled, { backgroundColor: theme.bgInput, borderColor: theme.borderColor }]}>
            {isRecordingAudio ? (
              <View style={styles.recordingPanel}>
                <View style={styles.recordingIndicatorContainer}>
                  <View style={styles.recordingDot} />
                  <Text style={[styles.recordingText, { color: theme.textPrimary }]}>Recording Voice Note...</Text>
                </View>
                <TouchableOpacity style={[styles.stopRecordBtn, { backgroundColor: '#ef4444' }]} onPress={stopAudioRecording}>
                  <Text style={styles.stopRecordBtnText}>Stop & Attach</Text>
                </TouchableOpacity>
              </View>
            ) : (
              <>
                {localAttachments.length > 0 && (
                  <View>
                    <View style={styles.attachmentCountRow}>
                      <View style={[styles.attachmentCountBadge, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
                        <Text style={[styles.attachmentCountText, { color: theme.textSecondary }]}>
                          {`${localAttachments.length}/${MAX_PROMPT_ATTACHMENTS} attached`}
                        </Text>
                      </View>
                    </View>
                    <ScrollView
                      horizontal
                      showsHorizontalScrollIndicator={false}
                      contentContainerStyle={styles.attachmentPreviewContainer}
                    >
                      {localAttachments.map((item) => (
                        <View key={item.id} style={styles.attachmentThumbnailWrapper}>
                          {item.type === 'image' || item.type === 'video' ? (
                            <Image source={{ uri: item.uri }} style={styles.attachmentThumbnail} />
                          ) : (
                            <View style={[styles.attachmentDocumentIcon, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
                              <Text style={{ fontSize: 24 }}>{item.type === 'audio' ? '🎤' : '📄'}</Text>
                              <Text style={[styles.attachmentDocumentText, { color: theme.textSecondary }]} numberOfLines={1}>
                                {item.name}
                              </Text>
                            </View>
                          )}
                          <TouchableOpacity
                            style={styles.attachmentDeleteBtn}
                            activeOpacity={0.7}
                            onPress={() => removeLocalAttachment(item.id)}
                          >
                            <Text style={styles.attachmentDeleteText}>×</Text>
                          </TouchableOpacity>
                        </View>
                      ))}
                      {localAttachments.length < MAX_PROMPT_ATTACHMENTS && !uploadingMedia && !isPromptDisabled && (
                        <TouchableOpacity
                          style={[styles.attachmentAddMoreBtn, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}
                          activeOpacity={0.75}
                          onPress={handleGalleryPick}
                        >
                          <Text style={[styles.attachmentAddMoreText, { color: theme.textSecondary }]}>＋</Text>
                        </TouchableOpacity>
                      )}
                    </ScrollView>
                  </View>
                )}
                <TextInput
                  ref={promptInputRef}
                  style={[styles.promptInputText, { color: theme.textPrimary, fontSize: selectedFontSize, lineHeight: selectedFontSize * 1.4 }]}
                  editable={!isPromptDisabled}
                  placeholder={isPromptDisabled ? "Preparing workspace..." : "Ask anything, @ to mention, / for actions"}
                  placeholderTextColor={theme.textMuted}
                  value={inputText}
                  selection={inputSelection}
                  onChangeText={setInputText}
                  onSelectionChange={(event) => {
                    inputSelectionRef.current = event.nativeEvent.selection;
                    setInputSelection(event.nativeEvent.selection);
                  }}
                  multiline
                />

                {/* Tools Row inside prompt card */}
                <View style={styles.promptToolRow}>
                  <View style={styles.toolRowLeftContainer}>
                    <ScrollView
                      horizontal
                      showsHorizontalScrollIndicator={false}
                      keyboardShouldPersistTaps="handled"
                      contentContainerStyle={styles.toolRowLeftScroll}
                    >
                      <TouchableOpacity
                        style={[styles.toolBtn, { backgroundColor: isPlusModalOpen ? theme.accent : theme.bgSecondary }]}
                        onPress={() => setIsPlusModalOpen(true)}
                        disabled={uploadingMedia || isPromptDisabled}
                      >
                        {uploadingMedia ? (
                          <ActivityIndicator size="small" color={theme.textSecondary} />
                        ) : (
                          <Text style={{ color: isPlusModalOpen ? '#ffffff' : theme.textSecondary, fontSize: 16 }}>＋</Text>
                        )}
                      </TouchableOpacity>

                      {/* Model Selector Dropdown */}
                      <TouchableOpacity
                        style={[styles.modelPickerBtn, { backgroundColor: theme.bgSecondary }]}
                        onPress={() => {
                          setIsModelModalOpen(true);
                          refreshModelCatalog();
                        }}
                        disabled={isPromptDisabled}
                      >
                        <Text style={[styles.modelPickerText, { color: theme.textPrimary }]} numberOfLines={1} ellipsizeMode="tail">
                          {isCodexModel(selectedModel)
                            ? `${getModelLabel(selectedModel)} ${selectedCodexEffort}`
                            : getModelLabel(selectedModel)}
                        </Text>
                        <Text style={{ color: theme.textSecondary, fontSize: 10, marginLeft: 4 }}>▼</Text>
                      </TouchableOpacity>

                      {/* Multi-Tenant Harness Profile Selector Dropdown */}
                      {harnessProfiles.length > 0 && (
                        <TouchableOpacity
                          style={[styles.modelPickerBtn, { backgroundColor: theme.bgSecondary }]}
                          onPress={() => {
                            loadHarnessProfiles();
                            setIsProfileModalOpen(true);
                          }}
                          disabled={isPromptDisabled}
                        >
                          <Text style={[styles.modelPickerText, { color: theme.textPrimary }]} numberOfLines={1} ellipsizeMode="tail">
                            👤 {harnessProfiles.find(p => p.id === selectedProfileId)?.label || 'Profile'}
                          </Text>
                          <Text style={{ color: theme.textSecondary, fontSize: 10, marginLeft: 4 }}>▼</Text>
                        </TouchableOpacity>
                      )}
                    </ScrollView>
                  </View>

                  <View style={styles.toolRowRight}>
                    <TouchableOpacity
                      style={[
                        styles.toolBtn,
                        styles.voiceToolBtn,
                        { backgroundColor: isVoiceRecording ? theme.accent : theme.bgSecondary },
                      ]}
                      onPress={handleToggleVoiceInput}
                      disabled={isPromptDisabled}
                    >
                      {isVoiceRecording ? (
                        renderVoiceListeningIndicator()
                      ) : (
                        <Text style={{ color: theme.textSecondary, fontSize: 14 }}>🎤</Text>
                      )}
                    </TouchableOpacity>
                    <TouchableOpacity
                      style={[
                        styles.sendBtnRound,
                        { backgroundColor: theme.accent },
                        isPromptDisabled && styles.sendBtnDisabled
                      ]}
                      onPress={handleSend}
                      disabled={isPromptDisabled}
                      accessibilityRole="button"
                      accessibilityLabel="Send message"
                    >
                      <Text style={styles.sendIcon}>➤</Text>
                    </TouchableOpacity>
                  </View>
                </View>
                {(isCodexModel(selectedModel) || (
                  showsClaudeStyleControls(selectedModel)
                  && (
                    getModelOption(selectedModel)?.supportsClaudeEffort
                    || getModelOption(selectedModel)?.thinkingRequired
                    || getModelOption(selectedModel)?.supportsLocalThinking
                  )
                )) && (
                  <View style={styles.codexOptionsRow}>
                    {(isCodexModel(selectedModel) || getModelOption(selectedModel)?.supportsClaudeEffort) && (
                      <TouchableOpacity
                        style={[styles.codexOptionBtn, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}
                        onPress={() => setIsEffortModalOpen(true)}
                        disabled={isPromptDisabled}
                      >
                        <Text style={[styles.codexOptionLabel, { color: theme.textMuted }]}>Effort</Text>
                        <Text style={[styles.codexOptionValue, { color: theme.textPrimary }]}>
                          {usesClaudeStyleControls(selectedModel) ? selectedClaudeEffort : selectedCodexEffort}
                        </Text>
                      </TouchableOpacity>
                    )}
                    {isCodexModel(selectedModel) ? (
                      <TouchableOpacity
                        style={[styles.codexOptionBtn, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}
                        onPress={() => setIsSpeedModalOpen(true)}
                        disabled={isPromptDisabled}
                      >
                        <Text style={[styles.codexOptionLabel, { color: theme.textMuted }]}>Speed</Text>
                        <Text style={[styles.codexOptionValue, { color: theme.textPrimary }]}>{selectedCodexSpeed}</Text>
                      </TouchableOpacity>
                    ) : (
                      <View
                        style={[
                          styles.codexOptionBtn,
                          styles.claudeThinkingOption,
                          { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor },
                        ]}
                      >
                        <View>
                          <Text style={[styles.codexOptionLabel, { color: theme.textMuted }]}>Thinking</Text>
                          <Text style={[styles.codexOptionValue, { color: theme.textPrimary }]}>
                            {(getModelOption(selectedModel)?.provider === 'local'
                              ? selectedLocalThinking
                              : selectedClaudeThinking)
                              ? 'On'
                              : 'Off'}
                          </Text>
                        </View>
                        <Switch
                          value={getModelOption(selectedModel)?.provider === 'local'
                            ? selectedLocalThinking
                            : selectedClaudeThinking}
                          onValueChange={(val) => {
                            if (getModelOption(selectedModel)?.provider === 'local') {
                              setSelectedLocalThinking(val);
                              SecureStore.setItemAsync(PREFERENCE_KEYS.localThinking, String(val)).catch(() => {});
                            } else {
                              setSelectedClaudeThinking(val);
                              SecureStore.setItemAsync(PREFERENCE_KEYS.claudeThinking, String(val)).catch(() => {});
                            }
                          }}
                          disabled={isPromptDisabled || Boolean(getModelOption(selectedModel)?.thinkingRequired)}
                          trackColor={{ false: theme.borderColor, true: theme.accent }}
                          thumbColor="#ffffff"
                        />
                      </View>
                    )}
                  </View>
                )}
              </>
            )}
          </View>

          {/* Bottom Row under Prompt Card */}
          <View style={styles.promptBottomBar}>
            <View style={styles.bottomBarLeft}>
              {/* Target Selector Dropdown */}
              <TouchableOpacity
                style={styles.targetPickerBtn}
                onPress={() => setIsTargetModalOpen(true)}
                disabled={isPromptDisabled}
              >
                <Text style={{ marginRight: 4 }}>🖥</Text>
                <Text style={[styles.targetPickerText, { color: theme.textSecondary }]}>{selectedTarget}</Text>
                <Text style={{ color: theme.textSecondary, fontSize: 8, marginLeft: 4 }}>▼</Text>
              </TouchableOpacity>

              {/* Project Selector Dropdown */}
              <TouchableOpacity
                style={styles.projectPickerBtn}
                onPress={openProjectModal}
                disabled={isPromptDisabled}
              >
                <Text style={{ marginRight: 4, color: isMultiProjectMode && selectedBatchProjects.length > 1 ? theme.accent : theme.textSecondary }}>▣</Text>
                <Text
                  style={[
                    styles.projectPickerText,
                    { color: isMultiProjectMode && selectedBatchProjects.length > 1 ? theme.accent : theme.textSecondary },
                  ]}
                  numberOfLines={1}
                >
                  {isMultiProjectMode && selectedBatchProjects.length > 1
                    ? `${selectedBatchProjects.length} Projects`
                    : (selectedProject || (isConnected ? 'Select project' : 'Offline'))}
                </Text>
                <Text style={{ color: theme.textSecondary, fontSize: 8, marginLeft: 4 }}>▼</Text>
              </TouchableOpacity>
            </View>

            <View style={styles.bottomBarRight}>
              {/* Circular Usage Chart Button */}
              <TouchableOpacity style={styles.usageBtnCircleContainer} onPress={openUsageModal}>
                <Svg width={18} height={18} viewBox="0 0 18 18">
                  {/* Background Circle */}
                  <Circle
                    cx={9}
                    cy={9}
                    r={6.5}
                    stroke={isDark ? 'rgba(255, 255, 255, 0.15)' : 'rgba(0, 0, 0, 0.15)'}
                    strokeWidth={2}
                    fill="none"
                  />
                  {/* Progress Circle */}
                  <Circle
                    cx={9}
                    cy={9}
                    r={6.5}
                    stroke={connectionStatusColor}
                    strokeWidth={2}
                    fill="none"
                    strokeDasharray={2 * Math.PI * 6.5}
                    strokeDashoffset={2 * Math.PI * 6.5 - (getActiveUsagePercentage() / 100) * (2 * Math.PI * 6.5)}
                    strokeLinecap="round"
                    transform="rotate(-90 9 9)"
                  />
                </Svg>
              </TouchableOpacity>

              {/* Connection Status Dot */}
              <View style={[styles.statusDot, { backgroundColor: connectionStatusColor }]} />
            </View>
          </View>
        </View>
      </KeyboardAvoidingView>

      {/* -------------------- MODAL DIALOGS -------------------- */}

      {/* Add Context bottom-sheet overlay */}
      <Modal visible={isPlusModalOpen} transparent animationType="slide" onRequestClose={() => setIsPlusModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsPlusModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Add Context</Text>
              <TouchableOpacity onPress={() => setIsPlusModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <View style={styles.bottomSheetContent}>
              <TouchableOpacity style={styles.contextMenuItem} onPress={handleCameraCapture} disabled={uploadingMedia}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>📷</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Camera</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Take a photo or capture a video</Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={handleGalleryPick} disabled={uploadingMedia}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>🖼</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Gallery</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>
                    {(() => {
                      const remainingSlots = getRemainingAttachmentSlots(localAttachments.length);
                      return remainingSlots > 0
                        ? `Choose up to ${remainingSlots} images or videos (max ${MAX_PROMPT_ATTACHMENTS})`
                        : `Limit reached (${MAX_PROMPT_ATTACHMENTS}/${MAX_PROMPT_ATTACHMENTS})`;
                    })()}
                  </Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={handleDocumentPick} disabled={uploadingMedia}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>📄</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Document</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Attach a PDF, code, or other text file</Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={startAudioRecording} disabled={uploadingMedia}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>🎤</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Voice Note</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Record and attach audio message</Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={() => insertPromptText("@")}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>@</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Mentions</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Reference files from the workspace</Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={() => insertPromptText("/")}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>/</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Actions</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Insert a slash command</Text>
                </View>
              </TouchableOpacity>

              <TouchableOpacity style={styles.contextMenuItem} onPress={() => insertPromptText("/browser ")}>
                <Text style={[styles.contextMenuIcon, { color: theme.textSecondary }]}>◉</Text>
                <View style={styles.contextMenuTextBlock}>
                  <Text style={[styles.contextMenuTitle, { color: theme.textPrimary }]}>Browser context</Text>
                  <Text style={[styles.contextMenuDesc, { color: theme.textSecondary }]}>Start a browser command</Text>
                </View>
              </TouchableOpacity>
            </View>
          </View>
        </View>
      </Modal>

      {/* Profile Picker bottom-sheet overlay */}
      <Modal visible={isProfileModalOpen} transparent animationType="slide" onRequestClose={() => setIsProfileModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsProfileModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Select User Account Profile</Text>
              <TouchableOpacity onPress={() => setIsProfileModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <ScrollView style={styles.bottomSheetList}>
              <TouchableOpacity
                style={[styles.modalItem, selectedProfileId === null && { backgroundColor: theme.bgActive }]}
                onPress={() => {
                  setSelectedProfileId(null);
                  fetchUsageLimits(null);
                  setIsProfileModalOpen(false);
                  showToast('Switched to Default Host Account');
                }}
              >
                <View style={styles.modalItemLeft}>
                  <View style={[styles.badge, { backgroundColor: '#2196f3' }]}>
                    <Text style={[styles.badgeText, { color: '#ffffff' }]}>HOST</Text>
                  </View>
                  <View style={styles.modelInfo}>
                    <Text style={[styles.modelName, { color: theme.textPrimary }, selectedProfileId === null && { fontWeight: '700' }]}>Default Host Account</Text>
                    <Text style={[styles.modelDesc, { color: theme.textSecondary }]} numberOfLines={1}>
                      Primary server environment
                    </Text>
                  </View>
                </View>
                {selectedProfileId === null && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
              </TouchableOpacity>
              {harnessProfiles.map((p) => {
                const isActive = p.id === selectedProfileId;
                return (
                  <TouchableOpacity
                    key={p.id}
                    style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                    onPress={() => {
                      setSelectedProfileId(p.id);
                      fetchUsageLimits(p.id);
                      setIsProfileModalOpen(false);
                      showToast(`Switched account to ${p.label}`);
                    }}
                  >
                    <View style={styles.modalItemLeft}>
                      <View style={[styles.badge, { backgroundColor: p.is_default ? '#4caf50' : 'rgba(255,255,255,0.1)' }]}>
                        <Text style={[styles.badgeText, { color: '#ffffff' }]}>{p.cli_id.toUpperCase()}</Text>
                      </View>
                      <View style={styles.modelInfo}>
                        <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{p.label}</Text>
                        <Text style={[styles.modelDesc, { color: theme.textSecondary }]} numberOfLines={1}>
                          {p.is_default ? 'Default Account on Server' : `Profile ID: ${p.id}`}
                        </Text>
                      </View>
                    </View>
                    {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                  </TouchableOpacity>
                );
              })}
            </ScrollView>
          </View>
        </View>
      </Modal>

      {/* Model Picker bottom-sheet overlay */}
      <Modal visible={isModelModalOpen} transparent animationType="slide" onRequestClose={() => setIsModelModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsModelModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Select AI Model</Text>
              <TouchableOpacity onPress={() => setIsModelModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <ScrollView style={styles.bottomSheetList}>
              {orderedModelsList.map((model) => {
                const badge = getBadgeStyles(model.value, isDark);
                const isActive = selectedModel === model.value;
                return (
                  <TouchableOpacity
                    key={model.value}
                    style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                    onPress={() => {
                      applySelectedModel(model.value, { recordUsage: true });
                      setIsModelModalOpen(false);
                    }}
                  >
                    <View style={styles.modalItemLeft}>
                      <View style={[styles.badge, { backgroundColor: badge.bg }]}>
                        <Text style={[styles.badgeText, { color: badge.color }]}>{badge.text}</Text>
                      </View>
                      <View style={styles.modelInfo}>
                        <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{model.label || model.value}</Text>
                        <Text style={[styles.modelDesc, { color: theme.textSecondary }]} numberOfLines={1}>{model.desc}</Text>
                      </View>
                    </View>
                    {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                  </TouchableOpacity>
                );
              })}
            </ScrollView>
          </View>
        </View>
      </Modal>

      {/* Codex / Claude effort picker */}
      <Modal visible={isEffortModalOpen} transparent animationType="slide" onRequestClose={() => setIsEffortModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsEffortModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>
                {isMuseModel(selectedModel)
                  ? 'Muse Reasoning Effort'
                  : isXaiModel(selectedModel)
                    ? 'Grok Reasoning Effort'
                    : isClaudeModel(selectedModel)
                      ? 'Claude Effort'
                      : 'Codex Effort'}
              </Text>
              <TouchableOpacity onPress={() => setIsEffortModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <ScrollView contentContainerStyle={styles.bottomSheetContent}>
              {(usesClaudeStyleControls(selectedModel) ? getClaudeEfforts(selectedModel) : getCodexEfforts(selectedModel)).map((item) => {
                const isClaudeEffort = usesClaudeStyleControls(selectedModel);
                const isActive = isClaudeEffort
                  ? selectedClaudeEffort === item.value
                  : selectedCodexEffort === item.value;
                return (
                  <TouchableOpacity
                    key={item.value}
                    style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                    onPress={() => {
                      if (isClaudeEffort) {
                        setSelectedClaudeEffort(item.value as ClaudeEffort);
                      } else {
                        setSelectedCodexEffort(item.value as CodexEffort);
                        SecureStore.setItemAsync(PREFERENCE_KEYS.codexEffort, item.value).catch(() => {});
                      }
                      setIsEffortModalOpen(false);
                    }}
                  >
                    <View style={styles.modelInfo}>
                      <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{item.value}</Text>
                      <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{item.desc}</Text>
                    </View>
                    {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                  </TouchableOpacity>
                );
              })}
            </ScrollView>
          </View>
        </View>
      </Modal>

      {/* Codex speed picker */}
      <Modal visible={isSpeedModalOpen} transparent animationType="slide" onRequestClose={() => setIsSpeedModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsSpeedModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Codex Speed</Text>
              <TouchableOpacity onPress={() => setIsSpeedModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <View style={styles.bottomSheetContent}>
              {getCodexSpeeds(selectedModel).map((item) => {
                const isActive = selectedCodexSpeed === item.value;
                return (
                  <TouchableOpacity
                    key={item.value}
                    style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                    onPress={() => {
                      setSelectedCodexSpeed(item.value);
                      setIsSpeedModalOpen(false);
                    }}
                  >
                    <View style={styles.modelInfo}>
                      <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{item.value}</Text>
                      <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{item.desc}</Text>
                    </View>
                    {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                  </TouchableOpacity>
                );
              })}
            </View>
          </View>
        </View>
      </Modal>

      {/* Target Picker Modal overlay */}
      <Modal visible={isTargetModalOpen} transparent animationType="slide" onRequestClose={() => setIsTargetModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsTargetModalOpen(false)} />
          <View style={[styles.bottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Select Execution Target</Text>
              <TouchableOpacity onPress={() => setIsTargetModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <View style={styles.bottomSheetContent}>
              {targetsList.map((target) => {
                const isActive = selectedTarget === target.value;
                return (
                  <TouchableOpacity
                    key={target.value}
                    style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                    onPress={() => {
                      setSelectedTarget(target.value);
                      setIsTargetModalOpen(false);
                    }}
                  >
                    <View style={styles.modelInfo}>
                      <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{target.value}</Text>
                      <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{target.desc}</Text>
                    </View>
                    {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                  </TouchableOpacity>
                );
              })}
            </View>
          </View>
        </View>
      </Modal>

 {/* Project Picker Modal overlay */}
 <Modal visible={isProjectModalOpen} transparent animationType="slide" onRequestClose={closeProjectModal}>
        <KeyboardAvoidingView
          style={styles.modalOverlay}
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        >
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={closeProjectModal} disabled={creatingProject} />
          <View style={[styles.bottomSheet, styles.projectBottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Select Project</Text>
              <TouchableOpacity onPress={closeProjectModal} style={styles.closeModalX} disabled={creatingProject}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>
            <View style={[styles.createProjectSection, { borderBottomColor: theme.borderColor }]}>
              {isNewProjectFormOpen ? (
                <View style={styles.createProjectForm}>
                  <Text style={[styles.createProjectLabel, { color: theme.textPrimary }]}>New project name</Text>
                  <TextInput
                    style={[
                      styles.createProjectInput,
                      {
                        color: theme.textPrimary,
                        backgroundColor: theme.bgSecondary,
                        borderColor: newProjectError ? theme.statusRed : theme.borderColor,
                      },
                    ]}
                    autoFocus
                    autoCapitalize="none"
                    autoCorrect={false}
                    editable={!creatingProject}
                    maxLength={101}
                    placeholder="e.g. my-new-app"
                    placeholderTextColor={theme.textMuted}
                    returnKeyType="done"
                    value={newProjectName}
                    onChangeText={(value) => {
                      setNewProjectName(value);
                      if (newProjectError) setNewProjectError('');
                    }}
                    onSubmitEditing={() => {
                      if (!creatingProject && newProjectName.trim()) {
                        handleCreateProject();
                      }
                    }}
                  />
                  <Text style={[styles.createProjectHint, { color: theme.textMuted }]}>
                    A folder will be created in the host's primary project location.
                  </Text>
                  {newProjectError ? (
                    <Text style={[styles.createProjectError, { color: theme.statusRed }]}>{newProjectError}</Text>
                  ) : null}
                  <View style={styles.createProjectActions}>
                    <TouchableOpacity
                      style={[styles.createProjectCancelBtn, { borderColor: theme.borderColor }]}
                      disabled={creatingProject}
                      onPress={() => {
                        setIsNewProjectFormOpen(false);
                        setNewProjectName('');
                        setNewProjectError('');
                      }}
                    >
                      <Text style={[styles.createProjectCancelText, { color: theme.textSecondary }]}>Cancel</Text>
                    </TouchableOpacity>
                    <TouchableOpacity
                      style={[
                        styles.createProjectSubmitBtn,
                        { backgroundColor: theme.accent },
                        (!newProjectName.trim() || creatingProject) && styles.createProjectSubmitDisabled,
                      ]}
                      disabled={!newProjectName.trim() || creatingProject}
                      onPress={handleCreateProject}
                    >
                      {creatingProject ? (
                        <ActivityIndicator size="small" color="#ffffff" />
                      ) : (
                        <Text style={styles.createProjectSubmitText}>Create</Text>
                      )}
                    </TouchableOpacity>
                  </View>
                </View>
              ) : (
                <TouchableOpacity
                  style={[styles.newProjectBtn, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}
                  onPress={() => setIsNewProjectFormOpen(true)}
                >
                  <Text style={[styles.newProjectIcon, { color: theme.accent }]}>＋</Text>
                  <View style={styles.modelInfo}>
                    <Text style={[styles.modelName, { color: theme.textPrimary }]}>Create new project</Text>
                    <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>Add a workspace folder on the host</Text>
                  </View>
                </TouchableOpacity>
              )}
              {projects.length > 1 && !isNewProjectFormOpen && (
                <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: 10, gap: 8 }}>
                  <TouchableOpacity
                    style={{
                      flex: 1,
                      flexDirection: 'row',
                      alignItems: 'center',
                      justifyContent: 'center',
                      paddingVertical: 8,
                      paddingHorizontal: 12,
                      borderRadius: 8,
                      borderWidth: 1,
                      borderColor: isMultiProjectMode ? theme.accent : theme.borderColor,
                      backgroundColor: isMultiProjectMode ? (isDark ? 'rgba(59, 130, 246, 0.16)' : 'rgba(37, 99, 235, 0.08)') : theme.bgSecondary,
                    }}
                    onPress={() => {
                      const nextMode = !isMultiProjectMode;
                      setIsMultiProjectMode(nextMode);
                      if (nextMode && selectedBatchProjects.length === 0 && selectedProject) {
                        setSelectedBatchProjects([selectedProject]);
                      }
                    }}
                  >
                    <Text style={{ fontSize: 12, fontWeight: '700', color: isMultiProjectMode ? theme.accent : theme.textPrimary }}>
                      {isMultiProjectMode ? `✓ Multi-Project Mode (${selectedBatchProjects.length})` : '⇄ Multi-Project Parallel Mode'}
                    </Text>
                  </TouchableOpacity>
                  {isMultiProjectMode && (
                    <TouchableOpacity
                      style={{
                        paddingVertical: 8,
                        paddingHorizontal: 12,
                        borderRadius: 8,
                        borderWidth: 1,
                        borderColor: theme.borderColor,
                        backgroundColor: theme.bgSecondary,
                      }}
                      onPress={() => {
                        if (selectedBatchProjects.length === projects.length) {
                          setSelectedBatchProjects([]);
                        } else {
                          setSelectedBatchProjects([...projects]);
                        }
                      }}
                    >
                      <Text style={{ fontSize: 12, fontWeight: '600', color: theme.textSecondary }}>
                        {selectedBatchProjects.length === projects.length ? 'Clear' : 'All'}
                      </Text>
                    </TouchableOpacity>
                  )}
                </View>
              )}
            </View>
            <ScrollView style={styles.bottomSheetList}>
              {loadingProjects ? (
                <ActivityIndicator size="small" color={theme.accent} style={{ marginVertical: 18 }} />
              ) : (
                <>
                  {projectLoadError ? (
                    <View
                      style={[
                        styles.projectErrorCard,
                        {
                          backgroundColor: isDark ? 'rgba(248, 113, 113, 0.10)' : 'rgba(239, 68, 68, 0.08)',
                          borderColor: theme.statusRed,
                        },
                      ]}
                    >
                      <Text style={[styles.projectErrorTitle, { color: theme.statusRed }]}>
                        Cannot load projects from {activeServer?.name || 'host server'}
                      </Text>
                      <Text style={[styles.projectErrorMessage, { color: theme.textSecondary }]}>
                        {projectLoadError}
                      </Text>
                      <View style={styles.projectErrorActions}>
                        <TouchableOpacity
                          style={[styles.projectErrorPrimaryBtn, { backgroundColor: theme.accent }]}
                          onPress={() => void loadProjects({ forceRefresh: true })}
                        >
                          <Text style={styles.projectErrorPrimaryText}>Retry</Text>
                        </TouchableOpacity>
                        <TouchableOpacity
                          style={[
                            styles.projectErrorSecondaryBtn,
                            { borderColor: theme.borderColor, backgroundColor: theme.bgSecondary },
                          ]}
                          onPress={() => {
                            closeProjectModal();
                            void refreshServerList();
                            setIsServerSwitcherOpen(true);
                          }}
                        >
                          <Text style={[styles.projectErrorSecondaryText, { color: theme.textPrimary }]}>
                            Servers / Pair
                          </Text>
                        </TouchableOpacity>
                      </View>
                    </View>
                  ) : null}
                  {projects.length > 0 ? (
                    projects.map((project) => {
                      const isChecked = selectedBatchProjects.includes(project);
                      const isActive = isMultiProjectMode ? isChecked : (selectedProject === project);
                      const runningCount = runningTasks.filter((t) => t.workspace === project).length;
                      return (
                        <TouchableOpacity
                          key={project}
                          style={[
                            styles.modalItem,
                            isActive && { backgroundColor: theme.bgActive },
                            creatingProject && styles.projectItemDisabled,
                          ]}
                          disabled={creatingProject}
                          onPress={() => handleSelectProject(project)}
                        >
                          <View style={styles.modelInfo}>
                            <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>
                              {project}{runningCount > 0 ? `  •  ${runningCount} running` : ''}
                            </Text>
                            <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>
                              {isMultiProjectMode ? 'Tap to include in parallel dispatch' : 'Run new messages in this workspace'}
                            </Text>
                          </View>
                          {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                        </TouchableOpacity>
                      );
                    })
                  ) : !projectLoadError ? (
                    <Text style={[styles.emptyProjectText, { color: theme.textMuted }]}>
                      No projects yet. Create your first project above.
                    </Text>
                  ) : null}
                </>
              )}
            </ScrollView>
            {isMultiProjectMode && (
              <View style={{ paddingHorizontal: 16, paddingTop: 10 }}>
                <TouchableOpacity
                  style={{
                    backgroundColor: theme.accent,
                    borderRadius: 10,
                    paddingVertical: 12,
                    alignItems: 'center',
                    opacity: selectedBatchProjects.length === 0 ? 0.5 : 1,
                  }}
                  disabled={selectedBatchProjects.length === 0}
                  onPress={closeProjectModal}
                >
                  <Text style={{ color: '#ffffff', fontSize: 13, fontWeight: '700' }}>
                    {selectedBatchProjects.length > 1
                      ? `Command ${selectedBatchProjects.length} Projects Simultaneously`
                      : 'Done'}
                  </Text>
                </TouchableOpacity>
              </View>
            )}
          </View>
        </KeyboardAvoidingView>
      </Modal>

      {/* Settings Modal overlay */}
      <Modal visible={isSettingsModalOpen} transparent animationType="slide" onRequestClose={() => setIsSettingsModalOpen(false)}>
        <View style={styles.modalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={() => setIsSettingsModalOpen(false)} />
          <View style={[styles.bottomSheet, styles.settingsBottomSheet, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.bottomSheetHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.bottomSheetTitle, { color: theme.textPrimary }]}>Settings</Text>
              <TouchableOpacity onPress={() => setIsSettingsModalOpen(false)} style={styles.closeModalX}>
                <Text style={{ color: theme.textSecondary, fontSize: 18 }}>✕</Text>
              </TouchableOpacity>
            </View>

            <View style={[styles.settingsTabs, { backgroundColor: theme.bgSecondary }]}>
              <TouchableOpacity
                style={[styles.settingsTab, settingsTab === 'general' && { backgroundColor: theme.accent }]}
                onPress={() => setSettingsTab('general')}
              >
                <Text style={[styles.settingsTabText, { color: settingsTab === 'general' ? '#ffffff' : theme.textSecondary }]}>General</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.settingsTab, settingsTab === 'diagnostics' && { backgroundColor: theme.accent }]}
                onPress={() => setSettingsTab('diagnostics')}
              >
                <Text style={[styles.settingsTabText, { color: settingsTab === 'diagnostics' ? '#ffffff' : theme.textSecondary }]}>Diagnostics</Text>
              </TouchableOpacity>
            </View>

            {settingsTab === 'general' ? (
              <ScrollView style={styles.settingsScroll} contentContainerStyle={styles.settingsContent}>
                <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Theme</Text>
                <View style={[styles.themeSegmentedControl, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
                  {themeModeList.map((mode) => {
                    const isActive = draftSettingsThemeMode === mode.value;
                    return (
                      <TouchableOpacity
                        key={mode.value}
                        style={[styles.themeSegment, isActive && { backgroundColor: theme.accent }]}
                        onPress={() => setDraftSettingsThemeMode(mode.value)}
                      >
                        <Text style={[styles.themeSegmentText, { color: isActive ? '#ffffff' : theme.textSecondary }]}>
                          {mode.desc}
                        </Text>
                      </TouchableOpacity>
                    );
                  })}
                </View>

                <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Default AI Model</Text>
                {orderedModelsList.map((model) => {
                  const badge = getBadgeStyles(model.value, isDark);
                  const isActive = draftSettingsModel === model.value;
                  return (
                    <TouchableOpacity
                      key={model.value}
                      style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                      onPress={() => {
                        setDraftSettingsModel(model.value);
                        setDraftSettingsCodexEffort(resolveCodexEffort(model.value, draftSettingsCodexEffort));
                        if (!model.supportsFast && draftSettingsCodexSpeed === 'Fast') {
                          setDraftSettingsCodexSpeed('Standard');
                        }
                      }}
                    >
                      <View style={styles.modalItemLeft}>
                        <View style={[styles.badge, { backgroundColor: badge.bg }]}>
                          <Text style={[styles.badgeText, { color: badge.color }]}>{badge.text}</Text>
                        </View>
                        <View style={styles.modelInfo}>
                          <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{model.label || model.value}</Text>
                          <Text style={[styles.modelDesc, { color: theme.textSecondary }]} numberOfLines={1}>{model.desc}</Text>
                        </View>
                      </View>
                      {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                    </TouchableOpacity>
                  );
                })}

                {isCodexModel(draftSettingsModel) && (
                  <>
                    <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Codex Effort</Text>
                    {getCodexEfforts(draftSettingsModel).map((item) => {
                      const isActive = draftSettingsCodexEffort === item.value;
                      return (
                        <TouchableOpacity
                          key={item.value}
                          style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                          onPress={() => setDraftSettingsCodexEffort(item.value)}
                        >
                          <View style={styles.modelInfo}>
                            <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{item.value}</Text>
                            <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{item.desc}</Text>
                          </View>
                          {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                        </TouchableOpacity>
                      );
                    })}

                    <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Codex Speed</Text>
                    {getCodexSpeeds(draftSettingsModel).map((item) => {
                      const isActive = draftSettingsCodexSpeed === item.value;
                      return (
                        <TouchableOpacity
                          key={item.value}
                          style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                          onPress={() => setDraftSettingsCodexSpeed(item.value)}
                        >
                          <View style={styles.modelInfo}>
                            <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{item.value}</Text>
                            <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{item.desc}</Text>
                          </View>
                          {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                        </TouchableOpacity>
                      );
                    })}
                  </>
                )}

                {showsClaudeStyleControls(draftSettingsModel) && (
                  <>
                    {getModelOption(draftSettingsModel)?.supportsClaudeEffort && (
                      <>
                        <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>
                          {isMuseModel(draftSettingsModel)
                            ? 'Muse Reasoning Effort'
                            : isXaiModel(draftSettingsModel)
                              ? 'Grok Reasoning Effort'
                              : 'Claude Effort'}
                        </Text>
                        {getClaudeEfforts(draftSettingsModel).map((item) => {
                          const isActive = draftSettingsClaudeEffort === item.value;
                          return (
                            <TouchableOpacity
                              key={item.value}
                              style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                              onPress={() => setDraftSettingsClaudeEffort(item.value)}
                            >
                              <View style={styles.modelInfo}>
                                <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{item.value}</Text>
                                <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{item.desc}</Text>
                              </View>
                              {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                            </TouchableOpacity>
                          );
                        })}
                      </>
                    )}

                    <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>
                      {getModelOption(draftSettingsModel)?.supportsLocalThinking
                        ? 'Local Thinking'
                        : isMuseModel(draftSettingsModel)
                          ? 'Muse Reasoning'
                          : isXaiModel(draftSettingsModel)
                            ? 'Grok Reasoning'
                            : 'Claude Thinking'}
                    </Text>
                    <View
                      style={[
                        styles.settingsToggleRow,
                        { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor },
                      ]}
                    >
                      <View style={styles.modelInfo}>
                        <Text style={[styles.modelName, { color: theme.textPrimary }]}>Thinking</Text>
                        <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>
                          Can think for more complex tasks
                        </Text>
                      </View>
                      <Switch
                        value={getModelOption(draftSettingsModel)?.provider === 'local'
                          ? draftSettingsLocalThinking
                          : (getModelOption(draftSettingsModel)?.thinkingRequired
                            ? true
                            : draftSettingsClaudeThinking)}
                        onValueChange={getModelOption(draftSettingsModel)?.provider === 'local'
                          ? setDraftSettingsLocalThinking
                          : setDraftSettingsClaudeThinking}
                        disabled={Boolean(getModelOption(draftSettingsModel)?.thinkingRequired)}
                        trackColor={{ false: theme.borderColor, true: theme.accent }}
                        thumbColor="#ffffff"
                      />
                    </View>
                  </>
                )}

                <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Execution Target</Text>
                {targetsList.map((target) => {
                  const isActive = draftSettingsTarget === target.value;
                  return (
                    <TouchableOpacity
                      key={target.value}
                      style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                      onPress={() => setDraftSettingsTarget(target.value)}
                    >
                      <View style={styles.modelInfo}>
                        <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{target.value}</Text>
                        <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{target.desc}</Text>
                      </View>
                      {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                    </TouchableOpacity>
                  );
                })}

                <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Speech Recognition Language</Text>
                {speechLanguageList.map((language) => {
                  const isActive = draftSettingsSpeechLang === language.value;
                  return (
                    <TouchableOpacity
                      key={language.value}
                      style={[styles.modalItem, isActive && { backgroundColor: theme.bgActive }]}
                      onPress={() => setDraftSettingsSpeechLang(language.value)}
                    >
                      <View style={styles.modelInfo}>
                        <Text style={[styles.modelName, { color: theme.textPrimary }, isActive && { fontWeight: '700' }]}>{language.desc}</Text>
                        <Text style={[styles.modelDesc, { color: theme.textSecondary }]}>{language.value}</Text>
                      </View>
                      {isActive && <Text style={{ color: theme.accent, fontSize: 16, fontWeight: '700' }}>✓</Text>}
                    </TouchableOpacity>
                  );
                })}

                <Text style={[styles.settingsGroupTitle, { color: theme.textSecondary }]}>Chat Font Size</Text>
                <View style={[styles.settingsSliderCard, { backgroundColor: theme.bgSecondary, borderColor: theme.borderColor }]}>
                  <FontSizeSlider
                    value={draftSettingsFontSize}
                    onChange={(val) => setDraftSettingsFontSize(val)}
                    theme={theme}
                  />
                </View>
              </ScrollView>
            ) : (
              <View style={styles.settingsContent}>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Mobile App</Text>
                  <Text style={[styles.diagnosticValue, { color: theme.textPrimary }]}>KookAI Companion</Text>
                </View>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Connection</Text>
                  <Text style={[styles.diagnosticValue, { color: isConnected ? theme.statusGreen : theme.statusRed }]}>
                    {isConnected ? 'Connected' : 'Offline / Unreachable'}
                  </Text>
                </View>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Current Project</Text>
                  <Text style={[styles.diagnosticValue, { color: theme.textPrimary }]}>{selectedProject || 'Not loaded'}</Text>
                </View>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Model Catalog</Text>
                  <Text style={[styles.diagnosticValue, { color: theme.textPrimary }]}>{modelCatalogVersion}</Text>
                </View>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Theme</Text>
                  <Text style={[styles.diagnosticValue, { color: theme.textPrimary }]}>
                    {selectedThemeMode === 'system' ? `System (${effectiveScheme || 'dark'})` : selectedThemeMode}
                  </Text>
                </View>
                <View style={styles.diagnosticRow}>
                  <Text style={[styles.diagnosticLabel, { color: theme.textSecondary }]}>Conversation</Text>
                  <Text style={[styles.diagnosticValue, { color: theme.textPrimary }]} numberOfLines={1}>
                    {activeConvoId || 'Not started'}
                  </Text>
                </View>
              </View>
            )}

            <View style={[styles.settingsFooter, { borderTopColor: theme.borderColor }]}>
              <TouchableOpacity style={[styles.settingsCancelBtn, { backgroundColor: theme.bgActive }]} onPress={() => setIsSettingsModalOpen(false)}>
                <Text style={[styles.settingsCancelText, { color: theme.textPrimary }]}>Cancel</Text>
              </TouchableOpacity>
              <TouchableOpacity style={[styles.settingsSaveBtn, { backgroundColor: theme.accent }]} onPress={saveSettings}>
                <Text style={styles.settingsSaveText}>Save Changes</Text>
              </TouchableOpacity>
            </View>
          </View>
        </View>
      </Modal>

 {/* Usage Limits Modal overlay */}
      <Modal visible={isUsageModalOpen} transparent animationType="fade" onRequestClose={closeUsageModal}>
        <View style={styles.popupModalOverlay}>
          <TouchableOpacity style={styles.modalBackdrop} activeOpacity={1} onPress={closeUsageModal} />
          <View style={[styles.popupCard, { backgroundColor: theme.bgPrimary, borderColor: theme.borderColor }]}>
            <View style={[styles.popupHeader, { borderBottomColor: theme.borderColor }]}>
              <Text style={[styles.popupTitle, { color: theme.textPrimary }]}>Resource Usage Limits</Text>

              {/* Toggle Switch */}
              <View style={[styles.toggleSwitch, { backgroundColor: theme.bgSecondary }]}>
                <TouchableOpacity
                  style={[styles.toggleBtnOption, usageMode === 'usage' && [styles.toggleBtnActive, { backgroundColor: theme.accent }]]}
                  onPress={() => setUsageMode('usage')}
                >
                  <Text style={[styles.toggleBtnText, usageMode === 'usage' ? { color: '#ffffff' } : { color: theme.textSecondary }]}>Usage</Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={[styles.toggleBtnOption, usageMode === 'remaining' && [styles.toggleBtnActive, { backgroundColor: theme.accent }]]}
                  onPress={() => setUsageMode('remaining')}
                >
                  <Text style={[styles.toggleBtnText, usageMode === 'remaining' ? { color: '#ffffff' } : { color: theme.textSecondary }]}>Remaining</Text>
                </TouchableOpacity>
              </View>
            </View>

            {usageLimitData ? (
              <>
              <ScrollView style={styles.popupScroll}>
                {usageLimitData?.providers ? renderProviderUsagePanel() : loadingUsage ? (
                <View style={styles.usageSection}>
                  <Text style={[styles.usageRowDesc, styles.usageSectionNote, { color: theme.textSecondary }]}>
                    Loading live account usage...
                  </Text>
                </View>
                ) : (
                <View style={styles.usageSection}>
                  <Text style={[styles.usageSectionTitle, { color: theme.accent }]}>
                    {getUsageBucketForModel(selectedModel, ((usageLimitData?.geminiRateLimits?.source || usageLimitData?.antigravityClaudeRateLimits?.source) ? usageLimitData?.antigravityPlan : undefined)).title}
                  </Text>
                  {getUsageBucketForModel(selectedModel).note ? (
                    <Text style={[styles.usageRowDesc, styles.usageSectionNote, { color: theme.textMuted }]}>
                      {isCodexModel(selectedModel)
                        ? (usageLimitData.codexUsageNote || getUsageBucketForModel(selectedModel).note)
                        : isXaiModel(selectedModel)
                          ? (usageLimitData.xaiUsageNote || getUsageBucketForModel(selectedModel).note)
                          : getUsageBucketForModel(selectedModel).note}
                    </Text>
                  ) : null}
                  {isCodexModel(selectedModel) && usageLimitData.codexRateLimits ? (
                    <>
                      {renderCodexRateLimitRow(usageLimitData.codexRateLimits.primary, 'Weekly Limit')}
                      {renderCodexRateLimitRow(usageLimitData.codexRateLimits.secondary, 'Five Hour Limit')}
                      {typeof usageLimitData.codexRateLimits.availableResets === 'number' ? (
                        <Text style={[styles.usageRowDesc, styles.usageSectionNote, { color: theme.textMuted }]}>
                          {usageLimitData.codexRateLimits.availableResets} available resets
                        </Text>
                      ) : null}
                    </>
                  ) : (isXaiModel(selectedModel) || isMuseModel(selectedModel)) ? null : (
                    <>
                      {renderUsageLimitRow(getUsageBucketForModel(selectedModel).key, 'Weekly', 'Weekly Limit', getUsageBucketForModel(selectedModel).rateLimitsField)}
                      {renderUsageLimitRow(getUsageBucketForModel(selectedModel).key, 'Hourly', 'Five Hour Limit', getUsageBucketForModel(selectedModel).rateLimitsField)}
                    </>
                  )}
                </View>
                )}
              </ScrollView>
              {(loadingUsage || usageLimitError) && (
                <View style={styles.usageStatusRow}>
                  {loadingUsage ? (
                    <>
                      <ActivityIndicator size="small" color={theme.accent} />
                      <Text style={[styles.usageStatusText, { color: theme.textMuted }]}>Refreshing usage data...</Text>
                    </>
                  ) : (
                    <>
                      <Text style={[styles.usageStatusText, { color: theme.textMuted }]}>{usageLimitError}</Text>
                      <TouchableOpacity style={styles.usageRetryBtn} onPress={() => {
                        void loadHarnessProfiles();
                        fetchUsageLimits(undefined, true);
                      }}>
                        <Text style={[styles.usageRetryText, { color: theme.accent }]}>Retry</Text>
                      </TouchableOpacity>
                    </>
                  )}
                </View>
              )}
              </>
            ) : (
              <Text style={[styles.emptyConvoText, { color: theme.textMuted }]}>Failed to load usage data.</Text>
            )}

            <TouchableOpacity style={[styles.popupCloseBtn, { backgroundColor: theme.bgActive }]} onPress={closeUsageModal}>
              <Text style={[styles.popupCloseBtnText, { color: theme.textPrimary }]}>Close</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>

      {/* Toast notification overlay */}
      {toastVisible && (
        <Animated.View
          style={[
            styles.toastContainer,
            {
              backgroundColor: isDark ? 'rgba(34, 38, 48, 0.95)' : 'rgba(255, 255, 255, 0.95)',
              borderColor: theme.borderColor,
              opacity: toastOpacity,
              transform: [{ translateY: toastTranslateY }]
            }
          ]}
        >
          <Text style={{ color: theme.accent, marginRight: 6, fontSize: 14, fontWeight: 'bold' }}>✓</Text>
          <Text style={[styles.toastText, { color: theme.textPrimary }]}>{toastMessage}</Text>
        </Animated.View>
      )}

      {/* Server & Workspace Switcher Modal */}
      <ServerSwitcherModal
        visible={isServerSwitcherOpen}
        onClose={() => setIsServerSwitcherOpen(false)}
        activeServer={activeServer}
        savedServers={savedServers}
        activeWorkspaceId={selectedProject}
        workspaces={projects.map((p) => ({ id: p, name: p }))}
        onSelectServer={handleSwitchServer}
        onSelectWorkspace={handleSelectWorkspace}
        onAddNewServer={() => {
          setIsServerSwitcherOpen(false);
          setIsPairingModalOpen(true);
        }}
        onRefreshServers={refreshServerList}
        onUpdateServerAlias={handleUpdateServerAlias}
        onDeleteServer={handleDeleteServer}
        loadingWorkspaces={loadingWorkspaces || loadingProjects}
      />

      {/* Add New Server Modal */}
      <Modal
        visible={isPairingModalOpen}
        animationType="slide"
        onRequestClose={() => setIsPairingModalOpen(false)}
      >
        <PairingScreen
          onPairSuccess={async () => {
            setIsPairingModalOpen(false);
            await refreshServerList();
            const current = await getActiveServer();
            if (current) {
              await handleSwitchServer(current);
            }
          }}
          onCancel={() => setIsPairingModalOpen(false)}
        />
      </Modal>

    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  chatImage: {
    width: '100%',
    minWidth: 220,
    height: 180,
    borderRadius: 8,
    marginTop: 4,
    marginBottom: 4,
  },
  videoContainer: {
    width: '100%',
    minWidth: 220,
    height: 180,
    borderRadius: 8,
    overflow: 'hidden',
    marginTop: 4,
    marginBottom: 4,
    backgroundColor: '#000000',
  },
  videoPlayer: {
    width: '100%',
    height: '100%',
  },
  videoStatusOverlay: {
    ...StyleSheet.absoluteFill,
    justifyContent: 'center',
    alignItems: 'center',
    gap: 10,
    backgroundColor: 'rgba(0, 0, 0, 0.72)',
  },
  videoErrorText: {
    color: '#ffffff',
    fontSize: 14,
    fontWeight: '600',
  },
  videoRetryButton: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 8,
    backgroundColor: '#2563eb',
  },
  videoRetryButtonText: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '700',
  },
  videoTopControlsRow: {
    position: 'absolute',
    top: 10,
    right: 10,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  videoDirectPlayButton: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: 'rgba(37, 99, 235, 0.92)',
  },
  videoFullscreenButton: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: 'rgba(17, 24, 39, 0.84)',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.28)',
  },
  videoPausedScrim: {
    ...StyleSheet.absoluteFill,
    backgroundColor: 'rgba(0, 0, 0, 0.24)',
  },
  videoCenterPlayOverlay: {
    ...StyleSheet.absoluteFill,
    justifyContent: 'center',
    alignItems: 'center',
  },
  videoCenterPlayButton: {
    width: 60,
    height: 60,
    borderRadius: 30,
    backgroundColor: 'rgba(0, 0, 0, 0.65)',
    borderWidth: 2,
    borderColor: '#ffffff',
    justifyContent: 'center',
    alignItems: 'center',
    elevation: 6,
    shadowColor: '#000000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.35,
    shadowRadius: 4,
  },
  videoCenterPlayIcon: {
    color: '#ffffff',
    fontSize: 26,
    marginLeft: 4,
  },
  videoPlaceholder: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 12,
  },
  playIcon: {
    fontSize: 28,
    color: '#ffffff',
    marginBottom: 6,
  },
  videoText: {
    fontSize: 12,
    color: '#ffffff',
    textAlign: 'center',
  },
  audioPlayer: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    borderRadius: 8,
    borderWidth: 1,
    marginTop: 4,
    marginBottom: 4,
    gap: 12,
  },
  audioPlayButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(255, 255, 255, 0.1)',
    justifyContent: 'center',
    alignItems: 'center',
  },
  audioInfo: {
    flex: 1,
    gap: 4,
  },
  audioTitle: {
    fontSize: 13,
    fontWeight: '600',
  },
  progressBarBg: {
    height: 4,
    backgroundColor: 'rgba(255, 255, 255, 0.15)',
    borderRadius: 2,
    overflow: 'hidden',
  },
  progressBarFill: {
    height: '100%',
    borderRadius: 2,
  },
  audioTime: {
    fontSize: 10,
  },
  audioErrorText: {
    fontSize: 11,
    color: '#ef4444',
    fontWeight: '500',
  },
  hiddenWebAudioBridge: {
    position: 'absolute',
    width: 0,
    height: 0,
    opacity: 0,
  },
  documentContainer: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    borderRadius: 8,
    borderWidth: 1,
    marginTop: 4,
    marginBottom: 4,
    gap: 12,
  },
  documentIcon: {
    fontSize: 24,
  },
  documentName: {
    fontSize: 13,
    fontWeight: '600',
  },
  documentActionText: {
    fontSize: 11,
    fontWeight: '500',
    marginTop: 2,
  },
  recordingPanel: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 16,
    paddingVertical: 12,
    width: '100%',
  },
  recordingIndicatorContainer: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  recordingDot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: '#ef4444',
  },
  recordingText: {
    fontSize: 14,
    fontWeight: '600',
  },
  stopRecordBtn: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 6,
  },
  stopRecordBtnText: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '600',
  },
  container: {
    flex: 1,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 16,
    paddingVertical: 14,
  },
  headerLeft: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 16,
    minWidth: 0,
  },
  menuBtn: {
    padding: 4,
  },
  headerTitleContainer: {
    flex: 1,
    justifyContent: 'center',
    minWidth: 0,
  },
  headerTitle: {
    fontSize: 15,
    fontWeight: '700',
  },
  headerSubtitle: {
    fontSize: 11,
    fontWeight: '600',
    marginTop: 1,
  },
  chatArea: {
    flex: 1,
  },
  messageScroll: {
    flex: 1,
    paddingHorizontal: 16,
  },
  messageContent: {
    paddingVertical: 20,
    gap: 16,
  },
  initializingView: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 120,
    gap: 10,
  },
  initializingTitle: {
    fontSize: 16,
    fontWeight: '700',
  },
  initializingSubtitle: {
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 19,
    paddingHorizontal: 24,
  },
  emptyView: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 80,
  },
  emptyTitle: {
    fontSize: 20,
    fontWeight: '700',
    marginBottom: 12,
    textAlign: 'center',
  },
  emptySubtitle: {
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 20,
    paddingHorizontal: 20,
  },
  messageBubble: {
    padding: 14,
    borderRadius: 16,
    maxWidth: '85%',
  },
  userBubble: {
    alignSelf: 'flex-end',
    borderTopRightRadius: 4,
  },
  assistantBubble: {
    alignSelf: 'flex-start',
    borderTopLeftRadius: 4,
    borderWidth: 1,
  },
  userText: {
    color: '#ffffff',
    fontSize: 14,
    lineHeight: 20,
  },
  assistantText: {
    fontSize: 14,
    lineHeight: 20,
  },
  responseMetricsFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    flexWrap: 'wrap',
    gap: 5,
    marginTop: 10,
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 999,
    borderWidth: 1,
  },
  responseMetricsSpeedText: {
    fontSize: 11,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  responseMetricsDetailText: {
    fontSize: 11,
    fontVariant: ['tabular-nums'],
  },
  stepperCard: {
    alignSelf: 'flex-start',
    maxWidth: '85%',
    padding: 16,
    borderRadius: 16,
    borderWidth: 1,
    marginVertical: 8,
    width: 290,
  },
  stepperHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 8,
    gap: 8,
  },
  stepperSpinner: {
    marginRight: 4,
  },
  stepperTitle: {
    fontSize: 14,
    fontWeight: '700',
  },
  stepperList: {
    marginTop: 6,
    gap: 12,
  },
  stepItem: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    minHeight: 36,
  },
  stepIndicatorContainer: {
    width: 20,
    alignItems: 'center',
    marginRight: 10,
    position: 'relative',
    height: '100%',
  },
  completedCheck: {
    width: 16,
    height: 16,
    borderRadius: 8,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 1,
  },
  checkMarkText: {
    color: '#ffffff',
    fontSize: 9,
    fontWeight: 'bold',
  },
  activeDot: {
    width: 14,
    height: 14,
    borderRadius: 7,
    borderWidth: 2,
    borderColor: '#ffffff',
    zIndex: 1,
  },
  stepLine: {
    position: 'absolute',
    top: 16,
    bottom: -16,
    width: 2,
    left: 9,
  },
  stepContent: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  stepIcon: {
    fontSize: 14,
    marginRight: 4,
  },
  stepText: {
    fontSize: 13,
    lineHeight: 18,
    flex: 1,
  },
  activeStepText: {
    fontWeight: '600',
  },
  completedStepText: {
    fontWeight: '400',
  },
  collapsibleCard: {
    borderWidth: 1,
    borderRadius: 8,
    overflow: 'hidden',
    marginVertical: 4,
    width: '100%',
  },
  collapsibleHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: 10,
    gap: 8,
  },
  collapsibleTitle: {
    fontSize: 13,
    fontWeight: '600',
    flex: 1,
  },
  collapsibleBody: {
    padding: 12,
    borderTopWidth: 1,
    borderTopColor: 'rgba(0,0,0,0.05)',
  },
  collapsibleBodyText: {
    fontSize: 12,
    fontFamily: Platform.OS === 'ios' ? 'Courier' : 'monospace',
  },
  customSliderContainer: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 10,
    width: '100%',
  },
  customSliderValueText: {
    fontSize: 16,
    fontWeight: '700',
    marginBottom: 10,
  },
  customSliderTrack: {
    height: 6,
    borderRadius: 3,
    position: 'relative',
    justifyContent: 'center',
  },
  customSliderActiveTrack: {
    height: '100%',
    borderRadius: 3,
    position: 'absolute',
    left: 0,
    top: 0,
  },
  customSliderKnob: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 2,
    position: 'absolute',
    top: -8,
    marginLeft: -11,
    shadowColor: '#000000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.15,
    shadowRadius: 2.5,
    elevation: 3,
  },
  customSliderLabels: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 8,
  },
  customSliderLabelText: {
    fontSize: 11,
  },
  settingsSliderCard: {
    padding: 16,
    borderRadius: 12,
    borderWidth: 1,
    alignItems: 'center',
    marginBottom: 16,
    width: '100%',
  },
  runningTaskTitle: {
    marginLeft: 4,
  },
  progressLogLine: {
    lineHeight: 18,
  },
queuedPromptBubble: {
    alignSelf: 'flex-end',
    maxWidth: '85%',
    borderWidth: 1,
    borderRadius: 16,
    borderTopRightRadius: 4,
    padding: 12,
    gap: 7,
  },
  queuedPromptHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  queuedPromptStatus: {
    fontSize: 11,
    fontWeight: '800',
    textTransform: 'uppercase',
  },
  queuedPromptCancelBtn: {
    paddingVertical: 3,
    paddingHorizontal: 6,
  },
  queuedPromptCancelText: {
    fontSize: 12,
    fontWeight: '700',
  },
  queuedPromptText: {
    fontSize: 14,
    lineHeight: 20,
  },
  queuedPromptMeta: {
    fontSize: 11,
    fontWeight: '600',
  },
  questionCardContainer: {
    width: '100%',
    alignSelf: 'stretch',
    borderWidth: 1,
    borderRadius: 14,
    padding: 16,
    marginVertical: 10,
    gap: 10,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.08,
    shadowRadius: 8,
    elevation: 2,
  },
  questionCardDisabled: {
    opacity: 0.65,
  },
  questionTitleText: {
    fontSize: 14.5,
    fontWeight: '500',
    lineHeight: 21,
    marginBottom: 4,
  },
  questionOptionRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingVertical: 10,
    paddingHorizontal: 14,
    borderWidth: 1,
    borderRadius: 10,
  },
  questionOptionNum: {
    width: 22,
    height: 22,
    borderRadius: 6,
    alignItems: 'center',
    justifyContent: 'center',
    flexShrink: 0,
  },
  questionOptionNumText: {
    fontSize: 11,
    fontWeight: '700',
  },
  questionOptionText: {
    flex: 1,
    fontSize: 13.5,
    lineHeight: 19,
  },
  questionOtherLabel: {
    flexShrink: 0,
    fontSize: 13.5,
  },
  questionOtherInput: {
    flex: 1,
    minWidth: 0,
    fontSize: 13.5,
    paddingVertical: 2,
    borderBottomWidth: 1,
  },
  questionActionsRow: {
    flexDirection: 'row',
    justifyContent: 'flex-end',
    alignItems: 'center',
    gap: 16,
    marginTop: 6,
  },
  questionSkipBtn: {
    paddingVertical: 8,
    paddingHorizontal: 4,
  },
  questionSkipText: {
    fontSize: 13,
    fontWeight: '500',
  },
  questionSubmitBtn: {
    paddingVertical: 8,
    paddingHorizontal: 16,
    borderRadius: 8,
  },
  questionSubmitText: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '500',
  },
  autocompletePopup: {
    borderWidth: 1,
    borderRadius: 12,
    padding: 6,
    marginBottom: 8,
    maxHeight: 220,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.12,
    shadowRadius: 14,
    elevation: 6,
  },
  autocompleteItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 8,
    paddingVertical: 8,
    paddingHorizontal: 12,
    borderRadius: 8,
  },
  autocompleteItemLeft: {
    flex: 1,
    minWidth: 0,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  autocompleteSymbol: {
    fontSize: 14,
    fontWeight: '700',
  },
  autocompleteText: {
    fontSize: 13,
    fontWeight: '600',
    flexShrink: 0,
  },
  autocompleteDesc: {
    flex: 1,
    minWidth: 0,
    fontSize: 11,
  },
  autocompleteItemRight: {
    fontSize: 11,
    fontWeight: '600',
  },

  // Prompt Section
  promptSection: {
    paddingHorizontal: 16,
    paddingTop: 12,
    paddingBottom: Platform.OS === 'android' ? 8 : 10,
  },
  promptInputCard: {
    borderWidth: 1,
    borderRadius: 16,
    padding: 12,
  },
  promptInputCardDisabled: {
    opacity: 0.72,
  },
  attachmentCountRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingBottom: 4,
  },
  attachmentCountBadge: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 999,
    borderWidth: 1,
  },
  attachmentCountText: {
    fontSize: 11,
    fontWeight: '600',
  },
  attachmentPreviewContainer: {
    flexDirection: 'row',
    gap: 12,
    paddingTop: 4,
    paddingBottom: 12,
  },
  attachmentThumbnailWrapper: {
    position: 'relative',
    width: 64,
    height: 64,
  },
  attachmentThumbnail: {
    width: 64,
    height: 64,
    borderRadius: 12,
  },
  attachmentAddMoreBtn: {
    width: 64,
    height: 64,
    borderRadius: 12,
    borderWidth: 1,
    borderStyle: 'dashed',
    justifyContent: 'center',
    alignItems: 'center',
  },
  attachmentAddMoreText: {
    fontSize: 22,
    fontWeight: '600',
  },
  attachmentDocumentIcon: {
    width: 64,
    height: 64,
    borderRadius: 12,
    borderWidth: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 4,
  },
  attachmentDocumentText: {
    fontSize: 8,
    marginTop: 2,
    width: '100%',
    textAlign: 'center',
  },
  attachmentDeleteBtn: {
    position: 'absolute',
    top: -4,
    right: -4,
    backgroundColor: '#000000',
    borderRadius: 10,
    width: 20,
    height: 20,
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 1.5,
    borderColor: '#ffffff',
  },
  attachmentDeleteText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: 'bold',
    lineHeight: 14,
    textAlign: 'center',
  },
  promptInputText: {
    fontSize: 14,
    maxHeight: 120,
    minHeight: 40,
    paddingTop: 4,
    paddingBottom: 8,
    textAlignVertical: 'top',
  },
  promptToolRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: 8,
  },
  toolRowLeftContainer: {
    flex: 1,
    minWidth: 0,
    marginRight: 8,
  },
  toolRowLeftScroll: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingRight: 4,
  },
  toolRowLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  toolRowRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    flexShrink: 0,
  },
  toolBtn: {
    width: 28,
    height: 28,
    borderRadius: 14,
    justifyContent: 'center',
    alignItems: 'center',
  },
  voiceToolBtn: {
    overflow: 'visible',
  },
  voiceRipple: {
    position: 'absolute',
    width: 28,
    height: 28,
    borderRadius: 14,
  },
  voiceWaveBars: {
    width: 16,
    height: 15,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 3,
  },
  voiceWaveBar: {
    width: 3,
    height: 13,
    borderRadius: 2,
  },
  modelPickerBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: 12,
    maxWidth: 160,
  },
  modelPickerText: {
    fontSize: 11,
    fontWeight: '600',
    flexShrink: 1,
  },
  codexOptionsRow: {
    flexDirection: 'row',
    gap: 8,
    marginTop: 8,
  },
  codexOptionBtn: {
    flex: 1,
    minHeight: 40,
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  codexOptionLabel: {
    fontSize: 9,
    textTransform: 'uppercase',
    letterSpacing: 0.6,
  },
  codexOptionValue: {
    fontSize: 12,
    fontWeight: '600',
    marginTop: 2,
  },
  claudeThinkingOption: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  settingsToggleRow: {
    minHeight: 66,
    borderWidth: 1,
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 10,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  sendBtnRound: {
    width: 28,
    height: 28,
    borderRadius: 14,
    justifyContent: 'center',
    alignItems: 'center',
  },
  sendBtnDisabled: {
    opacity: 0.45,
  },
  sendIcon: {
    color: '#ffffff',
    fontSize: 11,
    transform: [{ rotate: '-45deg' }],
    marginTop: -2,
    marginLeft: 2,
  },
promptBottomBar: {
flexDirection: 'row',
justifyContent: 'space-between',
alignItems: 'center',
marginTop: 10,
paddingHorizontal: 4,
},
bottomBarLeft: {
flex: 1,
flexDirection: 'row',
alignItems: 'center',
gap: 10,
minWidth: 0,
},
targetPickerBtn: {
flexDirection: 'row',
alignItems: 'center',
paddingVertical: 4,
},
targetPickerText: {
fontSize: 11,
fontWeight: '600',
},
projectPickerBtn: {
flex: 1,
maxWidth: 140,
flexDirection: 'row',
alignItems: 'center',
paddingVertical: 4,
minWidth: 0,
},
projectPickerText: {
flexShrink: 1,
fontSize: 11,
fontWeight: '600',
},
bottomBarRight: {
flexDirection: 'row',
alignItems: 'center',
gap: 12,
},
  usageBtnCircleContainer: {
    width: 24,
    height: 24,
    justifyContent: 'center',
    alignItems: 'center',
    borderRadius: 12,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },

  // Sidebar styles
  sidebarBackdrop: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(0, 0, 0, 0.4)',
    zIndex: 99,
  },
  sidebarBackdropTouchable: {
    flex: 1,
  },
  sidebar: {
    position: 'absolute',
    top: 0,
    left: 0,
    bottom: 0,
    width: 280,
    borderRightWidth: 1,
    zIndex: 100,
    paddingVertical: 20,
    paddingHorizontal: 16,
    display: 'flex',
    flexDirection: 'column',
  },
  sidebarHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingBottom: 14,
    borderBottomWidth: 1,
    marginBottom: 16,
  },
  sidebarLogo: {
    fontSize: 16,
    fontWeight: '700',
  },
  closeSidebarBtn: {
    padding: 4,
  },
  newChatBtn: {
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
    marginBottom: 16,
  },
  newChatBtnText: {
    color: '#ffffff',
    fontWeight: '600',
    fontSize: 14,
  },
  sidebarScroll: {
    flex: 1,
  },
  sidebarContent: {
    paddingBottom: 20,
  },
  emptyConvoText: {
    fontSize: 13,
    textAlign: 'center',
    marginTop: 20,
  },
  projectGroup: {
    marginBottom: 20,
  },
  projectHeader: {
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 1.5,
    marginBottom: 8,
    paddingHorizontal: 4,
  },
  projectItems: {
    gap: 4,
  },
  sidebarConvoItem: {
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderRadius: 8,
  },
  sidebarConvoText: {
    fontSize: 13,
  },
  sidebarFooter: {
    borderTopWidth: 1,
    paddingTop: 16,
    paddingBottom: Platform.OS === 'android' ? 44 : 16,
    marginTop: 8,
    gap: 10,
  },
  sidebarSettingsBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    borderWidth: 1,
    borderRadius: 10,
    paddingVertical: 12,
  },
  sidebarSettingsIcon: {
    fontSize: 15,
    fontWeight: '700',
  },
  sidebarSettingsText: {
    fontWeight: '600',
    fontSize: 13,
  },
  sidebarDisconnectBtn: {
    backgroundColor: '#ef4444',
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  sidebarDisconnectText: {
    color: '#ffffff',
    fontWeight: '600',
    fontSize: 13,
  },

  // Modals & Bottom sheets
  modalOverlay: {
    flex: 1,
    justifyContent: 'flex-end',
  },
  modalBackdrop: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
  },
  bottomSheet: {
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    borderTopWidth: 1,
    maxHeight: '60%',
    paddingTop: 16,
    paddingBottom: 30,
  },
  settingsBottomSheet: {
    maxHeight: '78%',
    paddingBottom: 0,
  },
  projectBottomSheet: {
    maxHeight: '78%',
  },
  bottomSheetHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingBottom: 16,
    borderBottomWidth: 1,
  },
  bottomSheetTitle: {
    fontSize: 15,
    fontWeight: '700',
  },
  closeModalX: {
    padding: 4,
  },
  bottomSheetList: {
    paddingHorizontal: 12,
  },
  bottomSheetContent: {
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  createProjectSection: {
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: 1,
  },
  newProjectBtn: {
    minHeight: 58,
    flexDirection: 'row',
    alignItems: 'center',
    borderWidth: 1,
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  newProjectIcon: {
    width: 30,
    fontSize: 24,
    fontWeight: '500',
  },
  createProjectForm: {
    gap: 8,
  },
  createProjectLabel: {
    fontSize: 13,
    fontWeight: '700',
  },
  createProjectInput: {
    height: 44,
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: 12,
    fontSize: 14,
  },
  createProjectHint: {
    fontSize: 11,
    lineHeight: 16,
  },
  createProjectError: {
    fontSize: 12,
    lineHeight: 17,
  },
  createProjectActions: {
    flexDirection: 'row',
    justifyContent: 'flex-end',
    gap: 8,
    marginTop: 2,
  },
  createProjectCancelBtn: {
    minWidth: 82,
    height: 38,
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 1,
    borderRadius: 9,
    paddingHorizontal: 14,
  },
  createProjectCancelText: {
    fontSize: 12,
    fontWeight: '700',
  },
  createProjectSubmitBtn: {
    minWidth: 92,
    height: 38,
    justifyContent: 'center',
    alignItems: 'center',
    borderRadius: 9,
    paddingHorizontal: 16,
  },
  createProjectSubmitDisabled: {
    opacity: 0.45,
  },
  createProjectSubmitText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: '700',
  },
  emptyProjectText: {
    paddingHorizontal: 12,
    paddingVertical: 22,
    textAlign: 'center',
    fontSize: 12,
    lineHeight: 18,
  },
  projectErrorCard: {
    marginHorizontal: 8,
    marginVertical: 12,
    padding: 14,
    borderRadius: 12,
    borderWidth: 1,
    gap: 8,
  },
  projectErrorTitle: {
    fontSize: 13,
    fontWeight: '700',
  },
  projectErrorMessage: {
    fontSize: 12,
    lineHeight: 17,
  },
  projectErrorActions: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 4,
  },
  projectErrorPrimaryBtn: {
    flex: 1,
    height: 38,
    borderRadius: 9,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 12,
  },
  projectErrorPrimaryText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: '700',
  },
  projectErrorSecondaryBtn: {
    flex: 1,
    height: 38,
    borderRadius: 9,
    borderWidth: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 12,
  },
  projectErrorSecondaryText: {
    fontSize: 12,
    fontWeight: '700',
  },
  projectItemDisabled: {
    opacity: 0.5,
  },
  settingsTabs: {
    flexDirection: 'row',
    borderRadius: 10,
    padding: 3,
    marginHorizontal: 20,
    marginTop: 14,
  },
  settingsTab: {
    flex: 1,
    paddingVertical: 8,
    alignItems: 'center',
    borderRadius: 8,
  },
  settingsTabText: {
    fontSize: 12,
    fontWeight: '700',
  },
  settingsScroll: {
    flexGrow: 0,
  },
  settingsContent: {
    paddingHorizontal: 12,
    paddingTop: 12,
    paddingBottom: 14,
  },
  settingsGroupTitle: {
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.8,
    textTransform: 'uppercase',
    marginTop: 12,
    marginBottom: 4,
    paddingHorizontal: 4,
  },
  themeSegmentedControl: {
    flexDirection: 'row',
    borderWidth: 1,
    borderRadius: 10,
    padding: 3,
    marginBottom: 8,
  },
  themeSegment: {
    flex: 1,
    paddingVertical: 9,
    alignItems: 'center',
    borderRadius: 8,
  },
  themeSegmentText: {
    fontSize: 12,
    fontWeight: '700',
  },
  diagnosticRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 14,
    paddingVertical: 12,
    paddingHorizontal: 8,
  },
  diagnosticLabel: {
    fontSize: 12,
    fontWeight: '600',
  },
  diagnosticValue: {
    flex: 1,
    textAlign: 'right',
    fontSize: 12,
    fontWeight: '700',
  },
  settingsFooter: {
    flexDirection: 'row',
    gap: 10,
    borderTopWidth: 1,
    paddingHorizontal: 20,
    paddingTop: 14,
    paddingBottom: Platform.OS === 'android' ? 30 : 22,
  },
  settingsCancelBtn: {
    flex: 1,
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  settingsCancelText: {
    fontSize: 13,
    fontWeight: '700',
  },
  settingsSaveBtn: {
    flex: 1.4,
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  settingsSaveText: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '700',
  },
  modalItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 12,
    paddingHorizontal: 16,
    borderRadius: 12,
    marginVertical: 4,
  },
  modalItemLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    flex: 1,
    gap: 12,
  },
  contextMenuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingVertical: 12,
    paddingHorizontal: 12,
    borderRadius: 12,
  },
  contextMenuIcon: {
    width: 30,
    height: 30,
    borderRadius: 15,
    textAlign: 'center',
    textAlignVertical: 'center',
    fontSize: 16,
    fontWeight: '700',
  },
  contextMenuTextBlock: {
    flex: 1,
    minWidth: 0,
  },
  contextMenuTitle: {
    fontSize: 13,
    fontWeight: '700',
  },
  contextMenuDesc: {
    fontSize: 11,
    lineHeight: 15,
    marginTop: 2,
  },
  badge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 6,
    alignSelf: 'center',
    minWidth: 50,
    alignItems: 'center',
  },
  badgeText: {
    fontSize: 9,
    fontWeight: '800',
  },
  modelInfo: {
    flex: 1,
  },
  modelName: {
    fontSize: 13,
    fontWeight: '600',
  },
  modelDesc: {
    fontSize: 11,
    marginTop: 2,
  },

  // Popup Modal (Usage Limit Center Box)
  popupModalOverlay: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
  },
  popupCard: {
    width: '85%',
    borderRadius: 20,
    padding: 20,
    borderWidth: 1,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.3,
    shadowRadius: 20,
    elevation: 5,
    maxHeight: '80%',
  },
  popupHeader: {
    borderBottomWidth: 1,
    paddingBottom: 16,
    marginBottom: 16,
    alignItems: 'center',
    gap: 12,
  },
  popupTitle: {
    fontSize: 16,
    fontWeight: '700',
  },
  toggleSwitch: {
    flexDirection: 'row',
    borderRadius: 10,
    padding: 2,
    width: '100%',
  },
  toggleBtnOption: {
    flex: 1,
    paddingVertical: 8,
    alignItems: 'center',
    borderRadius: 8,
  },
  toggleBtnActive: {
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 2,
    elevation: 2,
  },
  toggleBtnText: {
    fontSize: 12,
    fontWeight: '600',
  },
  popupScroll: {
    flexGrow: 0,
  },
  usageErrorState: {
    paddingVertical: 18,
    alignItems: 'center',
  },
  usageStatusRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingTop: 12,
  },
  usageStatusText: {
    flexShrink: 1,
    fontSize: 11,
    lineHeight: 15,
    textAlign: 'center',
  },
  usageRetryBtn: {
    paddingVertical: 4,
    paddingHorizontal: 6,
  },
  usageRetryText: {
    fontSize: 12,
    fontWeight: '700',
  },
  usageSection: {
    marginBottom: 10,
  },
  usageSectionTitle: {
    fontSize: 12,
    fontWeight: '800',
    marginBottom: 12,
  },
  usageSectionNote: {
    marginBottom: 8,
    paddingHorizontal: 4,
  },
  usageRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginVertical: 8,
    paddingHorizontal: 4,
  },
  usageRowLabel: {
    flex: 1,
    paddingRight: 10,
  },
  usageRowName: {
    fontSize: 13,
    fontWeight: '600',
  },
  usageRowDesc: {
    fontSize: 11,
    marginTop: 2,
    lineHeight: 14,
  },
  usageRowPercent: {
    fontSize: 14,
    fontWeight: '700',
  },
  usageOtherRow: {
    paddingVertical: 8,
    paddingHorizontal: 4,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  usageOtherHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  usageOtherName: {
    flex: 1,
    fontSize: 12.5,
    fontWeight: '600',
  },
  usageOtherPill: {
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 10,
  },
  usageOtherPillText: {
    fontSize: 9.5,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.3,
  },
  popupCloseBtn: {
    marginTop: 20,
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
    width: '100%',
  },
  popupCloseBtnText: {
    fontWeight: '600',
    fontSize: 14,
  },
  toastContainer: {
    position: 'absolute',
    top: 90,
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 25,
    borderWidth: 1,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.15,
    shadowRadius: 6,
    elevation: 4,
    zIndex: 9999,
  },
  toastText: {
    fontSize: 13,
    fontWeight: '600',
  },
  themeToggleBtn: {
    padding: 8,
    borderRadius: 8,
    alignItems: 'center',
    justifyContent: 'center',
  },
  seeAllBtn: {
    paddingVertical: 8,
    paddingHorizontal: 12,
    alignItems: 'flex-start',
    marginTop: 4,
  },
  seeAllText: {
    fontSize: 12,
    fontWeight: '600',
  },
  serverHeaderSelector: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 4,
    paddingHorizontal: 8,
    borderRadius: 8,
    gap: 8,
    maxWidth: '75%',
  },
  headerStatusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  headerTitleTextGroup: {
    flexDirection: 'column',
  },
  headerServerTitle: {
    fontSize: 14,
    fontWeight: '700',
  },
  headerWorkspaceSub: {
    fontSize: 11,
    fontWeight: '500',
  },
  headerChevron: {
    fontSize: 10,
    marginLeft: 2,
  }
});
