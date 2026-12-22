export interface ResponseMetrics {
  tok_per_sec: number;
  output_tokens: number;
  duration_ms?: number;
  input_tokens?: number;
}

export interface FormattedResponseMetrics {
  speedText: string;
  detailText: string;
  fullText: string;
}

const MAX_REASONABLE_TOK_PER_SEC = 100000;

export function isValidResponseMetrics(value: unknown): value is ResponseMetrics {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const candidate = value as Record<string, unknown>;
  if (candidate.is_estimated === true || candidate.estimated === true) {
    return false;
  }
  const tps = candidate.tok_per_sec;
  const outTokens = candidate.output_tokens;
  if (
    typeof tps !== 'number' ||
    !Number.isFinite(tps) ||
    tps <= 0 ||
    tps > MAX_REASONABLE_TOK_PER_SEC
  ) {
    return false;
  }
  if (
    typeof outTokens !== 'number' ||
    !Number.isFinite(outTokens) ||
    !Number.isInteger(outTokens) ||
    outTokens <= 0
  ) {
    return false;
  }
  return true;
}

function formatTokenCount(count: number): string {
  return count.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

function formatDurationMs(durationMs: unknown): string | null {
  if (typeof durationMs !== 'number' || !Number.isFinite(durationMs) || durationMs <= 0) {
    return null;
  }
  const seconds = durationMs / 1000;
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${mins}m ${rem}s`;
}

export function formatResponseMetrics(value: unknown): FormattedResponseMetrics | null {
  if (!isValidResponseMetrics(value)) {
    return null;
  }
  const speedText = `⚡ ${value.tok_per_sec.toFixed(1)} tok/s`;
  const details = [`${formatTokenCount(value.output_tokens)} tok`];
  const durationLabel = formatDurationMs(value.duration_ms);
  if (durationLabel) {
    details.push(durationLabel);
  }
  const detailText = details.join(' · ');
  return {
    speedText,
    detailText,
    fullText: `${speedText} · ${detailText}`,
  };
}
