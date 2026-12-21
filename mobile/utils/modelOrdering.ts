export interface ModelUsageEntry {
  count: number;
  lastUsed: number;
}

export type ModelUsage = Record<string, ModelUsageEntry>;

export const MAX_TRACKED_MODELS = 16;
const MAX_SELECTION_COUNT = 9999;

const isRecord = (value: unknown): value is Record<string, unknown> => (
  Boolean(value) && typeof value === 'object' && !Array.isArray(value)
);

const normalizeEntry = (value: unknown): ModelUsageEntry | null => {
  if (!isRecord(value)) return null;
  const rawCount = Number(value.count);
  if (!Number.isFinite(rawCount) || rawCount < 1) return null;
  const count = Math.min(Math.floor(rawCount), MAX_SELECTION_COUNT);
  if (count < 1) return null;
  const rawLastUsed = Number(value.lastUsed);
  const lastUsed = Number.isFinite(rawLastUsed) && rawLastUsed > 0
    ? Math.floor(rawLastUsed)
    : 0;
  return { count, lastUsed };
};

export function pruneModelUsage(usage: ModelUsage): ModelUsage {
  const entries = Object.entries(usage)
    .map(([modelId, entry]) => [modelId, normalizeEntry(entry)] as const)
    .filter((entry): entry is readonly [string, ModelUsageEntry] => entry[1] !== null)
    .sort(([idA, a], [idB, b]) => (
      b.count - a.count
      || b.lastUsed - a.lastUsed
      || idA.localeCompare(idB)
    ))
    .slice(0, MAX_TRACKED_MODELS);

  return Object.fromEntries(entries);
}

export function parseModelUsage(raw: string | null | undefined): ModelUsage {
  if (!raw) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return {};
  }
  if (!isRecord(parsed)) return {};

  const usage: ModelUsage = {};
  for (const [modelId, value] of Object.entries(parsed)) {
    if (!modelId.trim()) continue;
    const entry = normalizeEntry(value);
    if (entry) usage[modelId] = entry;
  }
  return pruneModelUsage(usage);
}

export function serializeModelUsage(usage: ModelUsage): string {
  return JSON.stringify(pruneModelUsage(usage));
}

export function recordModelSelection(
  usage: ModelUsage,
  modelId: string,
  now: number = Date.now(),
): ModelUsage {
  if (!modelId) return usage;

  const existing = Object.prototype.hasOwnProperty.call(usage, modelId)
    ? usage[modelId]
    : undefined;
  const safeNow = Number.isFinite(now) && now > 0 ? Math.floor(now) : Date.now();
  const nextEntry: ModelUsageEntry = {
    count: Math.min((existing?.count ?? 0) + 1, MAX_SELECTION_COUNT),
    lastUsed: Math.max(existing?.lastUsed ?? 0, safeNow),
  };

  return pruneModelUsage({
    ...usage,
    [modelId]: nextEntry,
  });
}

export function getModelUsageCount(usage: ModelUsage, modelId: string): number {
  return Object.prototype.hasOwnProperty.call(usage, modelId)
    ? usage[modelId]?.count ?? 0
    : 0;
}

export function orderModelsByUsage<T extends { value: string }>(
  models: readonly T[],
  usage: ModelUsage,
): T[] {
  return models
    .map((model, index) => {
      const entry = Object.prototype.hasOwnProperty.call(usage, model.value)
        ? usage[model.value]
        : undefined;
      return {
        model,
        index,
        count: entry?.count ?? 0,
        lastUsed: entry?.lastUsed ?? 0,
      };
    })
    .sort((a, b) => (
      b.count - a.count
      || b.lastUsed - a.lastUsed
      || a.index - b.index
    ))
    .map((item) => item.model);
}
