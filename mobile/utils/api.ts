import { File, UploadType } from 'expo-file-system';
import * as SecureStore from 'expo-secure-store';

const WORKER_BASE_URL = "https://antigravity-pairing-broker.rangsarn.workers.dev"; // Default central resolver URL
const MULTI_SERVER_CONFIG_KEY = "kookai_multi_server_config";

export interface ConnectionInfo {
  hostId: string;
  url: string;
  localIp: string;
  token?: string;
}

export interface ServerNode {
  id: string; // Unique UUID or hostId
  name: string; // Alias name (e.g. "Office PC", "Home Mac")
  hostId: string; // Host ID from Broker
  url: string; // Cloudflare / WAN Public URL
  localIp: string; // IP Address in LAN
  port: number; // Default 8080
  token: string; // JWT Auth Token
  createdAt: number; // Timestamp
  lastActive: number; // Timestamp
  connectionState: 'local' | 'wan' | 'offline';
  latency?: number; // Latency in ms
}

export interface MultiServerConfig {
  activeServerId: string | null;
  servers: Record<string, ServerNode>;
}

// In-memory cache for active base URLs per server ID
const cachedActiveBaseUrls: Record<string, string> = {};
// In-flight URL resolution promises per server ID (coalesces concurrent startup calls)
const inFlightBaseUrlResolutions: Record<string, Promise<string | null> | undefined> = {};
// In-memory cache for MultiServerConfig to avoid repeated SecureStore reads
let cachedMultiServerConfig: MultiServerConfig | null = null;

const LAN_PROBE_TIMEOUT_MS = 1200;
const WAN_PROBE_TIMEOUT_MS = 2500;
const BROKER_TIMEOUT_MS = 2500;
const LAN_PREFERENCE_GRACE_MS = 250;

function cloneConfig(config: MultiServerConfig): MultiServerConfig {
  const serversCopy: Record<string, ServerNode> = {};
  for (const [id, node] of Object.entries(config.servers || {})) {
    serversCopy[id] = { ...node };
  }
  return {
    activeServerId: config.activeServerId ?? null,
    servers: serversCopy,
  };
}

function selectServerFromConfig(config: MultiServerConfig, targetServerId?: string): ServerNode | null {
  if (targetServerId && config.servers[targetServerId]) {
    return config.servers[targetServerId];
  }
  if (config.activeServerId && config.servers[config.activeServerId]) {
    return config.servers[config.activeServerId];
  }
  const servers = Object.values(config.servers);
  if (servers.length > 0) {
    servers.sort((a, b) => (b.lastActive || 0) - (a.lastActive || 0));
    return servers[0];
  }
  return null;
}

// Serialize MultiServerConfig read-modify-write mutations so concurrent pings do not clobber updates
let configMutationQueue: Promise<void> = Promise.resolve();

function withConfigLock<T>(fn: () => Promise<T>): Promise<T> {
  const run = configMutationQueue.then(fn, fn);
  configMutationQueue = run.then(() => undefined, () => undefined);
  return run;
}

export function getCachedBaseUrl(serverId?: string): string | null {
  if (serverId) {
    return cachedActiveBaseUrls[serverId] || null;
  }
  if (cachedMultiServerConfig?.activeServerId) {
    return cachedActiveBaseUrls[cachedMultiServerConfig.activeServerId] || null;
  }
  return null;
}

export function invalidateCachedBaseUrl(serverId?: string): void {
  if (serverId) {
    delete cachedActiveBaseUrls[serverId];
    delete inFlightBaseUrlResolutions[serverId];
    return;
  }
  for (const key of Object.keys(cachedActiveBaseUrls)) {
    delete cachedActiveBaseUrls[key];
  }
  for (const key of Object.keys(inFlightBaseUrlResolutions)) {
    delete inFlightBaseUrlResolutions[key];
  }
}

async function createApiError(response: Response): Promise<Error> {
  let detail = '';
  let hasJsonDetail = false;
  try {
    const payload = await response.json();
    if (typeof payload?.detail === 'string') {
      detail = payload.detail;
      hasJsonDetail = true;
    }
  } catch {
    // The host may return an empty or non-JSON error response.
  }

  const error = new Error(
    detail || `API error: ${response.status} ${response.statusText}`
  );
  (error as Error & { status?: number; hasApiDetail?: boolean }).status = response.status;
  (error as Error & { status?: number; hasApiDetail?: boolean }).hasApiDetail = hasJsonDetail;
  return error;
}

/**
 * Task 1.2: Data Migration from Single-Server to Multi-Server
 */
export async function migrateLegacyConnection(): Promise<MultiServerConfig> {
  try {
    const existingConfigRaw = await SecureStore.getItemAsync(MULTI_SERVER_CONFIG_KEY);
    if (existingConfigRaw) {
      const parsed: MultiServerConfig = JSON.parse(existingConfigRaw);
      if (parsed && typeof parsed === 'object' && parsed.servers) {
        cachedMultiServerConfig = cloneConfig(parsed);
        return cloneConfig(parsed);
      }
    }

    // Check for legacy connection keys
    const hostId = (await SecureStore.getItemAsync('host_id')) || (await SecureStore.getItemAsync('kookai_host_id'));
    const url = (await SecureStore.getItemAsync('url')) || (await SecureStore.getItemAsync('kookai_server_url'));
    const localIp = (await SecureStore.getItemAsync('local_ip')) || (await SecureStore.getItemAsync('kookai_local_ip'));
    const token = (await SecureStore.getItemAsync('auth_token')) || (await SecureStore.getItemAsync('kookai_token'));

    if (hostId && url && localIp) {
      const serverId = hostId || `server_${Date.now()}`;
      const legacyServerNode: ServerNode = {
        id: serverId,
        name: 'Primary Host',
        hostId,
        url,
        localIp,
        port: 8080,
        token: token || '',
        createdAt: Date.now(),
        lastActive: Date.now(),
        connectionState: 'offline',
      };

      const newConfig: MultiServerConfig = {
        activeServerId: serverId,
        servers: {
          [serverId]: legacyServerNode
        }
      };

      await SecureStore.setItemAsync(MULTI_SERVER_CONFIG_KEY, JSON.stringify(newConfig));
      cachedMultiServerConfig = cloneConfig(newConfig);

      // Clean up legacy keys after migration
      await SecureStore.deleteItemAsync('host_id').catch(() => {});
      await SecureStore.deleteItemAsync('url').catch(() => {});
      await SecureStore.deleteItemAsync('local_ip').catch(() => {});
      await SecureStore.deleteItemAsync('auth_token').catch(() => {});
      await SecureStore.deleteItemAsync('kookai_host_id').catch(() => {});
      await SecureStore.deleteItemAsync('kookai_server_url').catch(() => {});
      await SecureStore.deleteItemAsync('kookai_local_ip').catch(() => {});
      await SecureStore.deleteItemAsync('kookai_token').catch(() => {});

      return cloneConfig(newConfig);
    }
  } catch (err) {
    console.error("Migration error:", err);
  }

  const emptyConfig: MultiServerConfig = {
    activeServerId: null,
    servers: {}
  };
  await SecureStore.setItemAsync(MULTI_SERVER_CONFIG_KEY, JSON.stringify(emptyConfig));
  cachedMultiServerConfig = cloneConfig(emptyConfig);
  return cloneConfig(emptyConfig);
}

/**
 * Task 1.3: Storage Helper APIs
 */
export async function getMultiServerConfig(): Promise<MultiServerConfig> {
  if (cachedMultiServerConfig) {
    return cloneConfig(cachedMultiServerConfig);
  }
  const raw = await SecureStore.getItemAsync(MULTI_SERVER_CONFIG_KEY);
  if (!raw) {
    return migrateLegacyConnection();
  }
  try {
    const config: MultiServerConfig = JSON.parse(raw);
    if (!config || typeof config !== 'object' || !config.servers) {
      return migrateLegacyConnection();
    }
    cachedMultiServerConfig = cloneConfig(config);
    return cloneConfig(config);
  } catch {
    return migrateLegacyConnection();
  }
}

export async function saveMultiServerConfig(config: MultiServerConfig): Promise<void> {
  const snapshot = cloneConfig(config);
  await SecureStore.setItemAsync(MULTI_SERVER_CONFIG_KEY, JSON.stringify(snapshot));
  cachedMultiServerConfig = cloneConfig(snapshot);
}

export async function getSavedServers(): Promise<ServerNode[]> {
  const config = await getMultiServerConfig();
  return Object.values(config.servers);
}

export async function getActiveServer(): Promise<ServerNode | null> {
  const config = await getMultiServerConfig();
  if (config.activeServerId && config.servers[config.activeServerId]) {
    return config.servers[config.activeServerId];
  }
  const servers = Object.values(config.servers);
  if (servers.length > 0) {
    // Sort by last active descending
    servers.sort((a, b) => (b.lastActive || 0) - (a.lastActive || 0));
    return servers[0];
  }
  return null;
}

export async function setActiveServerId(serverId: string): Promise<void> {
  return withConfigLock(async () => {
    const config = await getMultiServerConfig();
    if (config.servers[serverId]) {
      config.activeServerId = serverId;
      config.servers[serverId].lastActive = Date.now();
      await saveMultiServerConfig(config);
      delete cachedActiveBaseUrls[serverId];
    }
  });
}

export async function saveServer(server: ServerNode, setAsActive = true): Promise<ServerNode> {
  return withConfigLock(async () => {
    const config = await getMultiServerConfig();

    // Find if server with same hostId already exists (if id doesn't match directly)
    let existingId = server.id;
    if (!config.servers[existingId]) {
      const found = Object.values(config.servers).find(s => s.hostId === server.hostId);
      if (found) {
        existingId = found.id;
      }
    }

    const existing = existingId ? config.servers[existingId] : undefined;
    const updatedServerNode: ServerNode = {
      ...server,
      id: existingId || server.id || server.hostId || `server_${Date.now()}`,
      name: server.name || (existing?.name || `Host ${server.hostId.substring(0, 6)}`),
      port: server.port || 8080,
      createdAt: existing?.createdAt || server.createdAt || Date.now(),
      lastActive: Date.now(),
    };

    const prevActiveServerId = config.activeServerId;
    const connectionTargetChanged = Boolean(
      existing
      && (
        existing.url !== updatedServerNode.url
        || existing.localIp !== updatedServerNode.localIp
        || existing.port !== updatedServerNode.port
        || existing.token !== updatedServerNode.token
      )
    );

    config.servers[updatedServerNode.id] = updatedServerNode;
    if (setAsActive || !config.activeServerId) {
      config.activeServerId = updatedServerNode.id;
    }

    await saveMultiServerConfig(config);
    if (connectionTargetChanged || config.activeServerId !== prevActiveServerId) {
      delete cachedActiveBaseUrls[updatedServerNode.id];
    }
    return updatedServerNode;
  });
}

export async function updateServerAlias(serverId: string, newName: string): Promise<void> {
  return withConfigLock(async () => {
    const config = await getMultiServerConfig();
    if (config.servers[serverId]) {
      config.servers[serverId].name = newName.trim() || config.servers[serverId].name;
      await saveMultiServerConfig(config);
    }
  });
}

export async function removeServer(serverId: string): Promise<void> {
  return withConfigLock(async () => {
    const config = await getMultiServerConfig();
    if (config.servers[serverId]) {
      delete config.servers[serverId];
      delete cachedActiveBaseUrls[serverId];
      if (config.activeServerId === serverId) {
        const remaining = Object.values(config.servers);
        if (remaining.length > 0) {
          remaining.sort((a, b) => (b.lastActive || 0) - (a.lastActive || 0));
          config.activeServerId = remaining[0].id;
        } else {
          config.activeServerId = null;
        }
      }
      await saveMultiServerConfig(config);
    }
  });
}

// Legacy helper functions for backward compatibility
export async function saveConnection(info: ConnectionInfo, aliasName?: string): Promise<void> {
  const config = await getMultiServerConfig();
  const existing = Object.values(config.servers).find(s => s.hostId === info.hostId);

  const serverNode: ServerNode = {
    id: existing?.id || info.hostId || `server_${Date.now()}`,
    name: aliasName || existing?.name || `Host-${info.hostId.substring(0, 6)}`,
    hostId: info.hostId,
    url: info.url,
    localIp: info.localIp,
    port: 8080,
    token: info.token || existing?.token || '',
    createdAt: existing?.createdAt || Date.now(),
    lastActive: Date.now(),
    connectionState: existing?.connectionState || 'offline',
  };

  await saveServer(serverNode, true);
}

export async function loadConnection(): Promise<ConnectionInfo | null> {
  const active = await getActiveServer();
  if (!active || !active.token) {
    return null;
  }
  return {
    hostId: active.hostId,
    url: active.url,
    localIp: active.localIp,
    token: active.token
  };
}

export async function clearConnection(): Promise<void> {
  const config = await getMultiServerConfig();
  if (config.activeServerId) {
    await removeServer(config.activeServerId);
  }
}

/**
 * Task 2.1 & 2.2: Dynamic Routing & Real-time Health Ping
 */

// Test connectivity to a specific URL (Pinging `/api/projects`)
async function testUrl(
  baseUrl: string,
  token: string,
  timeoutMs = LAN_PROBE_TIMEOUT_MS,
  externalSignal?: AbortSignal
): Promise<boolean> {
  if (!baseUrl || externalSignal?.aborted) {
    return false;
  }
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  const controller = new AbortController();
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  try {
    timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    const response = await fetch(`${baseUrl}/api/projects`, {
      headers: {
        'Authorization': `Bearer ${token}`,
        'Bypass-Tunnel-Reminder': 'true'
      },
      signal: controller.signal
    });
    if (response.status !== 200) {
      return false;
    }
    const payload = await response.json();
    return Boolean(payload && Array.isArray(payload.projects));
  } catch {
    return false;
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
    if (externalSignal) {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

function isSameEndpoint(urlA?: string, urlB?: string): boolean {
  if (!urlA || !urlB) return false;
  return urlA.replace(/\/+$/, '').toLowerCase() === urlB.replace(/\/+$/, '').toLowerCase();
}

async function resolveHostFromBroker(hostId: string, timeoutMs = BROKER_TIMEOUT_MS): Promise<{ url?: string; local_ip?: string } | null> {
  if (!hostId) return null;
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  try {
    const controller = new AbortController();
    timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    const response = await fetch(`${WORKER_BASE_URL}/resolve-host/${hostId}`, {
      signal: controller.signal
    });
    if (!response.ok) {
      return null;
    }
    const freshInfo = await response.json();
    return {
      url: typeof freshInfo?.url === 'string' ? freshInfo.url : undefined,
      local_ip: typeof freshInfo?.local_ip === 'string' ? freshInfo.local_ip : undefined,
    };
  } catch (err) {
    console.error(`[${hostId}] Registry resolution error:`, err);
    return null;
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
  }
}

async function raceLanAndWan(
  localBase: string | null,
  wanUrl: string | null,
  token: string,
  onWanFailedEarly?: () => void
): Promise<{ state: 'local' | 'wan'; url: string; latency: number } | null> {
  const hasLan = Boolean(localBase);
  const hasWan = Boolean(wanUrl && (!localBase || !isSameEndpoint(wanUrl, localBase)));

  if (!hasLan && !hasWan) {
    return null;
  }

  if (hasLan && !hasWan && localBase) {
    const start = Date.now();
    const ok = await testUrl(localBase, token, LAN_PROBE_TIMEOUT_MS);
    return ok ? { state: 'local', url: localBase, latency: Date.now() - start } : null;
  }

  if (!hasLan && hasWan && wanUrl) {
    const start = Date.now();
    const ok = await testUrl(wanUrl, token, WAN_PROBE_TIMEOUT_MS);
    return ok ? { state: 'wan', url: wanUrl, latency: Date.now() - start } : null;
  }

  const lanTarget = localBase as string;
  const wanTarget = wanUrl as string;
  const lanAbort = new AbortController();
  const wanAbort = new AbortController();
  const lanStart = Date.now();
  const wanStart = Date.now();

  return new Promise((resolve) => {
    let settled = false;
    let lanDone = false;
    let lanOk = false;
    let wanDone = false;
    let wanOk = false;
    let wanLatency = 0;
    let graceTimer: ReturnType<typeof setTimeout> | undefined;

    const finish = (result: { state: 'local' | 'wan'; url: string; latency: number } | null) => {
      if (settled) return;
      settled = true;
      if (graceTimer !== undefined) {
        clearTimeout(graceTimer);
        graceTimer = undefined;
      }
      if (result?.state === 'local') {
        wanAbort.abort();
      } else if (result?.state === 'wan') {
        lanAbort.abort();
      }
      resolve(result);
    };

    testUrl(lanTarget, token, LAN_PROBE_TIMEOUT_MS, lanAbort.signal).then((ok) => {
      lanDone = true;
      lanOk = ok;
      if (settled) return;
      if (ok) {
        finish({ state: 'local', url: lanTarget, latency: Date.now() - lanStart });
        return;
      }
      if (wanDone) {
        finish(wanOk ? { state: 'wan', url: wanTarget, latency: wanLatency } : null);
      }
    });

    testUrl(wanTarget, token, WAN_PROBE_TIMEOUT_MS, wanAbort.signal).then((ok) => {
      wanDone = true;
      wanOk = ok;
      wanLatency = Date.now() - wanStart;
      if (settled) return;
      if (ok) {
        if (lanDone && !lanOk) {
          finish({ state: 'wan', url: wanTarget, latency: wanLatency });
        } else if (!lanDone) {
          graceTimer = setTimeout(() => {
            finish({ state: 'wan', url: wanTarget, latency: wanLatency });
          }, LAN_PREFERENCE_GRACE_MS);
        }
        return;
      }
      if (lanDone && !lanOk) {
        finish(null);
      } else if (!lanDone) {
        onWanFailedEarly?.();
      }
    });
  });
}

export async function getActiveBaseUrlForServer(server: ServerNode, forceRefresh = false): Promise<string | null> {
  if (!server || !server.token) return null;

  if (cachedActiveBaseUrls[server.id] && !forceRefresh) {
    return cachedActiveBaseUrls[server.id];
  }

  const existingInFlight = inFlightBaseUrlResolutions[server.id];
  if (!forceRefresh && existingInFlight) {
    return existingInFlight;
  }

  const resolutionPromise = (async (): Promise<string | null> => {
    const port = server.port || 8080;
    const localBase = server.localIp ? `http://${server.localIp}:${port}` : null;
    let brokerPromise: Promise<{ url?: string; local_ip?: string } | null> | null = null;

    // 1. Probe LAN and stored WAN concurrently (with brief grace to prefer local LAN)
    const directWinner = await raceLanAndWan(
      localBase,
      server.url || null,
      server.token,
      () => {
        if (!brokerPromise && server.hostId) {
          brokerPromise = resolveHostFromBroker(server.hostId, BROKER_TIMEOUT_MS);
        }
      }
    );

    if (directWinner) {
      console.log(
        `[${server.name}] Routing via ${directWinner.state === 'local' ? 'Local LAN' : 'public WAN'}:`,
        directWinner.url
      );
      if (server.connectionState !== directWinner.state) {
        server.connectionState = directWinner.state;
        await saveServer(server, false);
      }
      cachedActiveBaseUrls[server.id] = directWinner.url;
      return directWinner.url;
    }

    // 2. Central Broker Resolution (handles rotated *.trycloudflare.com URLs or DHCP IP changes)
    console.log(`[${server.name}] Connection failed. Resolving host URL from broker...`);
    const freshInfo = await (brokerPromise || resolveHostFromBroker(server.hostId, BROKER_TIMEOUT_MS));
    if (freshInfo) {
      const freshUrl = freshInfo.url;
      const freshLocalIp = freshInfo.local_ip;
      const updatedLocalIp = freshLocalIp || server.localIp;
      const freshLocalBase = updatedLocalIp ? `http://${updatedLocalIp}:${port}` : null;

      const updatedServer: ServerNode = {
        ...server,
        url: freshUrl || server.url,
        localIp: updatedLocalIp,
      };

      const candidateLan = freshLocalIp && freshLocalIp !== server.localIp ? freshLocalBase : null;
      const candidateWan =
        updatedServer.url && !isSameEndpoint(updatedServer.url, freshLocalBase || undefined)
          ? updatedServer.url
          : null;

      const freshWinner = await raceLanAndWan(candidateLan, candidateWan, server.token);
      if (freshWinner) {
        console.log(
          `[${server.name}] Resolved & routed via ${freshWinner.state === 'local' ? 'updated Local LAN' : 'public WAN'}:`,
          freshWinner.url
        );
        updatedServer.connectionState = freshWinner.state;
        await saveServer(updatedServer, false);
        cachedActiveBaseUrls[server.id] = freshWinner.url;
        return freshWinner.url;
      }
    }

    server.connectionState = 'offline';
    await saveServer(server, false);
    delete cachedActiveBaseUrls[server.id];
    return null;
  })();

  inFlightBaseUrlResolutions[server.id] = resolutionPromise;
  try {
    return await resolutionPromise;
  } finally {
    if (inFlightBaseUrlResolutions[server.id] === resolutionPromise) {
      delete inFlightBaseUrlResolutions[server.id];
    }
  }
}

export async function pingServer(server: ServerNode): Promise<{ state: 'local' | 'wan' | 'offline'; latency?: number; activeUrl?: string }> {
  const port = server.port || 8080;
  const localBase = server.localIp ? `http://${server.localIp}:${port}` : null;
  let brokerPromise: Promise<{ url?: string; local_ip?: string } | null> | null = null;

  // 1. Parallel LAN + WAN check
  const directWinner = await raceLanAndWan(
    localBase,
    server.url || null,
    server.token,
    () => {
      if (!brokerPromise && server.hostId) {
        brokerPromise = resolveHostFromBroker(server.hostId, BROKER_TIMEOUT_MS);
      }
    }
  );
  if (directWinner) {
    server.connectionState = directWinner.state;
    server.latency = directWinner.latency;
    await saveServer(server, false);
    cachedActiveBaseUrls[server.id] = directWinner.url;
    return { state: directWinner.state, latency: directWinner.latency, activeUrl: directWinner.url };
  }

  // 2. Broker fallback so rotated Quick Tunnel URLs resolve during status checks too
  const freshInfo = await (brokerPromise || resolveHostFromBroker(server.hostId, BROKER_TIMEOUT_MS));
  if (freshInfo) {
    const freshUrl = freshInfo.url;
    const freshLocalIp = freshInfo.local_ip;
    const updatedLocalIp = freshLocalIp || server.localIp;
    const freshLocalBase = updatedLocalIp ? `http://${updatedLocalIp}:${port}` : null;

    const updatedServer: ServerNode = {
      ...server,
      url: freshUrl || server.url,
      localIp: updatedLocalIp,
    };

    const candidateLan = freshLocalIp && freshLocalIp !== server.localIp ? freshLocalBase : null;
    const candidateWan =
      updatedServer.url
      && !isSameEndpoint(updatedServer.url, freshLocalBase || undefined)
      && !isSameEndpoint(updatedServer.url, server.url)
        ? updatedServer.url
        : null;

    const freshWinner = await raceLanAndWan(candidateLan, candidateWan, server.token);
    if (freshWinner) {
      updatedServer.connectionState = freshWinner.state;
      updatedServer.latency = freshWinner.latency;
      await saveServer(updatedServer, false);
      cachedActiveBaseUrls[server.id] = freshWinner.url;
      return { state: freshWinner.state, latency: freshWinner.latency, activeUrl: freshWinner.url };
    }
  }

  server.connectionState = 'offline';
  server.latency = undefined;
  await saveServer(server, false);
  delete cachedActiveBaseUrls[server.id];
  return { state: 'offline' };
}

export async function pingAllServers(
  options?: { skipServerIds?: string[] }
): Promise<Record<string, { state: 'local' | 'wan' | 'offline'; latency?: number }>> {
  const skipSet = new Set(options?.skipServerIds || []);
  const servers = (await getSavedServers()).filter((s) => !skipSet.has(s.id));
  const results: Record<string, { state: 'local' | 'wan' | 'offline'; latency?: number }> = {};

  await Promise.allSettled(
    servers.map(async (server) => {
      const res = await pingServer(server);
      results[server.id] = { state: res.state, latency: res.latency };
    })
  );

  return results;
}

export async function getActiveBaseUrl(info?: ConnectionInfo | null, forceRefresh = false): Promise<string | null> {
  if (info) {
    // If info is passed explicitly, attempt lookup matching hostId or resolve directly
    const config = await getMultiServerConfig();
    const server = Object.values(config.servers).find(s => s.hostId === info.hostId);
    if (server) {
      return getActiveBaseUrlForServer(server, forceRefresh);
    }
    // Fallback info ServerNode
    const tempNode: ServerNode = {
      id: info.hostId,
      name: 'Temp Host',
      hostId: info.hostId,
      url: info.url,
      localIp: info.localIp,
      port: 8080,
      token: info.token || '',
      createdAt: Date.now(),
      lastActive: Date.now(),
      connectionState: 'offline',
    };
    return getActiveBaseUrlForServer(tempNode, forceRefresh);
  }

  const active = await getActiveServer();
  if (!active) return null;
  return getActiveBaseUrlForServer(active, forceRefresh);
}

/**
 * Task 2.3: apiCall & uploadMedia updated for Multi-Server Context
 */
export async function apiCall(endpoint: string, options: RequestInit = {}, targetServerId?: string): Promise<any> {
  const config = await getMultiServerConfig();
  const server = selectServerFromConfig(config, targetServerId);

  if (!server || !server.token) {
    throw new Error("No paired connection found for active server");
  }

  let baseUrl = await getActiveBaseUrlForServer(server);
  if (!baseUrl) {
    throw new Error(`Cannot reach server "${server.name}" (both LAN and Internet failed)`);
  }

  const headers = {
    ...options.headers,
    'Authorization': `Bearer ${server.token}`,
    'Content-Type': 'application/json',
    'Bypass-Tunnel-Reminder': 'true'
  };

  try {
    const response = await fetch(`${baseUrl}${endpoint}`, {
      ...options,
      headers
    });

    if (!response.ok) {
      if (response.status === 401) {
        console.warn(`[${server.name}] Received 401 Unauthorized - Token may be revoked or expired.`);
      }
      throw await createApiError(response);
    }

    return response.json();
  } catch (err) {
    if (options.signal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
      throw err;
    }
    const apiErr = err as Error & { status?: number; hasApiDetail?: boolean };
    const status = apiErr?.status;
    if (status !== undefined && status < 500 && (apiErr?.hasApiDetail || status === 401)) {
      throw err;
    }

    console.log(`[${server.name}] Request failed, retrying with forced fresh URL resolution...`, err);
    delete cachedActiveBaseUrls[server.id];
    baseUrl = await getActiveBaseUrlForServer(server, true);
    if (!baseUrl) {
      throw new Error(`Cannot reach server "${server.name}" after retry`);
    }

    const response = await fetch(`${baseUrl}${endpoint}`, {
      ...options,
      headers
    });

    if (!response.ok) {
      if (response.status === 401) {
        console.warn(`[${server.name}] Received 401 Unauthorized on retry`);
      }
      throw await createApiError(response);
    }

    return response.json();
  }
}

async function uploadMediaToBaseUrl(baseUrl: string, token: string, uri: string, filename: string, conversationId: string) {
  const uploadUrl = `${baseUrl}/api/upload-media?conversation_id=${encodeURIComponent(conversationId)}&filename=${encodeURIComponent(filename)}`;
  const file = new File(uri);
  const response = await file.upload(uploadUrl, {
    httpMethod: 'POST',
    uploadType: UploadType.BINARY_CONTENT,
    mimeType: 'application/octet-stream',
    headers: {
      'Authorization': `Bearer ${token}`,
      'Content-Type': 'application/octet-stream',
      'Bypass-Tunnel-Reminder': 'true'
    }
  });

  if (response.status < 200 || response.status >= 300) {
    throw new Error(`Upload failed: ${response.status}`);
  }

  return JSON.parse(response.body);
}

export async function uploadMedia(uri: string, filename: string, conversationId: string, targetServerId?: string): Promise<any> {
  const config = await getMultiServerConfig();
  const server = selectServerFromConfig(config, targetServerId);

  if (!server || !server.token) {
    throw new Error("No paired connection found");
  }

  let baseUrl = await getActiveBaseUrlForServer(server);
  if (!baseUrl) {
    throw new Error(`Cannot reach server "${server.name}" (both LAN and Internet failed)`);
  }

  try {
    return await uploadMediaToBaseUrl(baseUrl, server.token, uri, filename, conversationId);
  } catch (err) {
    console.log(`[${server.name}] Media upload failed, retrying with fresh base URL resolution...`, err);
    delete cachedActiveBaseUrls[server.id];
    baseUrl = await getActiveBaseUrlForServer(server, true);
    if (!baseUrl) {
      throw new Error(`Cannot reach server "${server.name}" after retry`);
    }
    return uploadMediaToBaseUrl(baseUrl, server.token, uri, filename, conversationId);
  }
}
