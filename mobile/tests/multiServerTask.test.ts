declare const require: any;
declare const process: any;

// Memory store for mocking expo-secure-store
const mockSecureStore: Record<string, string> = {};

// Mock fetch for testing
const mockFetchResponses: Record<string, any> = {};
let deadTunnelAlive = true;
const probeLog: string[] = [];
const endpointDelayMs: Record<string, number> = {};

function waitWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (!ms) return Promise.resolve();
  if (signal?.aborted) {
    const err = new Error('Aborted');
    err.name = 'AbortError';
    return Promise.reject(err);
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      const err = new Error('Aborted');
      err.name = 'AbortError';
      reject(err);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

(globalThis as any).fetch = async (url: string, options: any = {}) => {
  probeLog.push(url);
  for (const [pattern, delayMs] of Object.entries(endpointDelayMs)) {
    if (url.includes(pattern)) {
      await waitWithSignal(delayMs, options?.signal);
    }
  }
  if (url.includes('/resolve-host/')) {
    const hostId = url.split('/resolve-host/')[1];
    if (mockFetchResponses[`resolve:${hostId}`]) {
      return {
        ok: true,
        status: 200,
        json: async () => mockFetchResponses[`resolve:${hostId}`]
      };
    }
  }

  if (url.includes('/api/projects')) {
    const tokenHeader = options?.headers?.['Authorization'] || '';
    if (tokenHeader.includes('invalid_token')) {
      return {
        ok: false,
        status: 401,
        statusText: 'Unauthorized',
        json: async () => ({ detail: 'Token invalid or expired' })
      };
    }
    if (url.includes('192.168.1.77')) {
      // Simulate captive portal or unrelated service returning 200 HTML
      return {
        ok: true,
        status: 200,
        json: async () => {
          throw new SyntaxError('Unexpected token < in JSON');
        }
      };
    }
    if (url.includes('dead-tunnel.trycloudflare.com') && !deadTunnelAlive) {
      return {
        ok: false,
        status: 404,
        statusText: 'Not Found',
        json: async () => {
          throw new SyntaxError('Unexpected token < in JSON');
        }
      };
    }
    if (url.includes('192.168.1.99') || url.includes('offline-server.com')) {
      throw new Error('Network error / connection refused');
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ projects: ['agy', 'kookai-mobile'] })
    };
  }

  if (url.includes('/api/non-json-404')) {
    if (url.includes('dead-tunnel.trycloudflare.com')) {
      return {
        ok: false,
        status: 404,
        statusText: 'Not Found',
        json: async () => {
          throw new SyntaxError('Unexpected token < in JSON');
        }
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ recovered: true })
    };
  }

  if (url.includes('/api/usage-limits')) {
    return {
      ok: false,
      status: 404,
      statusText: 'Not Found',
      json: async () => ({ detail: 'Usage profile not found' })
    };
  }

  return {
    ok: true,
    status: 200,
    json: async () => ({})
  };
};

// Mock expo-secure-store and expo-file-system
mockExpoSecureStore();

function mockExpoSecureStore() {
  const Module = require('module');
  const originalRequire = Module.prototype.require;

  Module.prototype.require = function (request: string) {
    if (request === 'expo-secure-store') {
      return {
        getItemAsync: async (key: string) => mockSecureStore[key] || null,
        setItemAsync: async (key: string, value: string) => {
          mockSecureStore[key] = value;
        },
        deleteItemAsync: async (key: string) => {
          delete mockSecureStore[key];
        }
      };
    }
    if (request === 'expo-file-system') {
      return {
        File: class MockFile {
          constructor(public uri: string) {}
          upload = async () => ({ status: 200, body: JSON.stringify({ ok: true }) });
        },
        UploadType: { BINARY_CONTENT: 'BINARY_CONTENT' }
      };
    }
    return originalRequire.apply(this, arguments);
  };
}

async function runTests() {
  console.log("=== Running Multi-Server Task Tests ===");

  const api = require('../utils/api');

  // Test 6.1: Data Migration (Legacy Single-Server -> Multi-Server)
  console.log("Testing Task 1.2: Data Migration...");
  mockSecureStore['host_id'] = 'host_legacy_123';
  mockSecureStore['url'] = 'https://legacy-tunnel.trycloudflare.com';
  mockSecureStore['local_ip'] = '192.168.1.50';
  mockSecureStore['auth_token'] = 'token_legacy_abc';

  const migratedConfig = await api.migrateLegacyConnection();
  if (migratedConfig.activeServerId !== 'host_legacy_123') {
    throw new Error(`Migration failed: expected activeServerId host_legacy_123, got ${migratedConfig.activeServerId}`);
  }
  if (!migratedConfig.servers['host_legacy_123']) {
    throw new Error('Migration failed: legacy server not stored');
  }
  if (migratedConfig.servers['host_legacy_123'].name !== 'Primary Host') {
    throw new Error('Migration failed: server name should default to "Primary Host"');
  }
  if (mockSecureStore['host_id']) {
    throw new Error('Migration failed: legacy keys were not cleaned up');
  }
  console.log("✓ Task 1.2 Data Migration test passed!");

  // Test 6.2: Storage Helpers (saveServer, getSavedServers, updateServerAlias, removeServer)
  console.log("Testing Task 1.3: Storage Helpers...");

  const server2: any = {
    id: 'host_office_456',
    name: 'Office Desktop',
    hostId: 'host_office_456',
    url: 'https://office-tunnel.trycloudflare.com',
    localIp: '192.168.1.88',
    port: 8080,
    token: 'token_office_789',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };

  await api.saveServer(server2, false);
  const savedServers = await api.getSavedServers();
  if (savedServers.length !== 2) {
    throw new Error(`Expected 2 saved servers, got ${savedServers.length}`);
  }

  // Update alias name
  await api.updateServerAlias('host_office_456', 'Office Workstation');
  const activeOffice = (await api.getSavedServers()).find((s: any) => s.id === 'host_office_456');
  if (activeOffice?.name !== 'Office Workstation') {
    throw new Error(`Update alias failed: expected "Office Workstation", got "${activeOffice?.name}"`);
  }
  console.log("✓ Task 1.3 Storage Helpers test passed!");

  // Test 6.3: Per-Server Routing & Health Ping
  console.log("Testing Phase 2: Per-Server Active URL Resolution & Ping...");
  const pingRes = await api.pingServer(server2);
  if (pingRes.state !== 'local' && pingRes.state !== 'wan') {
    throw new Error(`Expected active ping state local or wan, got ${pingRes.state}`);
  }

  const pingAllRes = await api.pingAllServers();
  if (!pingAllRes['host_office_456']) {
    throw new Error('pingAllServers failed to return results for host_office_456');
  }

  // Test WAN Broker Fallback when LAN and cached Quick Tunnel URL are unreachable
  mockFetchResponses['resolve:host_remote_wan'] = {
    url: 'https://fresh-rotated.trycloudflare.com',
    local_ip: '192.168.1.99'
  };
  const remoteWanServer: any = {
    id: 'host_remote_wan',
    name: 'Remote WAN Host',
    hostId: 'host_remote_wan',
    url: 'https://offline-server.com',
    localIp: '192.168.1.99',
    port: 8080,
    token: 'token_remote_wan',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  await api.saveServer(remoteWanServer, false);
  const wanPingRes = await api.pingServer(remoteWanServer);
  if (wanPingRes.state !== 'wan' || wanPingRes.activeUrl !== 'https://fresh-rotated.trycloudflare.com') {
    throw new Error(`Expected pingServer broker fallback to resolve WAN URL, got ${JSON.stringify(wanPingRes)}`);
  }

  // Test server originally paired while tunnel was down (server.url == local LAN IP) resolves fresh WAN URL
  const lanPairedServer: any = {
    id: 'host_lan_paired',
    name: 'LAN Paired Host',
    hostId: 'host_lan_paired',
    url: 'http://192.168.1.99:8080',
    localIp: '192.168.1.99',
    port: 8080,
    token: 'token_lan_paired',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  mockFetchResponses['resolve:host_lan_paired'] = {
    url: 'https://lan-upgraded.trycloudflare.com',
    local_ip: '192.168.1.99'
  };
  await api.saveServer(lanPairedServer, false);
  const resolvedWanUrl = await api.getActiveBaseUrlForServer(lanPairedServer, true);
  if (resolvedWanUrl !== 'https://lan-upgraded.trycloudflare.com') {
    throw new Error(`Expected getActiveBaseUrlForServer to upgrade LAN-paired URL via broker, got ${resolvedWanUrl}`);
  }
  await api.removeServer('host_remote_wan');
  await api.removeServer('host_lan_paired');
  console.log("✓ Phase 2 Dynamic Routing & Ping tests passed!");

  // Test 6.4: Active Server switching & Token Isolation in apiCall
  console.log("Testing Phase 5: Token & Context Isolation in apiCall...");
  await api.setActiveServerId('host_office_456');
  const activeServer = await api.getActiveServer();
  if (activeServer?.id !== 'host_office_456') {
    throw new Error(`setActiveServerId failed: expected host_office_456, got ${activeServer?.id}`);
  }

  const projectsResponse = await api.apiCall('/api/projects');
  if (!Array.isArray(projectsResponse.projects)) {
    throw new Error('apiCall failed: projects array missing');
  }

  // Test removal
  await api.removeServer('host_legacy_123');
  const remainingServers = await api.getSavedServers();
  if (remainingServers.length !== 1 || remainingServers[0].id !== 'host_office_456') {
    throw new Error('removeServer failed to remove legacy server correctly');
  }
  console.log("✓ Phase 5 Token & Context Isolation test passed!");

  // Test 6.5: Captive portal / non-JSON 200 on LAN falls through to WAN/broker
  console.log("Testing non-JSON 200 rejection in testUrl and concurrent pingAllServers lock...");
  const captiveLanServer: any = {
    id: 'host_captive_lan',
    name: 'Captive LAN Host',
    hostId: 'host_captive_lan',
    url: 'https://valid-wan.trycloudflare.com',
    localIp: '192.168.1.77',
    port: 8080,
    token: 'token_captive_lan',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  await api.saveServer(captiveLanServer, false);
  const captiveResolved = await api.getActiveBaseUrlForServer(captiveLanServer, true);
  if (captiveResolved !== 'https://valid-wan.trycloudflare.com') {
    throw new Error(`Expected non-JSON 200 LAN response to fall through to WAN, got ${captiveResolved}`);
  }

  // Concurrent pingAllServers must not lose any server or revert activeServerId
  await api.setActiveServerId('host_office_456');
  const concurrentResults = await api.pingAllServers();
  if (!concurrentResults['host_office_456'] || !concurrentResults['host_captive_lan']) {
    throw new Error('pingAllServers missing concurrent results');
  }
  const activeAfterConcurrentPing = await api.getActiveServer();
  if (activeAfterConcurrentPing?.id !== 'host_office_456') {
    throw new Error(`Expected activeServerId to remain host_office_456, got ${activeAfterConcurrentPing?.id}`);
  }

  // Test invalidateCachedBaseUrl
  api.invalidateCachedBaseUrl('host_captive_lan');
  const postInvalidate = await api.getActiveBaseUrlForServer(captiveLanServer, false);
  if (postInvalidate !== 'https://valid-wan.trycloudflare.com') {
    throw new Error(`Expected fresh resolution after invalidateCachedBaseUrl, got ${postInvalidate}`);
  }

  // Test non-JSON 404 in apiCall triggers forced refresh while JSON 404 fails fast
  mockFetchResponses['resolve:host_nonjson_404'] = {
    url: 'https://live-tunnel.trycloudflare.com',
    local_ip: '192.168.1.99'
  };
  const nonJsonServer: any = {
    id: 'host_nonjson_404',
    name: 'Non-JSON 404 Host',
    hostId: 'host_nonjson_404',
    url: 'https://dead-tunnel.trycloudflare.com',
    localIp: '192.168.1.99',
    port: 8080,
    token: 'token_nonjson',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  await api.saveServer(nonJsonServer, true);
  // First cache dead-tunnel.trycloudflare.com while it is alive, then simulate tunnel rotation
  deadTunnelAlive = true;
  await api.getActiveBaseUrlForServer(nonJsonServer, true);
  deadTunnelAlive = false;
  const recoveredPayload = await api.apiCall('/api/non-json-404');
  if (!recoveredPayload?.recovered) {
    throw new Error(`Expected non-JSON 404 to trigger broker refresh and recover, got ${JSON.stringify(recoveredPayload)}`);
  }

  let json404Error: any = null;
  try {
    await api.apiCall('/api/usage-limits');
  } catch (err) {
    json404Error = err;
  }
  if (!json404Error || json404Error.status !== 404 || !/Usage profile not found/.test(json404Error.message)) {
    throw new Error(`Expected JSON 404 to fail fast with API detail, got ${json404Error}`);
  }

  await api.removeServer('host_captive_lan');
  await api.removeServer('host_nonjson_404');
  console.log("✓ Phase 6 hardening tests passed!");

  // Test 6.6: Parallel LAN/WAN probing, LAN preference grace, coalescing, and skipServerIds
  console.log("Testing Phase 7: Parallel LAN/WAN race, coalescing, and skipServerIds...");

  // 1) Stalled LAN (1500ms) + fast WAN (30ms) resolves WAN in < 600ms
  endpointDelayMs['192.168.1.201'] = 1500;
  endpointDelayMs['fast-wan-race.trycloudflare.com'] = 30;
  const stalledLanServer: any = {
    id: 'host_stalled_lan',
    name: 'Stalled LAN Host',
    hostId: 'host_stalled_lan',
    url: 'https://fast-wan-race.trycloudflare.com',
    localIp: '192.168.1.201',
    port: 8080,
    token: 'token_stalled_lan',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  await api.saveServer(stalledLanServer, false);
  const tRaceStart = Date.now();
  const raceWinner = await api.getActiveBaseUrlForServer(stalledLanServer, true);
  const raceElapsed = Date.now() - tRaceStart;
  if (raceWinner !== 'https://fast-wan-race.trycloudflare.com') {
    throw new Error(`Expected WAN winner when LAN stalls, got ${raceWinner}`);
  }
  if (raceElapsed >= 600) {
    throw new Error(`Expected parallel WAN fallback < 600ms, took ${raceElapsed}ms`);
  }
  delete endpointDelayMs['192.168.1.201'];
  delete endpointDelayMs['fast-wan-race.trycloudflare.com'];

  // 2) Fast LAN (25ms) + slightly faster WAN (5ms) still prefers LAN within grace window
  endpointDelayMs['192.168.1.202'] = 25;
  endpointDelayMs['wan-prefer-lan.trycloudflare.com'] = 5;
  const preferLanServer: any = {
    id: 'host_prefer_lan',
    name: 'Prefer LAN Host',
    hostId: 'host_prefer_lan',
    url: 'https://wan-prefer-lan.trycloudflare.com',
    localIp: '192.168.1.202',
    port: 8080,
    token: 'token_prefer_lan',
    createdAt: Date.now(),
    lastActive: Date.now(),
    connectionState: 'offline'
  };
  await api.saveServer(preferLanServer, false);
  const lanWinner = await api.getActiveBaseUrlForServer(preferLanServer, true);
  if (lanWinner !== 'http://192.168.1.202:8080') {
    throw new Error(`Expected LAN preference grace to pick LAN, got ${lanWinner}`);
  }
  delete endpointDelayMs['192.168.1.202'];
  delete endpointDelayMs['wan-prefer-lan.trycloudflare.com'];

  // 3) Concurrent apiCall() calls on cold cache coalesce into a single URL probe per endpoint
  api.invalidateCachedBaseUrl('host_prefer_lan');
  await api.setActiveServerId('host_prefer_lan');
  endpointDelayMs['192.168.1.202'] = 40;
  endpointDelayMs['wan-prefer-lan.trycloudflare.com'] = 40;
  probeLog.length = 0;
  await Promise.all([
    api.apiCall('/api/chat-history'),
    api.apiCall('/api/harness/profiles'),
  ]);
  const lanProbes = probeLog.filter((u) => u.includes('192.168.1.202:8080/api/projects'));
  if (lanProbes.length !== 1) {
    throw new Error(`Expected concurrent apiCall to coalesce into 1 LAN probe, saw ${lanProbes.length}`);
  }
  delete endpointDelayMs['192.168.1.202'];
  delete endpointDelayMs['wan-prefer-lan.trycloudflare.com'];

  // 4) pingAllServers({ skipServerIds }) skips the specified server ID
  probeLog.length = 0;
  const skipResults = await api.pingAllServers({ skipServerIds: ['host_prefer_lan'] });
  if (skipResults['host_prefer_lan']) {
    throw new Error('Expected host_prefer_lan to be skipped in pingAllServers');
  }
  if (probeLog.some((u) => u.includes('192.168.1.202'))) {
    throw new Error('Expected skipped server not to be probed');
  }

  await api.removeServer('host_stalled_lan');
  await api.removeServer('host_prefer_lan');
  console.log("✓ Phase 7 parallel probe, coalescing, and skip tests passed!");

  console.log("=== ALL MULTI-SERVER TESTS PASSED SUCCESSFULLY! 🎉 ===");
}

runTests().catch((err) => {
  console.error("Test execution failed:", err);
  process.exit(1);
});
