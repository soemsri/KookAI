# DGX Spark ×2 · DeepSeek-V4.1-Flash-1214 as a second local endpoint

KookAI can expose the DGX Spark model **`DeepSeek-V4.1-Flash-1214`** to the Web and
mobile clients alongside the existing Local LLM endpoint (for example Qwen4 on
`192.168.1.193:8080`). The model is discovered and used through the same `local`
catalog provider the mobile app already supports, so no catalog schema change or
new mobile provider is required.

## Why KookAI owns the tunnel

The DGX model API only listens on the DGX head loopback (`127.0.0.1:8888`). The
desktop launcher (`reports/dgx1214-20261216/desktop.py`) forwards it to Windows
`127.0.0.1:18888` only while the desktop harness is open. KookAI therefore runs
its own SSH forward on an **ephemeral loopback port**:

- The same verified key auth and `known_hosts` file as the launcher are used
  (`BatchMode=yes`, `StrictHostKeyChecking=yes`); no password or new credential
  is introduced.
- The remote command mirrors the launcher: it checks that the install status
  ends with `ready`, prints the API key from `~/dgx1214-run/state/api-key`, then
  keeps the session open (`exec cat >/dev/null`) until KookAI closes stdin.
- The API key stays in KookAI process memory only. It is never written to
  `.env`, logged, returned by an API, or included in tunnel diagnostics.
- `ping` is not used for readiness; the manager performs an authenticated
  `GET /v1/models` health check and requires the configured model id to be
  present before advertising it.
- When the SSH process dies or config changes, the manager reconnects with
  backoff (1, 2, 4, 8, 15 s cap). When the endpoint is disabled it disconnects
  and idles. On shutdown (and when stdin closes) the remote `cat` exits, so no
  tunnel survives the KookAI process.

The launcher tunnel on `18888` and KookAI's tunnel are independent processes;
the mobile app keeps working after the desktop harness is closed as long as the
KookAI server and the DGX model service are running.

## Configuration (`.env`)

```dotenv
KOOKAI_DGX1214_ENABLED=1
KOOKAI_DGX1214_SSH_HOST=super@192.168.1.200
KOOKAI_DGX1214_MODEL=DeepSeek-V4.1-Flash-1214-Uncensored
```

| Key | Default | Meaning |
| --- | --- | --- |
| `KOOKAI_DGX1214_ENABLED` | off | Enables the extra local endpoint. Also requires `KOOKAI_DGX1214_SSH_HOST`. |
| `KOOKAI_DGX1214_SSH_HOST` | *(required)* | SSH target of the DGX head (`user@host`). |
| `KOOKAI_DGX1214_KNOWN_HOSTS` | `%LOCALAPPDATA%\KookAI\DGX1214\known_hosts` | Verified host keys written by the DGX launcher. |
| `KOOKAI_DGX1214_REMOTE_API` | `127.0.0.1:8888` | Model API as seen from the head. |
| `KOOKAI_DGX1214_REMOTE_STATE_DIR` | `~/dgx1214-run` | Run directory containing `install.status` and `state/api-key`. |
| `KOOKAI_DGX1214_MODEL` | `DeepSeek-V4.1-Flash-1214` | Model id that must be advertised by `/v1/models` before connecting. |
| `KOOKAI_DGX1214_LOCAL_PORT` | `0` | Loopback port; `0` picks a free ephemeral port so it never collides with the launcher's `18888` or a stale tunnel. |
| `KOOKAI_DGX1214_API_KEY` | unset | Optional override; skips the SSH key fetch (still health-checks). |
| `KOOKAI_DGX1214_SSH` | OpenSSH `ssh.exe` / `ssh` | Optional explicit SSH executable path. |
| `KOOKAI_DGX1214_DSH_*` | unset | Per-endpoint overrides mapped to the matching `KOOKAI_DSH_*` setting, e.g. `KOOKAI_DGX1214_DSH_REASONING_EFFORT=high`. |

`KOOKAI_DGX1214_*` keys hot-reload with the rest of the local settings when
`.env` changes; a config change restarts the tunnel. `KOOKAI_LOCAL_LLM_URL` and
all existing Local LLM settings keep their current meaning for the primary
endpoint.

## Catalog and routing

- `GET /api/models?include_local=true` returns the cloud catalog plus local
  models from **both** endpoints, each tagged with a non-secret
  `local_endpoint` (`"primary"` or `"dgx1214"`). The model id and label rules are
  unchanged: `local-<sha256(raw_id)[:12]>`, `"<raw id> (Local)"`, provider and
  usage bucket `local`.
- `GET /api/models` without `include_local` still hides every `local` model, so
  older clients keep working and keep rejecting nothing.
- `POST /api/local/connect` reports models from both endpoints and lists the
  DGX model in the Local LLM card.
- Chat routes per model: `local_endpoint="dgx1214"` resolves the live tunnel
  URL/key; everything else uses `KOOKAI_LOCAL_LLM_URL` / `KOOKAI_LOCAL_LLM_API_KEY`.
  A DGX model request while the tunnel is down fails locally (no cloud failover),
  matching the existing local-provider contract.
- The DeepSeek Harness profile for the DGX endpoint is generated per request
  from the verified cluster overlay values in
  `%LOCALAPPDATA%\KookAI\DGX1214\cluster.patch.yml`:
  - `thinkingFormat: chat-template` with `chatTemplateKwargs.enable_thinking`
    plus `reasoning_effort` (omitted when off), and
    `requiresReasoningContentOnAssistantMessages: true`;
  - `maxTokensField: max_tokens`, `supportsDeveloperRole: false`;
  - context window `1048576`, default max tokens `32768`, cache retention `long`,
    timeout `2400000` ms, stream idle timeout `1800000` ms, image limits
    `41943040` bytes / `50` images, retries `2`;
  - `read_image` vision input on the model entry.
  Generic `KOOKAI_DSH_*` values tuned for Qwen4 (thinking format, context window,
  retry count) do **not** leak into the DGX endpoint; compaction, tool-prune,
  reasoning effort and `KOOKAI_LOCAL_VISION`/`KOOKAI_LOCAL_THINKING` remain shared
  unless overridden with `KOOKAI_DGX1214_DSH_*`.

## Mobile usage

KookAI mobile **1.0.7+** already requests `/api/models?include_local=true` and
maps `provider: "local"` models (including `thinking`) without a schema change;
the 2026-12-06 release APK contains that support. After the server restart the
model picker lists both `Qwen4-… (Local)` and `DeepSeek-V4.1-Flash-1214 (Local)`.
Select it, optionally toggle **Settings → Thinking** (`Local Thinking` label
once the rebuilt APK is installed), and send.

Source-only mobile polish included in this change: the prompt-bar **Thinking**
switch now renders for local thinking-capable models (previously only in
Settings), and the Settings heading reads **Local Thinking** for them. The
currently installed 1.0.7 APK keeps the Settings switch; installing the polish
requires rebuilding the APK (not done here; no Android device was attached).

## Operations and verification

```powershell
# Restart KookAI after changing code or .env (or set the keys and let .env hot-reload)
run_server.bat

# Live verification (uses the same HTTP paths as the mobile app)
.\venv\Scripts\python.exe reports\dgx1214-20261216\verify-kookai-mobile.py

# Mobile catalog + Thinking-control harness (compiles the real modelCatalog.ts,
# extracts the real ChatScreen gate/heading, and checks the live catalog)
node mobile\tests\modelCatalogLocal.test.js                    # deterministic fixtures: 13/13
node mobile\tests\modelCatalogLocal.test.js --live --require-dgx  # live + DGX present: 17/17

# Backend gates (run from the repo root)
.\venv\Scripts\python.exe -m pytest tests/ -q
```

Expected health signals:

- `POST /api/local/connect` returns `status: "ready"` with both local models.
- The DGX model appears in `/api/models?include_local=true` with
  `local_endpoint: "dgx1214"`, `thinking: true`, `vision: true`.
- A DGX chat task completes with `provider: "local"`, `model: "local-<digest>"`;
  workspace tool calls (e.g. `read`) and `read_image` work through DSH.
- The tunnel is a separate `ssh.exe` child of the KookAI server process on an
  ephemeral `127.0.0.1:<port>` forward; the launcher's `18888` tunnel is not used.

Warnings and non-secret tunnel diagnostics go to the server log. If the head is
down, the model service is not ready, the SSH key/host key is missing, or the
model id does not match, the DGX endpoint simply disappears from the catalog
while the primary local endpoint and all cloud providers continue to work;
the manager retries in the background.

### Verified on 2026-12-17 (live, after restarting the server with the DGX endpoint enabled)

- Catalog: `/api/models?include_local=true` → 121 models, local = 2:
  `local-1a1fe9b4d3da` `Qwen4-35B-A3B-Uncensored (Local)` (`local_endpoint: primary`)
  and `local-5f3b9dd69de0` `DeepSeek-V4.1-Flash-1214 (Local)` (`local_endpoint: dgx1214`,
  `thinking: true`, `vision: true`). Legacy `/api/models` contained 0 local models;
  `/api/local/connect` returned `ready` with both labels.
- DGX tasks through `POST /api/chat-tasks` (the mobile path): thinking on → `pong`
  (16.1 s); thinking off → `pong` (16.1 s); tool use → `read` called on a marker file,
  exact token returned (16.1 s); vision → uploaded PNG, `read_image` called, `Red`
  (12.1 s); Qwen4 primary regression → `pong` (40.4 s). All returned
  `provider: "local"` and the matching model id.
- Tunnel: KookAI-owned `ssh.exe` child of the KookAI server on ephemeral loopback
  port (observed `58025`, then `61205` after a reconnect), forwarding
  `127.0.0.1:8888` on `super@192.168.1.200`; launcher tunnel on `18888` untouched.
- Hot reload/rollback: setting `KOOKAI_DGX1214_ENABLED=0` in `.env` + a catalog
  fetch removed the DGX model and tore down the KookAI tunnel within seconds;
  setting it back to `1` reconnected with a new ephemeral port and the model
  reappeared; a chat task through the reconnected tunnel answered `pong`.
- Mobile harness: 13/13 fixture checks and 17/17 live checks with `--require-dgx`
  (real `isModelCatalog` accepts the 121-model catalog and maps both local models;
  the prompt-bar Thinking gate and `Local Thinking` heading are verified from the
  real `ChatScreen.tsx` expressions; 119 non-local models keep their old behavior).
- Backend suite: 392 passed, 1 failed (pre-existing
  `tests/test_local_backend.py::LocalChatIntegrationTests::test_cancellation_interrupts_a_waiting_http_response`),
  83 subtests passed; no new SSH process appeared during the suite (`tests/conftest.py`
  pins `KOOKAI_DGX1214_ENABLED=0`). Mobile `npx tsc --noEmit` is clean.

Not exercised here: actual Android rendering/tap on a phone (no adb device
attached; no APK rebuild), and tunneling with the DGX head powered off (the SSH
failure path is covered by unit tests only). The launcher tunnel was deliberately
not killed because the running desktop harness session depends on it; KookAI's
independence is evidenced by the separate `ssh.exe` child + ephemeral port +
the disable/reconnect test above, not by closing the launcher.

## Rollback

- Runtime off: remove `KOOKAI_DGX1214_ENABLED=1` (and host) from `.env` and
  restart KookAI; the manager disconnects its tunnel and both local endpoints
  return to the previous single-endpoint behavior.
- Code rollback: stop KookAI, restore `main.py`, `local_backend.py`,
  `dsh_backend.py` from the pre-change backup (or revert these edits), remove
  `dgx1214_backend.py` / `tests/test_dgx1214_backend.py` /
  `tests/test_dgx1214_routing.py` / `tests/conftest.py`, and restart.
- No remote DGX state is modified by KookAI; the tunnel only forwards TCP to the
  existing model API and reads the key/readiness files the launcher already
  reads.
