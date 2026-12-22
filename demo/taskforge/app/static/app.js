/* TaskForge frontend — vanilla JS, no build step, no external deps.
 *
 * API contract (matches demo/taskforge/app/schemas.py + routers):
 *   POST /api/auth/register {username,password}        -> {id,username}
 *   POST /api/auth/login    {username,password}        -> {access_token,token_type}
 *   GET  /api/auth/me                                    -> {id,username}
 *   GET/POST /api/projects                               -> ProjectOut[] / {name,description}
 *   GET  /api/projects/{id}/tasks?page&per_page&status&priority&tag&sort -> TaskPage
 *   POST/PATCH/DELETE /api/projects/{id}/tasks[/{tid}]  (PATCH requires version)
 *   GET/POST /api/projects/{id}/members                  -> MemberOut[] / {username,role}
 *   PATCH/DELETE /api/projects/{id}/members/{user_id}
 *   WS /ws/projects/{id}?token=<jwt>  events: task.created|task.updated|task.deleted
 */
"use strict";

// ---------- constants (must mirror the backend) ----------
const STATUSES = ["todo", "in_progress", "done"];
const PRIORITIES = ["low", "med", "high"];
const TOKEN_KEY = "taskfor…oken";

// ---------- state ----------
const S = {
  token: localStorage.getItem(TOKEN_KEY) || "",
  user: null,          // {id, username}
  projects: [],        // ProjectOut[]
  project: null,       // selected ProjectOut (has my_role)
  members: [],         // MemberOut[]
  tasks: [],           // TaskOut[] (current page)
  page: { page: 1, pages: 1, total: 0 },
  ws: null,
  wsTries: 0,
  wsTimer: null,
  refetchTimer: null,
  editingTask: null,   // TaskOut | null (create when null)
};

// ---------- tiny helpers ----------
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function toast(msg, kind = "info", ms = 4200) {
  const box = $("#toasts");
  const t = el("div", { class: `toast ${kind}`, text: msg });
  box.appendChild(t);
  setTimeout(() => t.remove(), ms);
}

function canWrite() {
  return S.project && (S.project.my_role === "owner" || S.project.my_role === "editor");
}
function isOwner() {
  return S.project && S.project.my_role === "owner";
}

// ISO datetime from the API (e.g. "2026-06-01T12:00:00+00:00") -> local
// "YYYY-MM-DDTHH:MM" for <input type="datetime-local">.
function isoToLocalInput(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return "";
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
}

function fmtDue(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  return d.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function isOverdue(iso) {
  if (!iso) return false;
  const d = new Date(iso);
  return !isNaN(d) && d.getTime() < Date.now();
}

function memberName(userId) {
  const m = S.members.find((x) => x.user_id === userId);
  return m ? m.username : null;
}

// ---------- API wrapper ----------
async function api(path, { method = "GET", body = null, silent401 = false, quiet = false } = {}) {
  const headers = { Accept: "application/json" };
  if (S.token) headers["Authorization"] = `Bearer ${S.token}`;
  if (body !== null) headers["Content-Type"] = "application/json";
  let res;
  try {
    res = await fetch(path, {
      method,
      headers,
      body: body === null ? null : JSON.stringify(body),
    });
  } catch (networkErr) {
    toast("Network error — is the server running?", "err");
    return { ok: false, status: 0, data: null };
  }
  if (res.status === 204) return { ok: true, status: 204, data: null };

  let data = null;
  const ctype = res.headers.get("content-type") || "";
  if (ctype.includes("application/json")) {
    data = await res.json();
  } else {
    try { data = await res.text(); } catch (_) { /* ignore */ }
  }

  if (!res.ok) {
    const detail = data && typeof data === "object" && data.detail !== undefined
      ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))
      : `HTTP ${res.status}`;
    if (res.status === 401 && !silent401) {
      toast("Session expired — please log in again", "err");
      logout(true);
    } else if (!quiet) {
      toast(`${method} ${path} → ${res.status}: ${detail}`, res.status >= 500 ? "err" : "info");
    }
    return { ok: false, status: res.status, data };
  }
  return { ok: true, status: res.status, data };
}

// ---------- views ----------
function showAuth() {
  $("#view-auth").classList.remove("hidden");
  $("#view-app").classList.add("hidden");
}
function showApp() {
  $("#view-auth").classList.add("hidden");
  $("#view-app").classList.remove("hidden");
}

// ---------- auth ----------
function setAuthTab(login) {
  $("#tab-login").classList.toggle("active", login);
  $("#tab-register").classList.toggle("active", !login);
  $("#form-login").classList.toggle("hidden", !login);
  $("#form-register").classList.toggle("hidden", login);
  $("#auth-error").classList.add("hidden");
}

async function handleAuthForm(e, mode) {
  e.preventDefault();
  const form = e.target;
  const username = form.username.value.trim();
  const password = form.password.value;
  const errBox = $("#auth-error");
  errBox.classList.add("hidden");

  if (mode === "register") {
    const r = await api("/api/auth/register", { method: "POST", body: { username, password }, silent401: true });
    if (!r.ok) {
      errBox.textContent = r.status === 409 ? "Username already taken / ชื่อผู้ใช้นี้ถูกใช้แล้ว" : `Register failed (${r.status})`;
      errBox.classList.remove("hidden");
      return;
    }
    toast("Account created — logging in…", "ok");
  }
  const r2 = await api("/api/auth/login", { method: "POST", body: { username, password }, silent401: true });
  if (!r2.ok) {
    errBox.textContent = r2.status === 401 ? "Invalid username or password" : `Login failed (${r2.status})`;
    errBox.classList.remove("hidden");
    return;
  }
  S.token = r2.data.access_token;
  localStorage.setItem(TOKEN_KEY, S.token);
  form.reset();
  await enterApp();
}

function logout(fromExpired = false) {
  S.token = "";
  localStorage.removeItem(TOKEN_KEY);
  closeWs();
  S.user = null; S.project = null; S.projects = []; S.members = []; S.tasks = [];
  $("#board-wrap").classList.add("hidden");
  $("#members-wrap").classList.add("hidden");
  $("#board-placeholder").classList.remove("hidden");
  if (fromExpired) setAuthTab(true);
  showAuth();
}

async function enterApp() {
  const r = await api("/api/auth/me");
  if (!r.ok) return;
  S.user = r.data;
  $("#whoami").textContent = `${r.data.username} (#${r.data.id})`;
  showApp();
  await loadProjects();
}

// ---------- projects ----------
async function loadProjects() {
  const r = await api("/api/projects");
  if (!r.ok) return;
  S.projects = r.data;
  renderProjects();
}

function renderProjects() {
  const ul = $("#project-list");
  ul.replaceChildren();
  if (!S.projects.length) {
    ul.appendChild(el("li", { class: "proj-sub", text: "No projects yet — create one below." }));
  }
  for (const p of S.projects) {
    const btn = el("button", {
      type: "button",
      class: S.project && S.project.id === p.id ? "selected" : "",
      onclick: () => selectProject(p),
    },
      el("span", { class: "proj-name", text: p.name }),
      el("span", { class: "proj-sub", text: `${p.my_role || "?"} · #${p.id}` }),
    );
    ul.appendChild(el("li", {}, btn));
  }
}

async function createProject(e) {
  e.preventDefault();
  const form = e.target;
  const r = await api("/api/projects", {
    method: "POST",
    body: { name: form.name.value.trim(), description: form.description.value.trim() },
  });
  if (!r.ok) return;
  form.reset();
  toast(`Project "${r.data.name}" created`, "ok");
  await loadProjects();
  selectProject(r.data);
}

// ---------- board ----------
async function selectProject(p) {
  closeWs();
  S.project = p;
  S.page.page = 1;
  $("#board-placeholder").classList.add("hidden");
  $("#board-wrap").classList.remove("hidden");
  $("#members-wrap").classList.remove("hidden");
  $("#board-title").textContent = `${p.name} (#${p.id})`;
  $("#my-role-badge").textContent = `your role: ${p.my_role || "?"}`;
  $("#btn-new-task").classList.toggle("hidden", !canWrite());
  renderProjects();
  await Promise.all([loadMembers(), loadTasks()]);
  openWs(p.id);
}

function currentFilters() {
  const f = {
    page: S.page.page,
    per_page: Number($("#f-per-page").value),
    sort: $("#f-sort").value,
  };
  const status = $("#f-status").value;
  const priority = $("#f-priority").value;
  const tag = $("#f-tag").value.trim();
  if (status) f.status = status;
  if (priority) f.priority = priority;
  if (tag) f.tag = tag;
  return f;
}

async function loadTasks() {
  if (!S.project) return;
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(currentFilters())) params.set(k, String(v));
  const r = await api(`/api/projects/${S.project.id}/tasks?${params.toString()}`);
  if (!r.ok) return;
  S.tasks = r.data.items;
  S.page.page = r.data.page;
  S.page.pages = r.data.pages;
  S.page.total = r.data.total;
  renderBoard();
}

function renderBoard() {
  for (const status of STATUSES) {
    const box = $(`.cards[data-drop="${status}"]`);
    box.replaceChildren();
    const items = S.tasks.filter((t) => t.status === status);
    $(`[data-count="${status}"]`).textContent = String(items.length);
    for (const t of items) box.appendChild(taskCard(t));
  }
  $("#page-info").textContent =
    `page ${S.page.page}/${S.page.pages} · ${S.page.total} task(s)`;
  $("#btn-prev").disabled = S.page.page <= 1;
  $("#btn-next").disabled = S.page.page >= S.page.pages;
}

function taskCard(t) {
  const tags = el("div", { class: "card-meta" },
    el("span", { class: `badge ${t.priority}`, text: t.priority }),
  );
  if (t.due_date) {
    tags.appendChild(el("span", {
      class: isOverdue(t.due_date) ? "due-overdue" : "",
      text: `due ${fmtDue(t.due_date)}`,
    }));
  }
  for (const tag of t.tags) {
    tags.appendChild(el("span", { class: "tag-chip", text: tag.name }));
  }
  const assignee = memberName(t.assignee_id);
  if (assignee) tags.appendChild(el("span", { text: `👤 ${assignee}` }));

  const actions = el("div", { class: "card-actions" });
  if (canWrite()) {
    actions.appendChild(el("button", { type: "button", text: "Edit", onclick: (ev) => { ev.stopPropagation(); openTaskModal(t); } }));
    actions.appendChild(el("button", {
      type: "button", text: "Delete", onclick: (ev) => { ev.stopPropagation(); deleteTask(t); },
    }));
  }

  const card = el("div", {
    class: "card",
    draggable: canWrite() ? "true" : "false",
    "data-task-id": String(t.id),
    title: t.description || t.title,
    ondragstart: (ev) => {
      ev.dataTransfer.setData("text/plain", String(t.id));
      ev.dataTransfer.effectAllowed = "move";
      card.classList.add("dragging");
    },
    ondragend: () => card.classList.remove("dragging"),
    ondblclick: () => { if (canWrite()) openTaskModal(t); },
  },
    el("div", { class: "card-title", text: t.title }),
    tags,
    actions,
  );
  return card;
}

// ---- drag & drop ----
function setupDnd() {
  for (const col of $$(".column")) {
    const zone = col.querySelector(".cards");
    col.addEventListener("dragover", (ev) => {
      if (!canWrite()) return;
      ev.preventDefault();
      ev.dataTransfer.dropEffect = "move";
      col.classList.add("dragover");
    });
    col.addEventListener("dragleave", () => col.classList.remove("dragover"));
    col.addEventListener("drop", async (ev) => {
      ev.preventDefault();
      col.classList.remove("dragover");
      if (!canWrite() || !S.project) return;
      const taskId = Number(ev.dataTransfer.getData("text/plain"));
      const task = S.tasks.find((x) => x.id === taskId);
      const newStatus = col.dataset.status;
      if (!task || task.status === newStatus) return;
      await moveTask(task, newStatus);
    });
    zone.setAttribute("aria-dropeffect", "move");
  }
}

async function moveTask(task, newStatus) {
  // Send the version we currently hold; 409 => someone else changed it.
  const r = await api(`/api/projects/${S.project.id}/tasks/${task.id}`, {
    method: "PATCH",
    body: { status: newStatus, version: task.version },
    quiet: true, // 409 handled below with a friendlier message
  });
  if (r.ok) {
    // Server broadcasts task.updated to all sockets incl. ours; the debounced
    // refetch in the WS handler will reconcile. Optimistically update locally:
    const idx = S.tasks.findIndex((x) => x.id === r.data.id);
    if (idx >= 0) S.tasks[idx] = r.data; else S.tasks.push(r.data);
    renderBoard();
    return;
  }
  if (r.status === 409) {
    toast("Task changed elsewhere — board refreshed / งานถูกแก้ไขที่อื่น Already refresh แล้ว", "info");
    await loadTasks();
  }
}

async function deleteTask(t) {
  if (!confirm(`Delete task "${t.title}"? / ลบงานนี้?`)) return;
  const r = await api(`/api/projects/${S.project.id}/tasks/${t.id}`, { method: "DELETE" });
  if (r.ok) toast("Task deleted", "ok"); // WS task.deleted will reconcile
}

// ---------- task modal ----------
function openTaskModal(task) {
  S.editingTask = task || null;
  const form = $("#form-task");
  form.reset();
  $("#modal-title").textContent = task ? `Edit Task #${task.id}` : "New Task / งานใหม่";
  $("#btn-delete-task").classList.toggle("hidden", !task);

  // assignee dropdown from members
  const sel = form.assignee_id;
  sel.replaceChildren(el("option", { value: "", text: "— unassigned —" }));
  for (const m of S.members) {
    sel.appendChild(el("option", { value: String(m.user_id), text: m.username }));
  }

  if (task) {
    form.title.value = task.title;
    form.description.value = task.description || "";
    form.status.value = task.status;
    form.priority.value = task.priority;
    form.due_date.value = isoToLocalInput(task.due_date);
    form.tag_names.value = task.tags.map((x) => x.name).join(", ");
    sel.value = task.assignee_id != null ? String(task.assignee_id) : "";
  } else {
    form.status.value = "todo";
    form.priority.value = "med";
  }
  $("#modal-backdrop").classList.remove("hidden");
  form.title.focus();
}

function closeTaskModal() {
  $("#modal-backdrop").classList.add("hidden");
  S.editingTask = null;
}

async function saveTask(e) {
  e.preventDefault();
  if (!S.project || !canWrite()) return;
  const form = e.target;
  const tags = form.tag_names.value.split(",").map((s) => s.trim()).filter(Boolean);
  const dueVal = form.due_date.value; // "" or "YYYY-MM-DDTHH:MM"
  const assigneeVal = form.assignee_id.value;

  const body = {
    title: form.title.value.trim(),
    description: form.description.value,
    status: form.status.value,
    priority: form.priority.value,
    tag_names: tags.slice(0, 20),
  };
  if (dueVal) body.due_date = `${dueVal}:00`; // pydantic parses ISO w/o tz fine
  if (assigneeVal) body.assignee_id = Number(assigneeVal);

  if (S.editingTask) {
    body.version = S.editingTask.version;
    if (!dueVal) body.clear_due_date = true;
    if (!assigneeVal) body.clear_assignee = true;
    const r = await api(`/api/projects/${S.project.id}/tasks/${S.editingTask.id}`, {
      method: "PATCH", body, quiet: true, // 409 handled below
    });
    if (r.status === 409) {
      toast("Task changed elsewhere — refreshing / งานถูกแก้ไขที่อื่น", "info");
      closeTaskModal();
      await loadTasks();
      return;
    }
    if (r.ok) { toast("Task saved", "ok"); closeTaskModal(); await loadTasks(); }
  } else {
    const r = await api(`/api/projects/${S.project.id}/tasks`, { method: "POST", body });
    if (r.ok) { toast("Task created", "ok"); closeTaskModal(); await loadTasks(); }
  }
}

// ---------- members ----------
async function loadMembers() {
  if (!S.project) return;
  const r = await api(`/api/projects/${S.project.id}/members`);
  if (!r.ok) return;
  S.members = r.data;
  renderMembers();
}

function renderMembers() {
  const ul = $("#member-list");
  ul.replaceChildren();
  for (const m of S.members) {
    const li = el("li");
    li.appendChild(el("span", { text: m.username }));
    if (isOwner() && m.role !== "owner" && m.user_id !== S.user.id) {
      // owner can change/remove non-owner members (API forbids touching the
      // owner row or demoting yourself — controls hidden accordingly)
      const sel = el("select", {
        onchange: async (ev) => {
          const r = await api(`/api/projects/${S.project.id}/members/${m.user_id}`, {
            method: "PATCH", body: { role: ev.target.value },
          });
          if (r.ok) { toast(`${m.username} → ${r.data.role}`, "ok"); await loadMembers(); }
          else await loadMembers(); // revert display
        },
      });
      for (const role of ["editor", "viewer", "owner"]) {
        sel.appendChild(el("option", { value: role, text: role, selected: m.role === role ? "" : null }));
      }
      li.appendChild(el("span", { class: "m-role" }, sel));
      li.appendChild(el("button", {
        type: "button", text: "Remove", onclick: async () => {
          if (!confirm(`Remove ${m.username} from project?`)) return;
          const r = await api(`/api/projects/${S.project.id}/members/${m.user_id}`, { method: "DELETE" });
          if (r.ok) { toast(`${m.username} removed`, "ok"); await loadMembers(); }
        },
      }));
    } else {
      li.appendChild(el("span", { class: "m-role badge", text: m.role }));
    }
    ul.appendChild(li);
  }
  $("#form-invite").classList.toggle("hidden", !isOwner());
}

async function inviteMember(e) {
  e.preventDefault();
  const form = e.target;
  const r = await api(`/api/projects/${S.project.id}/members`, {
    method: "POST",
    body: { username: form.username.value.trim(), role: form.role.value },
  });
  if (r.ok) {
    toast(`${r.data.username} invited as ${r.data.role}`, "ok");
    form.reset();
    await loadMembers();
    await loadProjects(); // my_role could change if I invited myself? (no) — refresh anyway
  }
}

// ---------- WebSocket live sync ----------
function wsUrl(projectId) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws/projects/${projectId}?token=${encodeURIComponent(S.token)}`;
}

function setLive(on) {
  const ind = $("#live-indicator");
  ind.classList.toggle("on", !!on);
  ind.classList.toggle("off", !on);
  ind.title = on ? "WebSocket connected" : "WebSocket disconnected";
}

function openWs(projectId) {
  closeWs();
  S.wsTries = 0;
  wsConnect(projectId);
}

function wsConnect(projectId) {
  if (!S.token || !S.project || S.project.id !== projectId) return;
  let ws;
  try {
    ws = new WebSocket(wsUrl(projectId));
  } catch (e) {
    scheduleReconnect(projectId);
    return;
  }
  S.ws = ws;
  ws.onopen = () => { S.wsTries = 0; setLive(true); };
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    if (!msg || !msg.event) return;
    // Events: task.created / task.updated (data = TaskOut), task.deleted
    // (data = {id, project_id}). Refetch the current view (debounced) so
    // filters/pagination stay authoritative.
    scheduleRefetch();
  };
  ws.onclose = (ev) => {
    setLive(false);
    if (S.ws !== ws) return; // superseded by a newer socket
    S.ws = null;
    if (ev.code === 1008) {
      toast("Live sync denied (not a member or bad token) — board still works via refresh", "info");
      return; // policy violation: do not reconnect
    }
    scheduleReconnect(projectId);
  };
  ws.onerror = () => { /* onclose follows */ };
}

function scheduleReconnect(projectId) {
  if (S.wsTimer) clearTimeout(S.wsTimer);
  if (S.wsTries >= 5) {
    toast("Live sync unavailable after 5 attempts — reload the page to retry", "info", 6000);
    return;
  }
  S.wsTries += 1;
  const delay = Math.min(1000 * 2 ** (S.wsTries - 1), 8000); // 1s,2s,4s,8s,8s
  S.wsTimer = setTimeout(() => { S.wsTimer = null; wsConnect(projectId); }, delay);
}

function closeWs() {
  if (S.wsTimer) { clearTimeout(S.wsTimer); S.wsTimer = null; }
  const ws = S.ws;
  S.ws = null;
  if (ws) {
    ws.onclose = null; // prevent reconnect loop on deliberate close
    try { ws.close(); } catch (_) { /* ignore */ }
  }
  setLive(false);
}

function scheduleRefetch() {
  if (S.refetchTimer) clearTimeout(S.refetchTimer);
  S.refetchTimer = setTimeout(() => { S.refetchTimer = null; loadTasks(); }, 250);
}

// ---------- wiring ----------
function init() {
  $("#tab-login").addEventListener("click", () => setAuthTab(true));
  $("#tab-register").addEventListener("click", () => setAuthTab(false));
  $("#form-login").addEventListener("submit", (e) => handleAuthForm(e, "login"));
  $("#form-register").addEventListener("submit", (e) => handleAuthForm(e, "register"));
  $("#btn-logout").addEventListener("click", () => logout());
  $("#form-project").addEventListener("submit", createProject);

  $("#f-per-page").addEventListener("change", () => { S.page.page = 1; loadTasks(); });
  $("#f-status").addEventListener("change", () => { S.page.page = 1; loadTasks(); });
  $("#f-priority").addEventListener("change", () => { S.page.page = 1; loadTasks(); });
  $("#f-sort").addEventListener("change", () => { S.page.page = 1; loadTasks(); });
  let tagTimer = null;
  $("#f-tag").addEventListener("input", () => {
    if (tagTimer) clearTimeout(tagTimer);
    tagTimer = setTimeout(() => { tagTimer = null; S.page.page = 1; loadTasks(); }, 400);
  });
  $("#btn-prev").addEventListener("click", () => { if (S.page.page > 1) { S.page.page -= 1; loadTasks(); } });
  $("#btn-next").addEventListener("click", () => { if (S.page.page < S.page.pages) { S.page.page += 1; loadTasks(); } });

  $("#btn-new-task").addEventListener("click", () => openTaskModal(null));
  $("#form-task").addEventListener("submit", saveTask);
  $("#btn-cancel-task").addEventListener("click", closeTaskModal);
  $("#btn-delete-task").addEventListener("click", () => {
    if (S.editingTask) { const t = S.editingTask; closeTaskModal(); deleteTask(t); }
  });
  $("#modal-backdrop").addEventListener("click", (ev) => {
    if (ev.target === $("#modal-backdrop")) closeTaskModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !$("#modal-backdrop").classList.contains("hidden")) closeTaskModal();
  });

  $("#form-invite").addEventListener("submit", inviteMember);

  setupDnd();

  if (S.token) enterApp(); // try stored session; 401 handler drops us to login
  else showAuth();
}

document.addEventListener("DOMContentLoaded", init);
