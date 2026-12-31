document.addEventListener("DOMContentLoaded", () => {
  // UI Panels
  const chatPanel = document.getElementById("chatPanel");
  const historyPanel = document.getElementById("historyPanel");

  // Tab Menu elements
  const historyMenuBtn = document.getElementById("historyMenuBtn");
  const newConvoBtn = document.getElementById("newConvoBtn");
  const headerProject = document.getElementById("headerProject");
  const headerConvo = document.getElementById("headerConvo");

  // Mobile Sidebar Controls
  const mobileSidebarToggle = document.getElementById("mobileSidebarToggle");
  const mobileHistorySidebarToggle = document.getElementById("mobileHistorySidebarToggle");
  const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const sidebar = document.querySelector(".sidebar");

  function openMobileSidebar() {
    if (sidebar) sidebar.classList.add("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.remove("hidden");
  }

  function closeMobileSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.add("hidden");
  }

  function autoCloseMobileSidebar() {
    if (window.innerWidth <= 1024) {
      closeMobileSidebar();
    }
  }

  if (mobileSidebarToggle) mobileSidebarToggle.addEventListener("click", openMobileSidebar);
  if (mobileHistorySidebarToggle) mobileHistorySidebarToggle.addEventListener("click", openMobileSidebar);
  if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
  if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  window.addEventListener("resize", () => {
    if (window.innerWidth > 1024) {
      closeMobileSidebar();
    }
  });

  // Chat Panel UI Elements
  const promptTextarea = document.getElementById("promptTextarea");
  const sendBtn = document.getElementById("sendBtn");
  const plusBtn = document.getElementById("plusBtn");
  const micBtn = document.getElementById("micBtn");
  const welcomeScreen = document.getElementById("welcomeScreen");
  const messagesContainer = document.getElementById("messagesContainer");
  const chatScroll = document.getElementById("chatScroll");
  const autocompletePopup = document.getElementById("autocompletePopup");

  // History Panel UI Elements
  const historyList = document.getElementById("historyList");
  const historySearchInput = document.getElementById("historySearchInput");

  // Tool Dropdown Buttons
  const modelBtn = document.getElementById("modelBtn");
  const codexEffortBtn = document.getElementById("codexEffortBtn");
  const codexSpeedBtn = document.getElementById("codexSpeedBtn");
  const targetBtn = document.getElementById("targetBtn");
  const projectPickerBtn = document.getElementById("projectPickerBtn");
  const multiProjectModeBtn = document.getElementById("multiProjectModeBtn");
  const multiProjectModeLabel = document.getElementById("multiProjectModeLabel");
  const activeTasksHeaderBtn = document.getElementById("activeTasksHeaderBtn");
  const activeTasksCountText = document.getElementById("activeTasksCountText");
  const activeTasksDropdown = document.getElementById("activeTasksDropdown");
  const activeTasksList = document.getElementById("activeTasksList");
  const stopAllActiveTasksBtn = document.getElementById("stopAllActiveTasksBtn");
  const multiProjectTargetBar = document.getElementById("multiProjectTargetBar");
  const kookaiToastContainer = document.getElementById("kookaiToastContainer");

  // Dropdown Menus
  const workspaceDropdown = document.getElementById("workspaceDropdown");
  const modelDropdown = document.getElementById("modelDropdown");
  const codexEffortDropdown = document.getElementById("codexEffortDropdown");
  const codexSpeedDropdown = document.getElementById("codexSpeedDropdown");
  const claudeEffortDropdown = document.getElementById("claudeEffortDropdown");
  const targetDropdown = document.getElementById("targetDropdown");

  // Display texts
  const currentModelText = document.getElementById("currentModelText");
  const currentCodexEffortText = document.getElementById("currentCodexEffortText");
  const currentCodexSpeedText = document.getElementById("currentCodexSpeedText");
  const codexInlineControls = document.getElementById("codexInlineControls");
  const currentTargetText = document.getElementById("currentTargetText");

  // State Variables
  let currentWorkspace = "agy";
  let currentModel = "Gemini 4 Argon (High)";
  let currentProvider = "agy";
  let currentCodexEffort = "Medium";
  let currentCodexSpeed = "Standard";
  let currentClaudeEffort = "Medium";
  let currentClaudeThinking = true;
  let currentLocalThinking = false;
  let currentTarget = "Sandbox";
  let currentThemeMode = "system";
  let activeConversationId = ""; // Current chat session ID
  const pendingUploadedConvoIds = new Set(); // Conversations with uploaded media waiting to be sent
  let viewSessionEpoch = 0; // Monotonic counter invalidating stale async conversation loads
  let loadingConvoId = null; // Conversation ID currently fetching history
  let workspaceFiles = [];
  let projectsList = [];
  let customProjectsMap = new Map();
  let defaultWorkspaceRootDir = "";
  let conversationsList = [];
  let isRecording = false;
  let recognition = null;
  let multiProjectMode = false;
  const selectedBatchProjects = new Set();
  const activeTasksMap = new Map(); // taskId -> task runtime record
  let taskPollerTimer = null;
  let taskPollInFlight = false;

  const codexEffortValues = Array.from(
    codexEffortDropdown.querySelectorAll(".dropdown-item"), item => item.dataset.value
  );
  let CODEX_MODELS = {
    "6 Astra": { ultra: true, fast: true },
    "GPT-6 Astra": { ultra: true, fast: true },
    "5.6 Sol": { ultra: true, fast: true },
    "5.6 Terra": { ultra: true, fast: true },
    "5.6 Luna": { ultra: false, fast: true },
    "5.5": { ultra: false, fast: true },
    "5.4": { ultra: false, fast: true },
    "5.4 Mini": { ultra: false, fast: false }
  };
  let CLAUDE_MODELS = {
    "Fable 5.1": { effort: true, extra: true, thinkingRequired: true },
    "Fable 5": { effort: true, extra: true, thinkingRequired: true },
    "Opus 5.5": { effort: true, extra: true },
    "Claude Opus 5.5 (High)": { effort: true, extra: true },
    "Claude Opus 5.5 (Medium)": { effort: true, extra: true },
    "Claude Opus 5.5 (Low)": { effort: true, extra: true },
    "Opus 5": { effort: true, extra: true },
    "Sonnet 5.5": { effort: true, extra: true },
    "Claude Sonnet 5.5 (High)": { effort: true, extra: true },
    "Claude Sonnet 5.5 (Medium)": { effort: true, extra: true },
    "Claude Sonnet 5.5 (Low)": { effort: true, extra: true },
    "Sonnet 5": { effort: true, extra: true },
    "Haiku 5.5": { effort: true, extra: true },
    "Haiku 4.5": { effort: false, extra: false },
    "Opus 4.8": { effort: true, extra: true },
    "Opus 4.7": { effort: true, extra: true },
    "Opus 4.6": { effort: true, extra: false },
    "Opus 3": { effort: false, extra: false },
    "Sonnet 4.6": { effort: true, extra: false }
  };
  let XAI_MODELS = {
    "Grok 4.6": {
      effort: true,
      efforts: ["Low", "Medium", "High"],
      extra: false,
      thinkingRequired: true
    },
    "Grok 4.5": {
      effort: true,
      efforts: ["Low", "Medium", "High"],
      extra: false,
      thinkingRequired: true
    },
    "Grok 4.20 Reasoning": { effort: false, extra: false, thinkingRequired: true },
    "Grok Build 0.1": { effort: false, extra: false, thinkingRequired: true }
  };
  let XAI_MODEL_IDS = new Set([
    "Grok 4.6",
    "Grok 4.5",
    "Grok 4.20 Reasoning",
    "Grok 4.20 Non-Reasoning",
    "Grok Build 0.1"
  ]);
  let MUSE_MODELS = {
    "Muse Spark 1.2": {
      effort: true,
      efforts: ["Low", "Medium", "High"],
      extra: false,
      thinkingRequired: true
    }
  };
  let MUSE_MODEL_IDS = new Set(["Muse Spark 1.2"]);
  let MODEL_CATALOG = {};
  let modelCatalogVersion = "built-in";
  let defaultCatalogModel = currentModel;

  const isCodexModel = model => Object.prototype.hasOwnProperty.call(CODEX_MODELS, model);
  const isClaudeModel = model => Object.prototype.hasOwnProperty.call(CLAUDE_MODELS, model);
  const isXaiModel = model =>
    getCatalogModel(model)?.provider === "xai" || XAI_MODEL_IDS.has(model);
  const isMuseModel = model =>
    getCatalogModel(model)?.provider === "muse" || MUSE_MODEL_IDS.has(model);
  const getCatalogModel = model => MODEL_CATALOG[model] || null;
  const getModelLabel = model => getCatalogModel(model)?.label || model;

  function localThinkingCapability(model) {
    const entry = getCatalogModel(model);
    return entry?.provider === "local" && entry.capabilities?.thinking
      ? { effort: false, extra: false, thinkingRequired: false } : null;
  }

  function isLocalProviderModel(model) {
    const entry = getCatalogModel(model);
    if (entry) return entry.provider === "local";
    return Boolean(localThinkingCapability(model));
  }

  function activeThinkingForModel(model) {
    return isLocalProviderModel(model) ? currentLocalThinking : currentClaudeThinking;
  }

  function renderModelCatalog(payload) {
    const models = Array.isArray(payload?.models)
      ? payload.models.filter(model => model?.enabled !== false)
      : [];
    if (!models.length) return false;

    const nextCatalog = {};
    const nextCodexModels = {};
    const nextClaudeModels = {};
    const nextXaiModels = {};
    const nextMuseModels = {};
    const groups = [
      ["local", "Local LLM"],
      ["agy", "Antigravity Models"],
      ["zai", "Z.ai GLM (OpenCode CLI)"],
      ["deepseek", "DeepSeek Code CLI"],
      ["kimi", "Moonshot Kimi Code CLI"],
      ["xai", "xAI Grok Build CLI"],
      ["muse", "Meta Muse Code CLI"],
      ["claude", "Anthropic Claude CLI"],
      ["codex", "OpenAI Codex CLI"]
    ];

    models.forEach(model => {
      if (
        !model
        || typeof model.id !== "string"
        || typeof model.label !== "string"
        || !["agy", "claude", "codex", "kimi", "xai", "muse", "deepseek", "zai", "local"].includes(model.provider)
      ) {
        return;
      }
      const capabilities = model.capabilities || {};
      const efforts = Array.isArray(capabilities.effort) ? capabilities.effort : [];
      const speeds = Array.isArray(capabilities.speed) ? capabilities.speed : [];
      nextCatalog[model.id] = model;
      if (model.provider === "codex") {
        nextCodexModels[model.id] = {
          efforts: codexEffortValues.filter(value => efforts.includes(value)),
          fast: speeds.includes("Fast")
        };
      } else if (model.provider === "claude") {
        nextClaudeModels[model.id] = {
          effort: efforts.length > 0,
          extra: efforts.includes("Extra"),
          thinkingRequired: capabilities.thinking_required === true
        };
      } else if (
        model.provider === "xai"
        && (efforts.length > 0 || capabilities.thinking === true)
      ) {
        nextXaiModels[model.id] = {
          effort: efforts.length > 0,
          efforts,
          extra: false,
          thinkingRequired: capabilities.thinking_required === true
        };
      } else if (
        model.provider === "muse"
        && (efforts.length > 0 || capabilities.thinking === true)
      ) {
        nextMuseModels[model.id] = {
          effort: efforts.length > 0,
          efforts,
          extra: false,
          thinkingRequired: capabilities.thinking_required === true
        };
      }
    });

    if (!Object.keys(nextCatalog).length) return false;
    MODEL_CATALOG = nextCatalog;
    CODEX_MODELS = nextCodexModels;
    CLAUDE_MODELS = nextClaudeModels;
    XAI_MODELS = nextXaiModels;
    MUSE_MODELS = nextMuseModels;
    XAI_MODEL_IDS = new Set(
      models.filter(model => model.provider === "xai").map(model => model.id)
    );
    MUSE_MODEL_IDS = new Set(
      models.filter(model => model.provider === "muse").map(model => model.id)
    );
    modelCatalogVersion = String(payload.catalog_version || "dynamic");
    defaultCatalogModel = nextCatalog[payload.default_model]
      ? payload.default_model
      : Object.keys(nextCatalog)[0];

    modelDropdown.innerHTML = groups.map(([provider, title]) => {
      const providerModels = models.filter(model => model.provider === provider && nextCatalog[model.id]);
      if (!providerModels.length) return "";
      const items = providerModels.map(model => {
        const badge = escapeHtml(model.badge || (
          provider === "codex"
            ? "Codex"
            : provider === "claude"
              ? "Claude"
              : provider === "kimi"
                ? "Kimi"
                : provider === "xai"
                  ? "Grok"
                  : provider === "muse"
                    ? "Muse"
                  : provider === "deepseek"
                    ? "DeepSeek"
                    : provider === "zai"
                      ? "GLM"
                : "AI"
        ));
        const badgeClass = provider === "codex"
          ? "codex"
          : provider === "claude"
            ? "claude"
            : provider === "kimi"
              ? "kimi"
              : provider === "xai"
                ? "grok"
                : provider === "muse"
                  ? "muse"
                  : provider === "deepseek"
                    ? "deepseek"
                    : provider === "zai"
                      ? "zai"
            : badge.toLowerCase().replace(/[^a-z0-9_-]/g, "") || "gpt";
        return `
          <div class="dropdown-item" data-value="${escapeHtml(model.id)}">
            <span class="model-badge ${badgeClass}">${badge}</span>
            <div class="model-info">
              <span class="model-name">${escapeHtml(model.label)}</span>
              <span class="model-desc">${escapeHtml(model.description || "")}</span>
            </div>
          </div>
        `;
      }).join("");
      return `<div class="dropdown-header">${escapeHtml(title)}</div>${items}`;
    }).join("");

    settingsDefaultModel.innerHTML = models
      .filter(model => nextCatalog[model.id])
      .map(model => (
        `<option value="${escapeHtml(model.id)}">${escapeHtml(model.label)}</option>`
      ))
      .join("");

    const savedModel = (localStorage.getItem("kookai_model") || localStorage.getItem("antigravity_model"));
    if (savedModel && nextCatalog[savedModel]) {
      currentModel = savedModel;
    } else if (!nextCatalog[currentModel]) {
      currentModel = defaultCatalogModel;
    }
    if (settingsDefaultModel) {
      settingsDefaultModel.value = currentModel;
    }
    const diagModelCatalog = document.getElementById("diagModelCatalog");
    if (diagModelCatalog) {
      diagModelCatalog.textContent = `${modelCatalogVersion} · ${models.length} models`;
    }
    updateCodexControls();
    return true;
  }

  async function loadModelCatalog() {
    if (!canUseProtectedWorkspaceApis()) return;
    try {
      const response = await fetch("/api/models?include_local=true");
      if (!response.ok) throw new Error(`Failed to load model catalog (${response.status})`);
      renderModelCatalog(await response.json());
    } catch (error) {
      console.warn("Using built-in model catalog:", error);
    }
  }

  function codexEffortsFor(capability) {
    if (!capability) return [];
    if (capability.efforts) return capability.efforts;
    // Only the built-in offline models use the legacy Ultra flag.
    const basic = ["Light", "Medium", "High", "Extra High"];
    return capability.ultra ? [...basic, "Ultra"] : basic;
  }

  function validCodexEffort(value, efforts) {
    if (efforts.includes(value)) return value;
    return efforts.includes("Medium") ? "Medium" : efforts[0];
  }

  function updateSettingsCodexEfforts(efforts, value) {
    settingsCodexEffort.replaceChildren(...efforts.map(level => new Option(level, level)));
    if (efforts.length) settingsCodexEffort.value = validCodexEffort(value, efforts);
  }

  function updateCodexControls() {
    const capability = CODEX_MODELS[currentModel];
    const claudeCapability = CLAUDE_MODELS[currentModel];
    const xaiCapability = XAI_MODELS[currentModel];
    const museCapability = MUSE_MODELS[currentModel];
    const reasoningCapability = claudeCapability || xaiCapability || museCapability || localThinkingCapability(currentModel);
    const selectedItem = Array.from(
      modelDropdown?.querySelectorAll(".dropdown-item") || []
    ).find(item => item.dataset.value === currentModel);
    currentProvider = getCatalogModel(currentModel)?.provider
      || selectedItem?.dataset.provider
      || (capability ? "codex" : (claudeCapability ? "claude" : (xaiCapability ? "xai" : (museCapability ? "muse" : "agy"))));

    const codexEfforts = codexEffortsFor(capability);
    if (codexEfforts.length) {
      currentCodexEffort = validCodexEffort(currentCodexEffort, codexEfforts);
    }
    if (capability && !capability.fast && currentCodexSpeed === "Fast") {
      currentCodexSpeed = "Standard";
    }

    if (reasoningCapability?.thinkingRequired && !isLocalProviderModel(currentModel)) {
      currentClaudeThinking = true;
    }
    if (reasoningCapability && !reasoningCapability.extra && currentClaudeEffort === "Extra") {
      currentClaudeEffort = "High";
    }
    const currentEfforts = xaiCapability?.efforts || museCapability?.efforts;
    if (
      currentEfforts?.length
      && !currentEfforts.includes(currentClaudeEffort)
    ) {
      currentClaudeEffort = currentEfforts.includes("Medium")
        ? "Medium"
        : currentEfforts[0];
    }

    codexInlineControls?.classList.toggle("hidden", !capability && !reasoningCapability);
    if (currentModelText) {
      const modelLabel = getModelLabel(currentModel);
      currentModelText.textContent = capability
        ? `${modelLabel} ${currentCodexEffort}`
        : (reasoningCapability?.effort ? `${modelLabel} ${currentClaudeEffort}` : modelLabel);
    }
    if (currentCodexEffortText) {
      currentCodexEffortText.textContent = reasoningCapability ? currentClaudeEffort : currentCodexEffort;
    }
    if (currentCodexSpeedText) {
      currentCodexSpeedText.textContent = reasoningCapability
        ? (activeThinkingForModel(currentModel) ? "On" : "Off")
        : currentCodexSpeed;
    }
    const effortLabel = codexEffortBtn?.querySelector(".codex-inline-label");
    const speedLabel = codexSpeedBtn?.querySelector(".codex-inline-label");
    const claudeEffortHeader = claudeEffortDropdown?.querySelector(".dropdown-header");
    const settingsReasoningEffortLabel = document.querySelector("#settingsClaudeEffortGroup label");
    const settingsThinkingLabel = document.querySelector("#settingsClaudeThinkingGroup label");
    if (effortLabel) effortLabel.textContent = "Effort";
    if (speedLabel) speedLabel.textContent = reasoningCapability ? "Thinking" : "Speed";
    if (claudeEffortHeader) {
      claudeEffortHeader.textContent = museCapability
        ? "Muse Reasoning Effort"
        : (xaiCapability ? "Grok Reasoning Effort" : "Claude Effort");
    }
    if (settingsReasoningEffortLabel) {
      settingsReasoningEffortLabel.textContent = museCapability
        ? "Muse Reasoning Effort"
        : (xaiCapability ? "Grok Reasoning Effort" : "Claude Effort");
    }
    if (settingsThinkingLabel) {
      settingsThinkingLabel.textContent = localThinkingCapability(currentModel) ? "Local Thinking" : museCapability
        ? "Muse Reasoning"
        : (xaiCapability ? "Grok Reasoning" : "Claude Thinking");
    }
    codexEffortBtn?.classList.toggle("hidden", capability
      ? !codexEfforts.length : Boolean(reasoningCapability && !reasoningCapability.effort));
    modelDropdown?.querySelectorAll(".dropdown-item").forEach(item => {
      item.classList.toggle("active", item.dataset.value === currentModel);
    });

    codexEffortDropdown?.querySelectorAll(".dropdown-item").forEach(item => {
      item.classList.toggle("hidden", !codexEfforts.includes(item.dataset.value));
      item.classList.toggle("active", item.dataset.value === currentCodexEffort);
    });
    codexSpeedDropdown?.querySelectorAll(".dropdown-item").forEach(item => {
      const isUnsupported = item.dataset.fastOnly === "true" && !capability?.fast;
      item.classList.toggle("hidden", isUnsupported);
      item.classList.toggle("active", item.dataset.value === currentCodexSpeed);
    });
    claudeEffortDropdown?.querySelectorAll(".dropdown-item").forEach(item => {
      const isUnsupported = currentEfforts?.length
        ? !currentEfforts.includes(item.dataset.value)
        : item.dataset.extraOnly === "true" && !reasoningCapability?.extra;
      item.classList.toggle("hidden", isUnsupported);
      item.classList.toggle("active", item.dataset.value === currentClaudeEffort);
    });

    document.getElementById("settingsCodexEffortGroup")?.classList.toggle("hidden", !codexEfforts.length);
    document.getElementById("settingsCodexSpeedGroup")?.classList.toggle("hidden", !capability);
    document.getElementById("settingsClaudeEffortGroup")?.classList.toggle(
      "hidden",
      !reasoningCapability?.effort
    );
    document.getElementById("settingsClaudeThinkingGroup")?.classList.toggle("hidden", !reasoningCapability);
    updateSettingsCodexEfforts(codexEfforts, currentCodexEffort);
    const fastOption = document.querySelector('#settingsCodexSpeed option[value="Fast"]');
    if (fastOption) fastOption.disabled = !capability?.fast;
  }

  function applyModelSelection(model, startFreshOnProviderChange = false) {
    currentModel = Object.keys(MODEL_CATALOG).length && !MODEL_CATALOG[model]
      ? defaultCatalogModel
      : model;
    if (settingsDefaultModel) {
      settingsDefaultModel.value = currentModel;
    }
    updateCodexControls();
    if (startFreshOnProviderChange && activeConversationId) {
      startNewConversation();
    }
  }

  // Autocomplete state
  let isSuggesting = false;
  let suggestionType = "";
  let suggestionQuery = "";
  let suggestionIndex = 0;
  let suggestionList = [];

  // Generate a random UUID
  function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
      var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
      return v.toString(16);
    });
  }

  // --- Initialize App ---
  function applyThemeMode() {
    if (currentThemeMode === "light" || currentThemeMode === "dark") {
      document.documentElement.dataset.theme = currentThemeMode;
    } else {
      delete document.documentElement.dataset.theme;
    }
  }

  function setThemeModeControl(value) {
    const control = document.getElementById("settingsThemeMode");
    if (!control) return;
    control.querySelectorAll(".theme-segment").forEach(button => {
      const isActive = button.getAttribute("data-theme-mode") === value;
      button.classList.toggle("active", isActive);
      button.setAttribute("aria-checked", isActive ? "true" : "false");
      button.setAttribute("tabindex", isActive ? "0" : "-1");
    });
  }

  function saveAppPreferences() {
    localStorage.setItem("kookai_workspace", currentWorkspace);
    localStorage.setItem("kookai_project", currentWorkspace);
    localStorage.setItem("kookai_model", currentModel);
    localStorage.setItem("kookai_codex_effort", currentCodexEffort);
    localStorage.setItem("kookai_codex_speed", currentCodexSpeed);
    localStorage.setItem("kookai_claude_effort", currentClaudeEffort);
    localStorage.setItem("kookai_claude_thinking", currentClaudeThinking ? "true" : "false");
    localStorage.setItem("kookai_local_thinking", currentLocalThinking ? "true" : "false");
    localStorage.setItem("kookai_target", currentTarget);
    localStorage.setItem("kookai_theme", currentThemeMode);
  }

  function loadAppPreferences() {
    const savedWorkspace = (localStorage.getItem("kookai_workspace") || localStorage.getItem("kookai_project") || localStorage.getItem("antigravity_workspace") || localStorage.getItem("antigravity_project"));
    const savedModel = (localStorage.getItem("kookai_model") || localStorage.getItem("antigravity_model"));
    const savedTarget = (localStorage.getItem("kookai_target") || localStorage.getItem("antigravity_target"));
    const savedThemeMode = (localStorage.getItem("kookai_theme") || localStorage.getItem("antigravity_theme"));
    const savedCodexEffort = (localStorage.getItem("kookai_codex_effort") || localStorage.getItem("antigravity_codex_effort"));
    const savedCodexSpeed = (localStorage.getItem("kookai_codex_speed") || localStorage.getItem("antigravity_codex_speed"));
    const savedClaudeEffort = localStorage.getItem("kookai_claude_effort");
    const savedClaudeThinking = localStorage.getItem("kookai_claude_thinking");
    const savedLocalThinking = localStorage.getItem("kookai_local_thinking");

    if (savedWorkspace) {
      currentWorkspace = savedWorkspace;
      if (headerProject) headerProject.textContent = currentWorkspace;
    }

    if (codexEffortValues.includes(savedCodexEffort)) {
      currentCodexEffort = savedCodexEffort;
    }
    if (["Standard", "Fast"].includes(savedCodexSpeed)) {
      currentCodexSpeed = savedCodexSpeed;
    }
    if (["Low", "Medium", "High", "Extra", "Max"].includes(savedClaudeEffort)) {
      currentClaudeEffort = savedClaudeEffort;
    }
    if (savedClaudeThinking === "true" || savedClaudeThinking === "false") {
      currentClaudeThinking = savedClaudeThinking === "true";
    }
    if (savedLocalThinking === "true" || savedLocalThinking === "false") {
      currentLocalThinking = savedLocalThinking === "true";
    }

    if (savedModel && (!Object.keys(MODEL_CATALOG).length || MODEL_CATALOG[savedModel])) {
      applyModelSelection(savedModel, false);
      modelDropdown.querySelectorAll(".dropdown-item").forEach(item => {
        if (item.getAttribute("data-value") === currentModel) {
          item.classList.add("active");
        } else {
          item.classList.remove("active");
        }
      });
    } else if (Object.keys(MODEL_CATALOG).length) {
      applyModelSelection(defaultCatalogModel, false);
    }
    if (settingsDefaultModel) {
      settingsDefaultModel.value = currentModel;
    }
    updateCodexControls();

    if (savedTarget) {
      currentTarget = savedTarget;
      if (currentTargetText) currentTargetText.textContent = currentTarget;
      targetDropdown.querySelectorAll(".dropdown-item").forEach(item => {
        if (item.getAttribute("data-value") === currentTarget) {
          item.classList.add("active");
        } else {
          item.classList.remove("active");
        }
      });
    }

    if (savedThemeMode === "system" || savedThemeMode === "light" || savedThemeMode === "dark") {
      currentThemeMode = savedThemeMode;
    }
    applyThemeMode();
  }

  function isLocalWebOrigin() {
    return ["localhost", "127.0.0.1", "::1"].includes(window.location.hostname);
  }

  function canUseProtectedWorkspaceApis() {
    return isLocalWebOrigin();
  }

  function handleProtectedApiUnauthorized() {
    console.warn("Workspace API access is localhost-only for the web client.");
  }

  function loadProtectedWorkspaceData() {
    fetchUsageLimits();
    refreshUsageDisplay();
    loadProjectsAndConversations().then(() => {
      syncServerActiveTasks();
    });
    fetchWorkspaceFiles();
  }

  async function initApp() {
    await loadModelCatalog();
    loadAppPreferences();
    initLocalAccessUI();
    startNewConversation(); // Generate initial UUID
    if (canUseProtectedWorkspaceApis()) {
      loadProtectedWorkspaceData();
    }
  }

  // --- Fetch Data ---
  async function fetchWorkspaceFiles(workspaceOverride = null) {
    if (!canUseProtectedWorkspaceApis()) return;
    const targetWs = workspaceOverride || currentWorkspace || "";
    try {
      const query = targetWs ? `?workspace=${encodeURIComponent(targetWs)}` : "";
      const res = await fetch(`/api/files${query}`);
      if (res.status === 401) {
        workspaceFiles = [];
        handleProtectedApiUnauthorized();
        return;
      }
      if (!res.ok) throw new Error(`Failed to load files (${res.status})`);
      const data = await res.json();
      workspaceFiles = Array.isArray(data.files) ? data.files : [];
    } catch (err) {
      console.error("Error loading files:", err);
      workspaceFiles = [];
    }
  }

  async function loadProjectsAndConversations() {
    if (!canUseProtectedWorkspaceApis()) {
      projectsList = [];
      conversationsList = [];
      renderProjectsTree();
      renderWorkspaceDropdown();
      return;
    }
    try {
      const projRes = await fetch("/api/projects");
      if (projRes.status === 401) {
        projectsList = [];
        conversationsList = [];
        handleProtectedApiUnauthorized();
        renderProjectsTree();
        renderWorkspaceDropdown();
        return;
      }
      if (!projRes.ok) throw new Error(`Failed to load projects (${projRes.status})`);
      const projData = await projRes.json();
      projectsList = Array.isArray(projData.projects) ? projData.projects : [];
      customProjectsMap = new Map();
      if (Array.isArray(projData.custom_projects)) {
        projData.custom_projects.forEach(entry => {
          if (entry && typeof entry.name === "string" && typeof entry.path === "string") {
            customProjectsMap.set(entry.name, entry.path);
          }
        });
      }
      if (!projectsList.includes(currentWorkspace)) {
        currentWorkspace = projectsList[0] || "";
        if (headerProject) {
          headerProject.textContent = currentWorkspace || "No workspace";
        }
        saveAppPreferences();
      } else if (headerProject) {
        headerProject.textContent = currentWorkspace;
      }
      if (projData.workspace_dir) {
        defaultWorkspaceRootDir = projData.workspace_dir;
        const diagWorkspace = document.getElementById("diagWorkspace");
        if (diagWorkspace) {
          diagWorkspace.textContent = projData.workspace_dir;
        }
      }

      const convoRes = await fetch("/api/conversations");
      if (convoRes.status === 401) {
        conversationsList = [];
        handleProtectedApiUnauthorized();
        renderProjectsTree();
        renderWorkspaceDropdown();
        return;
      }
      if (!convoRes.ok) throw new Error(`Failed to load conversations (${convoRes.status})`);
      const convoData = await convoRes.json();
      conversationsList = Array.isArray(convoData.conversations) ? convoData.conversations : [];

      renderProjectsTree();
      renderWorkspaceDropdown();
    } catch (err) {
      console.error("Error loading workspace metadata:", err);
      projectsList = Array.isArray(projectsList) ? projectsList : [];
      conversationsList = Array.isArray(conversationsList) ? conversationsList : [];
      renderProjectsTree();
      renderWorkspaceDropdown();
    }
  }

  // --- Render Projects Sidebar ---
  function renderProjectsTree() {
    const treeContainer = document.getElementById("projectsTree");
    if (!treeContainer) return;
    treeContainer.innerHTML = "";
    const projects = Array.isArray(projectsList) ? projectsList : [];
    const conversations = Array.isArray(conversationsList) ? conversationsList : [];

    if (projects.length === 0) {
      treeContainer.innerHTML = `
        <div style="padding: 16px; color: var(--text-muted); font-size: 13px; line-height: 1.45;">
          ${canUseProtectedWorkspaceApis() ? "No workspaces found." : "Open http://localhost:8080 to load workspaces."}
        </div>
      `;
      return;
    }

    // Group conversations by project
    const convoByProject = {};
    conversations.forEach(c => {
      if (!convoByProject[c.project]) {
        convoByProject[c.project] = [];
      }
      convoByProject[c.project].push(c);
    });

    // Populate each project node
    projects.forEach(project => {
      const isAgy = project === "agy";
      const isVO = project === "VirtualOffice";
      const projectConversations = convoByProject[project] || [];
      const runningInProject = getRunningTasksForWorkspace(project);
      const shouldExpand = isAgy || isVO || project === currentWorkspace || runningInProject.length > 0;

      const node = document.createElement("div");
      node.className = "project-node";

      // Folder Row
      const folderRow = document.createElement("div");
      folderRow.className = `project-folder-row ${runningInProject.length > 0 ? "has-running" : ""}`;
      folderRow.setAttribute("data-project-name", project);

      folderRow.innerHTML = `
        <div class="project-folder-row-left">
          <svg viewBox="0 0 24 24" class="icon-chevron ${shouldExpand ? 'expanded' : ''}" id="chevron-${escapeHtml(project)}">
            <polyline points="6 9 12 15 18 9"></polyline>
          </svg>
          <svg viewBox="0 0 24 24" class="icon-folder">
            <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path>
          </svg>
          <span>${escapeHtml(project)}</span>
        </div>
        <div class="project-folder-row-right">
          ${runningInProject.length > 0 ? `<span class="project-running-badge" title="${runningInProject.length} active task(s)"><span class="task-spinner-dot"></span>${runningInProject.length}</span>` : ""}
          <button type="button" class="action-btn project-new-chat-btn" title="New conversation in ${escapeHtml(project)}" aria-label="New conversation in ${escapeHtml(project)}">
            <svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
          </button>
        </div>
      `;

      const quickNewBtn = folderRow.querySelector(".project-new-chat-btn");
      if (quickNewBtn) {
        quickNewBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          currentWorkspace = project;
          if (headerProject) headerProject.textContent = project;
          saveAppPreferences();
          fetchWorkspaceFiles(project);
          renderWorkspaceDropdown();
          startNewConversation();
        });
      }

      // Conversations Nested List
      const listContainer = document.createElement("div");
      listContainer.className = `project-convo-list ${shouldExpand ? '' : 'hidden'}`;
      listContainer.id = `list-${project}`;

      // Include any in-flight temporary conversations not yet persisted in /api/conversations
      const knownIds = new Set(projectConversations.map(c => c.id));
      const liveExtras = runningInProject
        .filter(t => t.conversationId && !knownIds.has(t.conversationId))
        .map(t => ({
          id: t.conversationId,
          title: (t.message || "Running task...").slice(0, 40),
          project,
          time: "active"
        }));
      const mergedProjectConvos = [...liveExtras, ...projectConversations];

      // Populate conversations for this project (limit to first 6 items)
      const displayedConvos = mergedProjectConvos.slice(0, 6);
      displayedConvos.forEach(c => {
        const item = document.createElement("div");
        const isActive = c.id === activeConversationId;
        const isTaskRunning = Boolean(getRunningTaskForConversation(c.id));
        const hasActiveDot = c.title.includes("Analyzing Risk") || c.title.includes("Debugging Production");

        item.className = `project-convo-item ${isActive ? 'active' : ''}`;
        item.setAttribute("data-convo-id", c.id);

        item.innerHTML = `
          <span class="project-convo-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>
          <div class="project-convo-meta">
            ${isTaskRunning ? `<span class="task-spinner-dot" title="Task running"></span>` : (c.time && c.time !== "active" ? `<span class="time-badge">${escapeHtml(c.time)}</span>` : "")}
            ${!isTaskRunning && (hasActiveDot || isActive) ? `<span class="active-dot"></span>` : ""}
          </div>
        `;

        item.addEventListener("click", (e) => {
          e.stopPropagation();
          loadConversation(c.id, project);
        });

        listContainer.appendChild(item);
      });

      // Append "See all (34)" specifically for VirtualOffice to match mockup
      if (project === "VirtualOffice" && projectConversations.length > 5) {
        const seeAll = document.createElement("div");
        seeAll.className = "project-convo-item see-all-link";
        seeAll.innerHTML = `<span style="color: var(--text-muted);">See all (34)</span>`;
        seeAll.addEventListener("click", (e) => {
          e.stopPropagation();
          showHistoryTab();
        });
        listContainer.appendChild(seeAll);
      }

      // Expansion Collapse Handler
      folderRow.addEventListener("click", () => {
        const chevron = folderRow.querySelector(".icon-chevron");
        listContainer.classList.toggle("hidden");
        chevron.classList.toggle("expanded");
      });

      node.appendChild(folderRow);
      node.appendChild(listContainer);
      treeContainer.appendChild(node);
    });

    // Handle project folder row chevrons css rotations
    const style = document.createElement('style');
    style.innerHTML = `
      .icon-chevron { transition: transform 0.2s ease; }
      .icon-chevron.expanded { transform: rotate(90deg); }
    `;
    document.head.appendChild(style);
  }

  // --- Render Top Picker Workspace list ---
  function renderWorkspaceDropdown() {
    if (!workspaceDropdown) return;
    const projects = Array.isArray(projectsList) ? projectsList : [];
    const allSelected = projects.length > 0 && projects.every(p => selectedBatchProjects.has(p));
    const canEditWorkspaces = canUseProtectedWorkspaceApis();

    workspaceDropdown.innerHTML = `
      <div class="dropdown-header">Workspaces</div>
      <div class="workspace-dropdown-toolbar">
        <div class="workspace-toolbar-left">
          ${projects.length > 1 ? `
            <button type="button" class="workspace-mode-switch-btn ${multiProjectMode ? 'active' : ''}" data-ws-action="toggle-multi">
              ${multiProjectMode ? '✓ Multi-Select On' : 'Multi-Select'}
            </button>
            ${multiProjectMode ? `
              <button type="button" class="workspace-select-all-btn" data-ws-action="select-all">
                ${allSelected ? 'Clear All' : 'Select All'}
              </button>
            ` : ''}
          ` : ''}
        </div>
        <button type="button" class="workspace-add-folder-btn" data-ws-action="add-folder" title="Add an existing folder or create a new project folder" ${canEditWorkspaces ? '' : 'disabled'}>
          <svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2.2" fill="none"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
          <span>Add Folder</span>
        </button>
      </div>
    `;

    if (projects.length === 0) {
      const item = document.createElement("div");
      item.className = "dropdown-item disabled";
      item.innerHTML = `<span>${canEditWorkspaces ? "No workspaces found" : "Sign in to load workspaces"}</span>`;
      workspaceDropdown.appendChild(item);
      return;
    }
    projects.forEach(project => {
      const item = document.createElement("div");
      const runningCount = getRunningTasksForWorkspace(project).length;
      const isChecked = selectedBatchProjects.has(project);
      const isActive = multiProjectMode ? isChecked : (project === currentWorkspace);
      const customPath = customProjectsMap.get(project);
      item.className = `dropdown-item ${isActive ? 'active' : ''}`;
      item.setAttribute("data-value", project);
      if (customPath) {
        item.setAttribute("title", customPath);
      }
      item.innerHTML = `
        ${multiProjectMode
          ? `<span class="workspace-checkbox ${isChecked ? 'checked' : ''}">${isChecked ? '✓' : ''}</span>`
          : `<svg viewBox="0 0 24 24" class="icon-folder"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path></svg>`}
        <span>${escapeHtml(project)}</span>
        ${runningCount > 0 ? `<small class="project-running-badge"><span class="task-spinner-dot"></span>${runningCount}</small>` : ""}
        ${customPath && !multiProjectMode ? `<button type="button" class="workspace-custom-remove-btn" data-ws-remove="${escapeHtml(project)}" title="Remove folder from Workspaces (keeps files on disk)" aria-label="Remove ${escapeHtml(project)}">&times;</button>` : ""}
      `;
      workspaceDropdown.appendChild(item);
    });
  }

  // --- Load Conversation ---
  function loadConversation(cid, project) {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      return;
    }
    autoCloseMobileSidebar();
    const myEpoch = ++viewSessionEpoch;
    const requestedCid = cid;
    loadingConvoId = requestedCid;
    activeConversationId = cid;
    if (project) {
      currentWorkspace = project;
      if (headerProject) headerProject.textContent = project;
      saveAppPreferences();
      fetchWorkspaceFiles(project);
      renderWorkspaceDropdown();
    }

    const convoObj = conversationsList.find(c => c.id === cid);
    const runningForConvo = getRunningTaskForConversation(cid);
    const convoTitle = convoObj
      ? convoObj.title
      : (runningForConvo?.message ? runningForConvo.message.slice(0, 40) : "Conversation");
    if (headerConvo) headerConvo.textContent = convoTitle;

    // Highlights
    document.querySelectorAll(".project-convo-item").forEach(item => {
      const itemCid = item.getAttribute("data-convo-id");
      if (itemCid === cid) {
        item.classList.add("active");
      } else {
        item.classList.remove("active");
      }
    });

    // Switch view
    showChatTab();
    messagesContainer.innerHTML = "";
    welcomeScreen.classList.add("hidden");
    syncPromptInputLockState();

    // Fetch messages
    fetch(`/api/conversation/${encodeURIComponent(cid)}`)
      .then(res => res.json())
      .then(data => {
        if (myEpoch !== viewSessionEpoch || activeConversationId !== requestedCid) return;
        loadingConvoId = null;
        if (data.model) {
          if (data.effort) {
            if (isCodexModel(data.model) && codexEffortValues.includes(data.effort)) {
              currentCodexEffort = data.effort;
            }
            if (!isCodexModel(data.model) && ["Low", "Medium", "High", "Extra", "Max"].includes(data.effort)) {
              currentClaudeEffort = data.effort;
            }
          }
          if (data.speed && ["Standard", "Fast"].includes(data.speed)) {
            currentCodexSpeed = data.speed;
          }
          if (data.thinking !== undefined) {
            if (data.provider === "local" || isLocalProviderModel(data.model)) {
              currentLocalThinking = data.thinking === true;
            } else {
              currentClaudeThinking = data.thinking !== false;
            }
          }
          applyModelSelection(data.model, false);
        } else if (data.provider === "agy" && currentProvider !== "agy") {
          applyModelSelection(defaultCatalogModel, false);
        }
        const messages = data.messages || [];
        const liveTask = getRunningTaskForConversation(requestedCid);
        if (messages.length === 0 && !liveTask) {
          welcomeScreen.classList.remove("hidden");
        } else {
          messages.forEach((m, idx) => {
            const isLastMessage = (idx === messages.length - 1) && !liveTask;
            appendMessage(m.role, m.content, !isLastMessage, m.metrics || null);
          });
          if (liveTask) {
            const hasUserPrompt = messages.some(
              m => m.role === "user" && m.content && m.content.includes(liveTask.message)
            );
            if (!hasUserPrompt && liveTask.message) {
              appendMessage("user", liveTask.message, true);
            }
            const indicator = appendTypingIndicator(liveTask.isPendingStart ? null : liveTask.taskId);
            if (Array.isArray(liveTask.events) && liveTask.events.length) {
              updateTypingProgress(indicator, liveTask.events, liveTask.isPendingStart ? null : liveTask.taskId);
            }
          }
        }
        syncPromptInputLockState();
      })
      .catch(err => {
        if (myEpoch === viewSessionEpoch && loadingConvoId === requestedCid) {
          loadingConvoId = null;
        }
        console.error("Error loading chat details:", err);
      });
  }

  // --- Start New Conversation ---
  function startNewConversation(options = {}) {
    autoCloseMobileSidebar();
    ++viewSessionEpoch;
    loadingConvoId = null;
    if (!options?.preserveMultiProject && multiProjectMode) {
      toggleMultiProjectMode(false);
    }
    activeConversationId = generateUUID();
    messagesContainer.innerHTML = "";
    welcomeScreen.classList.remove("hidden");

    // Restore saved default model if available
    const savedModel = (localStorage.getItem("kookai_model") || localStorage.getItem("antigravity_model"));
    if (savedModel && (!Object.keys(MODEL_CATALOG).length || MODEL_CATALOG[savedModel])) {
      applyModelSelection(savedModel, false);
    }

    if (headerProject) headerProject.textContent = currentWorkspace;
    if (headerConvo) headerConvo.textContent = "New Conversation";

    // De-activate all selected sidebar conversation items
    document.querySelectorAll(".project-convo-item").forEach(el => el.classList.remove("active"));
    syncPromptInputLockState();
    showChatTab();
  }
  newConvoBtn.addEventListener("click", () => startNewConversation());

  // --- Switch Tabs ---
  let activePanelId = "chatPanel";
  let panelSwitchTimer = null;

  function switchNavigationPanel(nextPanel) {
    const currentPanel = activePanelId === "historyPanel" ? historyPanel : chatPanel;
    if (currentPanel === nextPanel) return;

    if (panelSwitchTimer) {
      clearTimeout(panelSwitchTimer);
      panelSwitchTimer = null;
    }

    nextPanel.classList.remove("hidden", "panel-exiting");
    nextPanel.classList.add("panel-entering");

    currentPanel.classList.remove("panel-entering");
    currentPanel.classList.add("panel-exiting");

    panelSwitchTimer = setTimeout(() => {
      currentPanel.classList.add("hidden");
      currentPanel.classList.remove("panel-exiting");
      nextPanel.classList.remove("panel-entering");
      activePanelId = nextPanel.id;
    }, 260);
  }

  function showChatTab() {
    autoCloseMobileSidebar();
    switchNavigationPanel(chatPanel);
    historyMenuBtn.classList.remove("active");
  }

  function showHistoryTab() {
    autoCloseMobileSidebar();
    switchNavigationPanel(historyPanel);
    historyMenuBtn.classList.add("active");

    // Load History list content
    renderHistoryList();
  }
  historyMenuBtn.addEventListener("click", showHistoryTab);

  // --- Render Conversation History Panel (Screenshot 2) ---
  function renderHistoryList(filterQuery = "") {
    if (!canUseProtectedWorkspaceApis()) {
      historyList.innerHTML = `<div style="padding: 24px; text-align: center; color: var(--text-muted);">Open http://localhost:8080 to load history.</div>`;
      handleProtectedApiUnauthorized();
      return;
    }
    historyList.innerHTML = "";

    fetch("/api/chat-history")
      .then(res => {
        if (res.status === 401) {
          handleProtectedApiUnauthorized();
          return { conversations: [] };
        }
        if (!res.ok) throw new Error(`Failed to load chat history (${res.status})`);
        return res.json();
      })
      .then(data => {
        const convos = data.conversations || [];

        // Filter elements
        const filtered = convos.filter(c =>
          c.title.toLowerCase().includes(filterQuery.toLowerCase()) ||
          c.project.toLowerCase().includes(filterQuery.toLowerCase())
        );

        if (filtered.length === 0) {
          historyList.innerHTML = `<div style="padding: 24px; text-align: center; color: var(--text-muted);">No conversations found.</div>`;
          return;
        }

        filtered.forEach(c => {
          const item = document.createElement("div");
          const isActive = c.id === activeConversationId;
          const isTaskRunning = Boolean(c.active || getRunningTaskForConversation(c.id));
          const hasActiveDot = c.title.includes("Analyzing Risk") || c.title.includes("Debugging Production");

          item.className = "history-item";
          item.innerHTML = `
            <div class="history-item-left">
              <span class="history-item-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>
              <span class="history-item-project">${escapeHtml(c.project)}</span>
            </div>
            <div class="history-item-right">
              ${isTaskRunning ? `<span class="task-spinner-dot" title="Task running"></span>` : (c.time && c.time !== "active" ? `<span>${escapeHtml(c.time)}</span>` : "")}
              ${!isTaskRunning && (hasActiveDot || isActive) ? `<span class="active-dot"></span>` : ""}
            </div>
          `;

          item.addEventListener("click", () => {
            loadConversation(c.id, c.project);
          });

          historyList.appendChild(item);
        });
      })
      .catch(err => console.error("Error loading chat history:", err));
  }

  // Filter conversations list in history as user types
  historySearchInput.addEventListener("input", (e) => {
    renderHistoryList(e.target.value);
  });

  // --- Parallel Multi-Project Task Orchestration & Send Messages ---
  const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));

  function showKookaiToast(message, onClick = null) {
    if (!kookaiToastContainer) return;
    const toast = document.createElement("div");
    toast.className = "kookai-toast";
    toast.innerHTML = `<span>${escapeHtml(message)}</span>`;
    if (typeof onClick === "function") {
      toast.addEventListener("click", () => {
        onClick();
        toast.remove();
      });
    } else {
      toast.addEventListener("click", () => toast.remove());
    }
    kookaiToastContainer.appendChild(toast);
    setTimeout(() => {
      if (toast.isConnected) toast.remove();
    }, 6000);
  }

  function isActiveStatus(status) {
    return status === "running" || status === "queued";
  }

  function getRunningTaskForConversation(cid) {
    if (!cid) return null;
    for (const task of activeTasksMap.values()) {
      if (!isActiveStatus(task.status)) continue;
      if (task.conversationId === cid || task.originalConversationId === cid) {
        return task;
      }
    }
    return null;
  }

  function getRunningTasksForWorkspace(project) {
    if (!project) return [];
    const result = [];
    for (const task of activeTasksMap.values()) {
      if (isActiveStatus(task.status) && task.workspace === project) {
        result.push(task);
      }
    }
    return result;
  }

  function isCurrentViewLocked() {
    if (multiProjectMode && selectedBatchProjects.size >= 1) {
      return false;
    }
    return Boolean(getRunningTaskForConversation(activeConversationId));
  }

  function syncPromptInputLockState() {
    const locked = isCurrentViewLocked();
    if (sendBtn) sendBtn.disabled = locked;
    if (promptTextarea) {
      if (multiProjectMode && selectedBatchProjects.size >= 1) {
        promptTextarea.placeholder = `Send command to ${selectedBatchProjects.size} selected project(s) simultaneously...`;
      } else if (locked) {
        promptTextarea.placeholder = "Task running in this conversation — switch project or click + New Conversation to run another in parallel";
      } else {
        promptTextarea.placeholder = "Ask anything, @ to mention, / for actions (/multi for parallel projects)";
      }
    }
  }

  function renderMultiProjectTargetBar() {
    if (multiProjectModeBtn) {
      multiProjectModeBtn.classList.toggle("active", multiProjectMode);
    }
    if (multiProjectModeLabel) {
      multiProjectModeLabel.textContent = multiProjectMode && selectedBatchProjects.size > 0
        ? `Multi-Project (${selectedBatchProjects.size})`
        : "Multi-Project";
    }
    if (!multiProjectTargetBar) return;
    if (!multiProjectMode) {
      multiProjectTargetBar.classList.add("hidden");
      multiProjectTargetBar.innerHTML = "";
      syncPromptInputLockState();
      return;
    }

    const targets = Array.from(selectedBatchProjects);
    const chipsHtml = targets.map(proj => `
      <span class="multi-project-chip">
        <span>${escapeHtml(proj)}</span>
        <button type="button" data-remove-proj="${escapeHtml(proj)}" aria-label="Remove ${escapeHtml(proj)}">&times;</button>
      </span>
    `).join("");

    multiProjectTargetBar.innerHTML = `
      <span class="multi-project-target-label">
        ${targets.length > 0 ? `Dispatch simultaneously (${targets.length}):` : "Select projects from the folder picker above:"}
      </span>
      ${chipsHtml}
      <button type="button" class="multi-project-clear-btn" data-mp-action="exit">Single Project Mode</button>
    `;
    multiProjectTargetBar.classList.remove("hidden");
    syncPromptInputLockState();
  }

  function toggleMultiProjectMode(forceValue = null) {
    multiProjectMode = typeof forceValue === "boolean" ? forceValue : !multiProjectMode;
    if (multiProjectMode && selectedBatchProjects.size === 0 && currentWorkspace) {
      selectedBatchProjects.add(currentWorkspace);
    }
    renderMultiProjectTargetBar();
    renderWorkspaceDropdown();
  }

  if (multiProjectModeBtn) {
    multiProjectModeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleMultiProjectMode();
      if (multiProjectMode && workspaceDropdown && projectPickerBtn) {
        positionDropdown(projectPickerBtn, workspaceDropdown, "down");
      }
    });
  }

  if (multiProjectTargetBar) {
    multiProjectTargetBar.addEventListener("click", (e) => {
      const remBtn = e.target.closest("[data-remove-proj]");
      if (remBtn) {
        selectedBatchProjects.delete(remBtn.getAttribute("data-remove-proj"));
        renderMultiProjectTargetBar();
        renderWorkspaceDropdown();
        return;
      }
      if (e.target.closest('[data-mp-action="exit"]')) {
        toggleMultiProjectMode(false);
      }
    });
  }

  function renderActiveTasksHeader() {
    const runningList = Array.from(activeTasksMap.values()).filter(t => isActiveStatus(t.status));
    if (activeTasksHeaderBtn) {
      activeTasksHeaderBtn.classList.toggle("hidden", runningList.length === 0);
      if (activeTasksCountText) {
        const projSet = new Set(runningList.map(t => t.workspace));
        activeTasksCountText.textContent = `${runningList.length} Running · ${projSet.size} Project${projSet.size === 1 ? "" : "s"}`;
      }
    }
    if (runningList.length === 0 && activeTasksDropdown) {
      activeTasksDropdown.classList.add("hidden");
    }
    if (activeTasksList) {
      activeTasksList.innerHTML = runningList.map(t => {
        const lastEvent = t.events && t.events.length ? t.events[t.events.length - 1].message : (t.status === "queued" ? "Queued..." : "Thinking...");
        return `
          <div class="active-task-item" data-jump-task="${escapeHtml(t.taskId)}">
            <div class="active-task-info">
              <div class="active-task-proj">
                <span class="task-spinner-dot"></span>
                <span>${escapeHtml(t.workspace || "agy")}</span>
              </div>
              <div class="active-task-msg" title="${escapeHtml(t.message || "")}">${escapeHtml(lastEvent)}</div>
            </div>
            <button type="button" class="typing-cancel-btn" data-stop-task="${escapeHtml(t.taskId)}">■ Stop</button>
          </div>
        `;
      }).join("");
    }
  }

  if (activeTasksHeaderBtn && activeTasksDropdown) {
    activeTasksHeaderBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      activeTasksDropdown.classList.toggle("hidden");
    });
  }

  if (activeTasksList) {
    activeTasksList.addEventListener("click", (e) => {
      const stopBtn = e.target.closest("[data-stop-task]");
      if (stopBtn) {
        e.stopPropagation();
        cancelTaskById(stopBtn.getAttribute("data-stop-task"));
        return;
      }
      const item = e.target.closest("[data-jump-task]");
      if (item) {
        const task = activeTasksMap.get(item.getAttribute("data-jump-task"));
        if (task) {
          activeTasksDropdown?.classList.add("hidden");
          loadConversation(task.conversationId || task.originalConversationId, task.workspace);
        }
      }
    });
  }

  if (stopAllActiveTasksBtn) {
    stopAllActiveTasksBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        await fetch("/api/chat-tasks/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({})
        });
        await pollAllActiveTasksTick();
      } catch (err) {
        console.error("Error stopping all active tasks:", err);
      }
    });
  }

  async function cancelTaskById(taskId) {
    if (!taskId) return;
    try {
      const res = await fetch(`/api/chat-tasks/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      if (!res.ok) {
        console.warn("Failed to cancel chat task:", res.status);
      }
      await pollAllActiveTasksTick();
    } catch (err) {
      console.error("Error cancelling chat task:", err);
    }
  }

  async function cancelActivePrompt() {
    const task = getRunningTaskForConversation(activeConversationId);
    if (task?.taskId) {
      await cancelTaskById(task.taskId);
      return;
    }
    if (activeConversationId) {
      try {
        await fetch("/api/chat-tasks/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ conversation_id: activeConversationId })
        });
      } catch (err) {
        console.error("Error cancelling task by conversation:", err);
      }
    }
  }

  function renderBatchDispatchCard(batchId, message, tasks) {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.setAttribute("data-batch-card-id", batchId);

    const avatar = document.createElement("div");
    avatar.className = "avatar assistant";
    avatar.textContent = "G";

    const card = document.createElement("div");
    card.className = "batch-dispatch-card";
    card.innerHTML = `
      <div class="batch-dispatch-header">
        <div>
          <div class="batch-dispatch-title">Multi-Project Parallel Execution (${tasks.length} Projects)</div>
          <div class="batch-dispatch-subtitle">${escapeHtml(message.length > 90 ? message.slice(0, 90) + "..." : message)}</div>
        </div>
        <button type="button" class="typing-cancel-btn" data-cancel-batch="${escapeHtml(batchId)}">■ Stop All</button>
      </div>
      <div class="batch-task-rows">
        ${tasks.map(t => `
          <div class="batch-task-row" data-batch-task-row="${escapeHtml(t.task_id)}">
            <div class="batch-task-left">
              <div class="batch-task-top">
                <span class="batch-task-project">${escapeHtml(t.workspace)}</span>
                <span class="batch-status-pill running" data-batch-status="${escapeHtml(t.task_id)}">Running</span>
              </div>
              <div class="batch-task-progress" data-batch-progress="${escapeHtml(t.task_id)}">Starting in ${escapeHtml(t.workspace)}...</div>
            </div>
            <div class="batch-task-actions">
              <button type="button" class="batch-open-btn" data-open-task="${escapeHtml(t.task_id)}">Open Chat</button>
              <button type="button" class="typing-cancel-btn" data-stop-batch-task="${escapeHtml(t.task_id)}">■</button>
            </div>
          </div>
        `).join("")}
      </div>
    `;

    card.addEventListener("click", async (e) => {
      const stopBatchBtn = e.target.closest("[data-cancel-batch]");
      if (stopBatchBtn) {
        await fetch("/api/chat-tasks/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ batch_id: stopBatchBtn.getAttribute("data-cancel-batch") })
        });
        await pollAllActiveTasksTick();
        return;
      }
      const stopOneBtn = e.target.closest("[data-stop-batch-task]");
      if (stopOneBtn) {
        await cancelTaskById(stopOneBtn.getAttribute("data-stop-batch-task"));
        return;
      }
      const openBtn = e.target.closest("[data-open-task]");
      if (openBtn) {
        const tId = openBtn.getAttribute("data-open-task");
        const rec = activeTasksMap.get(tId);
        const targetCid = openBtn.getAttribute("data-resolved-cid") || rec?.conversationId || rec?.originalConversationId;
        const targetWs = openBtn.getAttribute("data-workspace") || rec?.workspace;
        if (targetCid && targetWs) {
          toggleMultiProjectMode(false);
          loadConversation(targetCid, targetWs);
        }
      }
    });

    row.appendChild(avatar);
    row.appendChild(card);
    messagesContainer.appendChild(row);
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function updateBatchCardTaskUI(taskRecord, finalData = null) {
    const rowEl = document.querySelector(`[data-batch-task-row="${CSS.escape(taskRecord.taskId)}"]`);
    if (!rowEl) return;
    const statusEl = rowEl.querySelector(`[data-batch-status="${CSS.escape(taskRecord.taskId)}"]`);
    const progEl = rowEl.querySelector(`[data-batch-progress="${CSS.escape(taskRecord.taskId)}"]`);
    const stopBtn = rowEl.querySelector(`[data-stop-batch-task="${CSS.escape(taskRecord.taskId)}"]`);
    const openBtn = rowEl.querySelector(`[data-open-task="${CSS.escape(taskRecord.taskId)}"]`);

    const resolvedCid = finalData?.conversation_id || taskRecord.conversationId || taskRecord.originalConversationId;
    if (openBtn) {
      openBtn.setAttribute("data-resolved-cid", resolvedCid || "");
      openBtn.setAttribute("data-workspace", taskRecord.workspace || "");
    }

    const status = taskRecord.status;
    if (statusEl) {
      statusEl.className = `batch-status-pill ${status}`;
      statusEl.textContent = status === "success"
        ? "Completed"
        : status === "queued"
          ? "Queued"
          : status === "cancelled"
            ? "Cancelled"
            : status === "error"
              ? "Failed"
              : "Running";
    }
    if (progEl) {
      if (finalData?.reply) {
        const summaryLine = String(finalData.reply).replace(/\s+/g, " ").trim().slice(0, 140);
        progEl.textContent = summaryLine || "Finished";
      } else if (taskRecord.events && taskRecord.events.length) {
        progEl.textContent = taskRecord.events[taskRecord.events.length - 1].message;
      }
    }
    if (!isActiveStatus(status) && stopBtn) {
      stopBtn.remove();
    }
    if (taskRecord.batchId) {
      const cardEl = document.querySelector(`[data-batch-card-id="${CSS.escape(taskRecord.batchId)}"]`);
      if (cardEl) {
        const anyStillActive = Array.from(activeTasksMap.values()).some(
          t => t.batchId === taskRecord.batchId && isActiveStatus(t.status)
        );
        if (!anyStillActive) {
          cardEl.querySelector("[data-cancel-batch]")?.remove();
        }
      }
    }
  }

  function applyFinishedTaskToUI(taskRecord, resultPayload) {
    const data = resultPayload || { status: taskRecord.status, reply: "⏹️ **Prompt cancelled by user**" };
    const resolvedCid = data.conversation_id || taskRecord.conversationId || taskRecord.originalConversationId;
    const isViewingThisConversation = (
      activeConversationId === taskRecord.originalConversationId
      || activeConversationId === taskRecord.conversationId
      || (resolvedCid && activeConversationId === resolvedCid)
    );

    updateBatchCardTaskUI(taskRecord, data);

    if (isViewingThisConversation) {
      if (loadingConvoId && loadingConvoId === activeConversationId) {
        loadConversation(resolvedCid || activeConversationId, taskRecord.workspace);
        loadProjectsAndConversations();
        fetchUsageLimits();
        return;
      }
      welcomeScreen.classList.add("hidden");
      const indicator = messagesContainer.querySelector(`.typing-row[data-task-id="${CSS.escape(taskRecord.taskId)}"]`)
        || messagesContainer.querySelector(".typing-row");
      if (indicator) indicator.remove();

      if (data.status === "success") {
        appendMessage("assistant", data.reply, false, data.metrics || null);
        if (resolvedCid && resolvedCid !== activeConversationId) {
          activeConversationId = resolvedCid;
          let displayTitle = taskRecord.message || "Conversation";
          if (displayTitle.length > 40) displayTitle = displayTitle.slice(0, 40) + "...";
          if (headerConvo) headerConvo.textContent = displayTitle;
        }
      } else if (data.status === "cancelled") {
        appendMessage("assistant", data.reply || "⏹️ **Prompt cancelled by user**");
      } else {
        appendMessage("assistant", data.reply || "⚠️ Error processing your prompt. Please try again.");
      }
    } else {
      const statusPrefix = data.status === "success" ? "✓" : (data.status === "cancelled" ? "⏹" : "⚠️");
      const preview = (taskRecord.message || "Task").slice(0, 36);
      showKookaiToast(
        `${statusPrefix} [${taskRecord.workspace}] ${data.status === "success" ? "Completed" : "Finished"}: "${preview}" — Click to view`,
        () => {
          if (resolvedCid) {
            toggleMultiProjectMode(false);
            loadConversation(resolvedCid, taskRecord.workspace);
          }
        }
      );
    }

    loadProjectsAndConversations();
    fetchUsageLimits();
  }

  async function pollAllActiveTasksTick() {
    if (taskPollInFlight || !canUseProtectedWorkspaceApis()) return;
    taskPollInFlight = true;
    try {
      const activeIds = Array.from(activeTasksMap.keys());
      await Promise.all(activeIds.map(async (taskId) => {
        const record = activeTasksMap.get(taskId);
        if (!record || record.isPendingStart) return;
        try {
          const pollRes = await fetch(`/api/chat-tasks/${encodeURIComponent(taskId)}?after=${record.lastSeq}`);
          if (pollRes.status === 404) {
            activeTasksMap.delete(taskId);
            return;
          }
          if (!pollRes.ok) return;
          const taskData = await pollRes.json();
          record.status = taskData.status || record.status;
          if (taskData.conversation_id) {
            record.conversationId = taskData.conversation_id;
          }
          if (Array.isArray(taskData.events) && taskData.events.length) {
            taskData.events.forEach(ev => {
              record.events.push(ev);
              record.lastSeq = Math.max(record.lastSeq, ev.seq);
            });
            const indicator = messagesContainer.querySelector(`.typing-row[data-task-id="${CSS.escape(taskId)}"]`);
            if (indicator) {
              updateTypingProgress(indicator, record.events, taskId);
            }
          }
          updateBatchCardTaskUI(record);

          if (taskData.status === "success" || taskData.status === "error" || taskData.status === "cancelled") {
            activeTasksMap.delete(taskId);
            applyFinishedTaskToUI(record, taskData.result || {
              status: taskData.status,
              reply: taskData.status === "cancelled" ? "⏹️ **Prompt cancelled by user**" : "⚠️ Task ended.",
              conversation_id: taskData.conversation_id
            });
          }
        } catch (err) {
          console.warn("Error polling task", taskId, err);
        }
      }));

      renderActiveTasksHeader();
      renderProjectsTree();
      renderWorkspaceDropdown();
      syncPromptInputLockState();

      if (activeTasksMap.size === 0 && taskPollerTimer) {
        clearInterval(taskPollerTimer);
        taskPollerTimer = null;
      }
    } finally {
      taskPollInFlight = false;
    }
  }

  function ensureTaskPollerRunning() {
    renderActiveTasksHeader();
    renderProjectsTree();
    renderWorkspaceDropdown();
    syncPromptInputLockState();
    if (!taskPollerTimer && activeTasksMap.size > 0) {
      taskPollerTimer = setInterval(pollAllActiveTasksTick, 1200);
    }
  }

  async function syncServerActiveTasks() {
    if (!canUseProtectedWorkspaceApis()) return;
    try {
      const res = await fetch("/api/chat-tasks?active_only=true");
      if (!res.ok) return;
      const data = await res.json();
      const tasks = Array.isArray(data.tasks) ? data.tasks : [];
      tasks.forEach(t => {
        if (!t.task_id || activeTasksMap.has(t.task_id)) return;
        const events = Array.isArray(t.events) ? t.events : [];
        const lastSeq = events.reduce((acc, ev) => Math.max(acc, ev.seq ?? -1), -1);
        activeTasksMap.set(t.task_id, {
          taskId: t.task_id,
          batchId: t.batch_id || null,
          workspace: t.workspace || "agy",
          conversationId: t.conversation_id,
          originalConversationId: t.original_conversation_id || t.conversation_id,
          message: t.message || "",
          status: t.status || "running",
          events,
          lastSeq,
        });
      });
      if (activeTasksMap.size > 0) {
        ensureTaskPollerRunning();
        const currentLive = getRunningTaskForConversation(activeConversationId);
        if (currentLive && !messagesContainer.querySelector(`.typing-row[data-task-id="${CSS.escape(currentLive.taskId)}"]`)) {
          const indicator = appendTypingIndicator(currentLive.taskId);
          if (currentLive.events.length) {
            updateTypingProgress(indicator, currentLive.events, currentLive.taskId);
          }
        }
      }
    } catch (err) {
      console.warn("Could not sync active tasks:", err);
    }
  }

  async function sendBatchMessage(message, targetProjects) {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      return;
    }
    if (!welcomeScreen.classList.contains("hidden")) {
      welcomeScreen.classList.add("hidden");
    }

    appendMessage("user", `[Multi-Project → ${targetProjects.join(", ")}]\n\n${message}`);
    try {
      const res = await fetch("/api/chat-tasks/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          model: currentModel,
          provider: currentProvider,
          effort: ["claude", "xai", "muse"].includes(currentProvider) ? currentClaudeEffort : currentCodexEffort,
          speed: currentCodexSpeed,
          thinking: currentProvider === "local" ? currentLocalThinking : currentClaudeThinking,
          workspaces: targetProjects,
          target: currentTarget,
        })
      });
      const data = await res.json();
      if (!res.ok || !Array.isArray(data.tasks)) {
        throw new Error(data.detail || "Failed to start multi-project batch");
      }

      renderBatchDispatchCard(data.batch_id, message, data.tasks);
      data.tasks.forEach(t => {
        activeTasksMap.set(t.task_id, {
          taskId: t.task_id,
          batchId: data.batch_id,
          workspace: t.workspace,
          conversationId: t.conversation_id,
          originalConversationId: t.conversation_id,
          message,
          status: t.status || "running",
          events: [],
          lastSeq: -1,
        });
      });
      ensureTaskPollerRunning();
    } catch (err) {
      console.error("Batch task error:", err);
      appendMessage("assistant", `⚠️ ${err.message || "Failed to dispatch multi-project tasks."}`);
    }
  }

  async function sendDirectMessage(message) {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      appendMessage("assistant", "⚠️ Please sign in with Google before sending messages from the Cloudflare URL.");
      return;
    }
    if (!welcomeScreen.classList.contains("hidden")) {
      welcomeScreen.classList.add("hidden");
    }

    const requestConvoId = activeConversationId || generateUUID();
    activeConversationId = requestConvoId;
    const hadPendingUpload = pendingUploadedConvoIds.delete(requestConvoId);
    const requestWorkspace = currentWorkspace || "agy";
    const pendingKey = `pending_${generateUUID()}`;

    if (message || !hadPendingUpload) {
      appendMessage("user", message);
    }
    const typingIndicator = appendTypingIndicator();

    activeTasksMap.set(pendingKey, {
      taskId: pendingKey,
      isPendingStart: true,
      batchId: null,
      workspace: requestWorkspace,
      conversationId: requestConvoId,
      originalConversationId: requestConvoId,
      message,
      status: "running",
      events: [],
      lastSeq: -1,
    });
    renderActiveTasksHeader();
    renderProjectsTree();
    renderWorkspaceDropdown();
    syncPromptInputLockState();

    try {
      const startResponse = await fetch("/api/chat-tasks", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          message: message,
          model: currentModel,
          provider: currentProvider,
          effort: ["claude", "xai", "muse"].includes(currentProvider) ? currentClaudeEffort : currentCodexEffort,
          speed: currentCodexSpeed,
          thinking: currentProvider === "local" ? currentLocalThinking : currentClaudeThinking,
          workspace: requestWorkspace,
          target: currentTarget,
          conversation_id: requestConvoId
        })
      });
      const startData = await startResponse.json();
      activeTasksMap.delete(pendingKey);
      const stillViewingRequestConvo = (activeConversationId === requestConvoId);

      if (startResponse.status === 409) {
        if (stillViewingRequestConvo && typingIndicator.isConnected) {
          typingIndicator.remove();
        }
        showKookaiToast(`⚠️ ${startData.detail || "This conversation is already running a task."}`);
        renderActiveTasksHeader();
        renderProjectsTree();
        syncPromptInputLockState();
        return;
      }
      if (!startResponse.ok || !startData.task_id) {
        throw new Error(startData.detail || "Failed to start chat task");
      }

      if (stillViewingRequestConvo) {
        const targetIndicator = typingIndicator.isConnected
          ? typingIndicator
          : (messagesContainer.querySelector(".typing-row") || appendTypingIndicator(startData.task_id));
        targetIndicator.setAttribute("data-task-id", startData.task_id);
        bindTypingCancelButton(targetIndicator, startData.task_id);
      }

      activeTasksMap.set(startData.task_id, {
        taskId: startData.task_id,
        batchId: null,
        workspace: requestWorkspace,
        conversationId: requestConvoId,
        originalConversationId: requestConvoId,
        message,
        status: startData.status || "running",
        events: [],
        lastSeq: -1,
      });
      ensureTaskPollerRunning();
    } catch (err) {
      activeTasksMap.delete(pendingKey);
      console.error("Chat task error:", err);
      if (activeConversationId === requestConvoId) {
        if (typingIndicator.isConnected) typingIndicator.remove();
        appendMessage("assistant", `⚠️ ${err.message || "Network or server error. Please try again."}`);
      } else {
        showKookaiToast(`⚠️ [${requestWorkspace}] ${err.message || "Failed to start task."}`);
      }
      renderActiveTasksHeader();
      renderProjectsTree();
      renderWorkspaceDropdown();
      syncPromptInputLockState();
    }
  }

  function sendMessage() {
    if (isCurrentViewLocked()) return;
    const message = promptTextarea.value.trim();
    const hasPendingUpload = Boolean(activeConversationId && pendingUploadedConvoIds.has(activeConversationId));
    if (!message && !hasPendingUpload) return;

    // Support inline `/multi projA,projB <prompt>` or `/multi` toggle
    if (message.toLowerCase() === "/multi") {
      promptTextarea.value = "";
      adjustTextareaHeight();
      toggleMultiProjectMode(true);
      if (workspaceDropdown && projectPickerBtn) {
        positionDropdown(projectPickerBtn, workspaceDropdown, "down");
      }
      return;
    }
    const multiMatch = message.match(/^\/multi\s+([^\s]+)\s+([\s\S]+)$/i);
    if (multiMatch) {
      const parsedProjects = multiMatch[1]
        .split(",")
        .map(s => s.trim())
        .filter(Boolean);
      const actualPrompt = multiMatch[2].trim();
      if (parsedProjects.length > 0 && actualPrompt) {
        promptTextarea.value = "";
        adjustTextareaHeight();
        autocompletePopup.classList.add("hidden");
        isSuggesting = false;
        sendBatchMessage(actualPrompt, parsedProjects);
        return;
      }
    }

    if (multiProjectMode) {
      const targets = Array.from(selectedBatchProjects);
      if (targets.length === 0) {
        showKookaiToast("Select at least one project in the folder picker first.");
        if (workspaceDropdown && projectPickerBtn) {
          positionDropdown(projectPickerBtn, workspaceDropdown, "down");
        }
        return;
      }
      promptTextarea.value = "";
      adjustTextareaHeight();
      autocompletePopup.classList.add("hidden");
      isSuggesting = false;
      if (targets.length === 1) {
        currentWorkspace = targets[0];
        if (headerProject) headerProject.textContent = currentWorkspace;
        if (!hasPendingUpload) {
          startNewConversation({ preserveMultiProject: true });
        }
        sendDirectMessage(message);
      } else {
        sendBatchMessage(message, targets);
      }
      return;
    }

    promptTextarea.value = "";
    adjustTextareaHeight();
    autocompletePopup.classList.add("hidden");
    isSuggesting = false;

    sendDirectMessage(message);
  }

  sendBtn.addEventListener("click", sendMessage);

  // --- Web Speech API microphone handler ---
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = "th-TH";

    recognition.onstart = () => {
      isRecording = true;
      micBtn.classList.add("recording");
    };

    recognition.onend = () => {
      isRecording = false;
      micBtn.classList.remove("recording");
    };

    recognition.onresult = (event) => {
      const speechToText = event.results[0][0].transcript;
      const start = promptTextarea.selectionStart;
      const end = promptTextarea.selectionEnd;
      const currentVal = promptTextarea.value;
      promptTextarea.value = currentVal.substring(0, start) + speechToText + currentVal.substring(end);
      promptTextarea.focus();
      adjustTextareaHeight();
    };

    recognition.onerror = (event) => {
      console.error("Speech Recognition Error:", event.error);
      isRecording = false;
      micBtn.classList.remove("recording");
    };
  } else {
    micBtn.setAttribute("title", "Voice typing not supported on this browser");
    micBtn.style.opacity = "0.5";
  }

  micBtn.addEventListener("click", () => {
    if (!recognition) return;
    if (isRecording) {
      recognition.stop();
    } else {
      recognition.start();
    }
  });

  // --- Auto-resize Textarea ---
  function adjustTextareaHeight() {
    promptTextarea.style.height = "auto";
    promptTextarea.style.height = Math.min(promptTextarea.scrollHeight, 200) + "px";
  }
  promptTextarea.addEventListener("input", adjustTextareaHeight);

  // --- Autocomplete Tags & Commands System ---
  const slashCommands = [
    { name: "/multi", desc: "Command multiple projects simultaneously (e.g. /multi projA,projB <task>)", type: "Command" },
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
    { name: "/help", desc: "Show prompt help context panel", type: "Command" }
  ];

  function showAutocomplete() {
    autocompletePopup.innerHTML = "";
    if (suggestionList.length === 0) {
      autocompletePopup.classList.add("hidden");
      isSuggesting = false;
      return;
    }

    suggestionList.forEach((item, idx) => {
      const div = document.createElement("div");
      div.className = `autocomplete-item ${idx === suggestionIndex ? "selected" : ""}`;

      let leftSymbol = item.name.charAt(0);
      let nameText = item.name;
      let descText = item.desc;
      let rightText = item.type;

      div.innerHTML = `
        <div class="autocomplete-item-left">
          <span class="autocomplete-symbol">${leftSymbol}</span>
          <span class="autocomplete-text">${nameText.slice(1)}</span>
          <span class="autocomplete-desc">— ${descText}</span>
        </div>
        <div class="autocomplete-item-right">${rightText}</div>
      `;

      div.addEventListener("click", () => {
        selectAutocompleteItem(item);
      });

      autocompletePopup.appendChild(div);
    });

    autocompletePopup.classList.remove("hidden");
    isSuggesting = true;
  }

  function selectAutocompleteItem(item) {
    const text = promptTextarea.value;
    const cursor = promptTextarea.selectionStart;
    const textBeforeCursor = text.substring(0, cursor);
    const triggerIndex = textBeforeCursor.lastIndexOf(suggestionType);

    if (triggerIndex !== -1) {
      const textAfterCursor = text.substring(cursor);
      promptTextarea.value = textBeforeCursor.substring(0, triggerIndex) + item.name + " " + textAfterCursor;
      promptTextarea.focus();

      const newCursorPos = triggerIndex + item.name.length + 1;
      promptTextarea.setSelectionRange(newCursorPos, newCursorPos);
    }

    autocompletePopup.classList.add("hidden");
    isSuggesting = false;
    adjustTextareaHeight();
  }

  function filterSuggestions() {
    const text = promptTextarea.value;
    const cursor = promptTextarea.selectionStart;
    const textBeforeCursor = text.substring(0, cursor);
    const lastWord = textBeforeCursor.split(/\s+/).pop();

    if (lastWord.startsWith("/")) {
      suggestionType = "/";
      suggestionQuery = lastWord;
      suggestionList = slashCommands.filter(c => c.name.startsWith(suggestionQuery));
      suggestionIndex = Math.min(suggestionIndex, suggestionList.length - 1);
      if (suggestionIndex < 0) suggestionIndex = 0;
      showAutocomplete();
    } else if (lastWord.startsWith("@")) {
      suggestionType = "@";
      suggestionQuery = lastWord;
      suggestionList = workspaceFiles
        .map(f => ({ name: "@" + f.name, desc: f.type + " (" + f.size + ")", type: "File" }))
        .filter(f => f.name.toLowerCase().includes(suggestionQuery.toLowerCase()));
      suggestionIndex = Math.min(suggestionIndex, suggestionList.length - 1);
      if (suggestionIndex < 0) suggestionIndex = 0;
      showAutocomplete();
    } else {
      autocompletePopup.classList.add("hidden");
      isSuggesting = false;
    }
  }

  promptTextarea.addEventListener("keydown", (e) => {
    if (isSuggesting) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        suggestionIndex = (suggestionIndex + 1) % suggestionList.length;
        showAutocomplete();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        suggestionIndex = (suggestionIndex - 1 + suggestionList.length) % suggestionList.length;
        showAutocomplete();
      } else if (e.key === "Enter" || e.key === "Tab") {
        e.preventDefault();
        if (suggestionList[suggestionIndex]) {
          selectAutocompleteItem(suggestionList[suggestionIndex]);
        }
      } else if (e.key === "Escape") {
        e.preventDefault();
        autocompletePopup.classList.add("hidden");
        isSuggesting = false;
      }
    } else {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (isCurrentViewLocked()) return;
        sendMessage();
      } else if (e.key === "Escape" && getRunningTaskForConversation(activeConversationId)) {
        e.preventDefault();
        cancelActivePrompt();
      }
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && getRunningTaskForConversation(activeConversationId)) {
      cancelActivePrompt();
    }
  });

  promptTextarea.addEventListener("input", filterSuggestions);
  promptTextarea.addEventListener("keyup", (e) => {
    if (e.key === "Backspace" || e.key === "Delete") {
      filterSuggestions();
    }
  });

  // --- Rendering Helpers ---
  function resolveHostMediaSource(src) {
    let value = (src || "").trim();
    if (value.startsWith("<") && value.endsWith(">")) {
      value = value.slice(1, -1).trim();
    }

    const isServerFileUri = value.startsWith("file:///") &&
      /^\/(?:root|home|opt|var|tmp|mnt|srv|workspace|Users)\//i.test(
        value.slice("file://".length),
      );
    const isAbsoluteServerPath = /^\/(?:root|home|opt|var|tmp|mnt|srv|workspace|Users)\//i.test(value);
    const windowsPathMatch = value.match(/^(?:file:\/\/\/?)?([a-zA-Z]:[\\/].+)$/);
    if (isServerFileUri || isAbsoluteServerPath || windowsPathMatch) {
      let serverPath = windowsPathMatch
        ? windowsPathMatch[1]
        : (isServerFileUri ? value.slice("file://".length) : value);
      try {
        serverPath = decodeURIComponent(serverPath);
      } catch (e) {
        // Preserve the path when a model returns malformed escaping.
      }
      const filename = serverPath.split(/[\\/]/).pop() || "media";
      return `/api/media/${encodeURIComponent(filename)}?path=${encodeURIComponent(serverPath)}`;
    }
    return value;
  }

  function isVideoMediaSource(src) {
    if (!src) return false;
    const normalized = resolveHostMediaSource(src);
    let candidate = normalized;
    try {
      const parsed = new URL(normalized, window.location.href);
      const pathParam = parsed.searchParams.get("path");
      if (pathParam) candidate = pathParam;
    } catch (e) {
      // Keep the original source when it is not a valid URL yet.
    }
    return /\.(mp4|webm|mov|m4v|3gp|avi|mkv)(?:[?#]|$)/i.test(candidate);
  }

  function isAudioMediaSource(src) {
    if (!src) return false;
    const normalized = resolveHostMediaSource(src);
    let candidate = normalized;
    try {
      const parsed = new URL(normalized, window.location.href);
      const pathParam = parsed.searchParams.get("path");
      if (pathParam) candidate = pathParam;
    } catch (e) {
      // Keep the original source when it is not a valid URL yet.
    }
    return /\.(mp3|m4a|wav|aac|ogg|oga|opus|flac|weba)(?:[?#]|$)/i.test(candidate);
  }

  function getCanonicalMediaKey(src) {
    if (!src) return "";
    let value = resolveHostMediaSource(src).trim();
    if (value.startsWith("<") && value.endsWith(">")) value = value.slice(1, -1).trim();
    if (value.startsWith("file:///")) value = value.slice("file://".length);
    else if (value.startsWith("file://")) value = value.slice("file://".length);
    try {
      const parsed = new URL(value, window.location.href);
      const pathParam = parsed.searchParams.get("path");
      if (pathParam) return decodeURIComponent(pathParam);
      return decodeURIComponent(parsed.pathname);
    } catch (e) {
      return decodeURIComponent(value);
    }
  }

  function createInlineAudioElement(src) {
    const audio = document.createElement("audio");
    audio.className = "message-audio";
    audio.controls = true;
    audio.preload = "metadata";
    audio.src = src;
    audio.setAttribute("aria-label", "Audio attachment");
    return audio;
  }

  function upgradeInlineVideoImages(container) {
    const seenVideos = new Set();
    const seenAudios = new Set();
    const companionImgVideoKeys = new Set();
    const companionImgAudioKeys = new Set();

    container.querySelectorAll("img[src]").forEach((img) => {
      const src = resolveHostMediaSource(img.getAttribute("src") || "");
      if (isVideoMediaSource(src)) {
        companionImgVideoKeys.add(getCanonicalMediaKey(src));
      } else if (isAudioMediaSource(src)) {
        companionImgAudioKeys.add(getCanonicalMediaKey(src));
      }
    });

    container.querySelectorAll("img[src], a[href]").forEach((element) => {
      const sourceAttribute = element.tagName === "A" ? "href" : "src";
      const originalSrc = element.getAttribute(sourceAttribute) || "";
      const src = resolveHostMediaSource(originalSrc);

      if (isAudioMediaSource(src)) {
        const key = getCanonicalMediaKey(src);
        if (element.tagName === "A") {
          element.setAttribute("href", src);
          element.setAttribute("target", "_blank");
          element.setAttribute("rel", "noopener noreferrer");
          if (companionImgAudioKeys.has(key) || seenAudios.has(key)) {
            return;
          }
          seenAudios.add(key);
          element.insertAdjacentElement("afterend", createInlineAudioElement(src));
          return;
        }
        if (seenAudios.has(key)) {
          element.remove();
          return;
        }
        seenAudios.add(key);
        element.replaceWith(createInlineAudioElement(src));
        return;
      }

      if (!isVideoMediaSource(src)) {
        if (src !== originalSrc) element.setAttribute(sourceAttribute, src);
        return;
      }

      const key = getCanonicalMediaKey(src);

      // If this is an <a> tag and a companion <img> exists for the same video, keep <a> as a text link
      if (element.tagName === "A" && companionImgVideoKeys.has(key)) {
        element.setAttribute("href", src);
        return;
      }

      // If we have already created a video player for this canonical video in this container, do not duplicate
      if (seenVideos.has(key)) {
        if (element.tagName === "A") {
          element.setAttribute("href", src);
        } else {
          element.remove();
        }
        return;
      }

      seenVideos.add(key);
      const video = document.createElement("video");
      video.className = "message-video";
      video.controls = true;
      video.preload = "metadata";
      video.playsInline = true;
      video.src = src;
      video.setAttribute("aria-label", "Generated video");
      video.addEventListener("ended", () => {
        try {
          video.currentTime = 0;
          video.pause();
        } catch (e) {}
      });
      element.replaceWith(video);
    });
  }

  function formatResponseMetricsParts(metrics) {
    if (!metrics || typeof metrics !== "object") return null;
    if (metrics.is_estimated === true || metrics.estimated === true) return null;
    const tps = metrics.tok_per_sec;
    const outTokens = metrics.output_tokens;
    if (typeof tps !== "number" || !Number.isFinite(tps) || tps <= 0 || tps > 100000) {
      return null;
    }
    if (
      typeof outTokens !== "number" ||
      !Number.isFinite(outTokens) ||
      !Number.isInteger(outTokens) ||
      outTokens <= 0
    ) {
      return null;
    }
    const details = [`${outTokens.toLocaleString("en-US")} tok`];
    const durMs = metrics.duration_ms;
    if (typeof durMs === "number" && Number.isFinite(durMs) && durMs > 0) {
      const sec = durMs / 1000;
      if (sec < 60) {
        details.push(`${sec.toFixed(1)}s`);
      } else {
        const mins = Math.floor(sec / 60);
        const rem = Math.round(sec % 60);
        details.push(`${mins}m ${rem}s`);
      }
    }
    return {
      speed: `⚡ ${tps.toFixed(1)} tok/s`,
      details,
    };
  }

  function appendMessage(role, content, isDisabled = false, metrics = null) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    let questionPayload = null;
    if (role === "assistant") {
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
        if (parsed && parsed.type === "question" && typeof parsed.question === "string" && Array.isArray(parsed.options)) {
          questionPayload = parsed;
        }
      } catch(e) {}
    }

    if (questionPayload) {
      renderQuestionCard(bubble, questionPayload, isDisabled);
    } else {
      bubble.innerHTML = window.marked ? window.marked.parse(content) : content;
      upgradeInlineVideoImages(bubble);
      if (role === "assistant") {
        const metricsParts = formatResponseMetricsParts(metrics);
        if (metricsParts) {
          const footer = document.createElement("div");
          footer.className = "message-metrics-footer";
          footer.setAttribute("aria-label", "Response generation speed");

          const speedSpan = document.createElement("span");
          speedSpan.className = "message-metrics-speed";
          speedSpan.textContent = metricsParts.speed;
          footer.appendChild(speedSpan);

          metricsParts.details.forEach((detail) => {
            const sep = document.createElement("span");
            sep.className = "message-metrics-sep";
            sep.textContent = "·";
            footer.appendChild(sep);

            const item = document.createElement("span");
            item.textContent = detail;
            footer.appendChild(item);
          });

          bubble.appendChild(footer);
        }
      }
    }

    if (role !== "user") {
      const avatar = document.createElement("div");
      avatar.className = `avatar ${role}`;
      avatar.textContent = "G";
      row.appendChild(avatar);
    }

    row.appendChild(bubble);
    messagesContainer.appendChild(row);
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function renderQuestionCard(container, qObj, isDisabled = false) {
    const card = document.createElement("div");
    card.className = "question-card-container" + (isDisabled ? " disabled" : "");

    const title = document.createElement("div");
    title.className = "question-title-text";
    title.textContent = qObj.question;
    card.appendChild(title);

    let selectedOptionText = "";

    qObj.options.forEach((opt, idx) => {
      const row = document.createElement("div");
      row.className = "question-option-row";
      row.innerHTML = `
        <div class="question-option-num">${idx + 1}</div>
        <div class="question-option-text">${opt}</div>
      `;
      row.addEventListener("click", () => {
        if (isDisabled || card.classList.contains("disabled")) return;
        card.querySelectorAll(".question-option-row").forEach(r => r.classList.remove("selected"));
        row.classList.add("selected");
        selectedOptionText = opt;
      });
      card.appendChild(row);
    });

    if (qObj.allow_other) {
      const otherRow = document.createElement("div");
      otherRow.className = "question-option-row";
      otherRow.innerHTML = `
        <div class="question-option-num">${qObj.options.length + 1}</div>
        <div class="question-option-text" style="display: flex; align-items: center; gap: 8px; flex-grow: 1;">
          <span style="flex-shrink:0;">Other:</span>
          <input type="text" class="question-other-input" placeholder="Write your answer..." />
        </div>
      `;
      const input = otherRow.querySelector(".question-other-input");
      if (isDisabled) {
        input.disabled = true;
      }
      input.addEventListener("click", (e) => e.stopPropagation());
      input.addEventListener("input", () => {
        selectedOptionText = input.value;
      });
      otherRow.addEventListener("click", () => {
        if (isDisabled || card.classList.contains("disabled")) return;
        card.querySelectorAll(".question-option-row").forEach(r => r.classList.remove("selected"));
        otherRow.classList.add("selected");
        selectedOptionText = input.value;
        input.focus();
      });
      card.appendChild(otherRow);
    }

    if (!isDisabled) {
      const actions = document.createElement("div");
      actions.className = "question-actions-row";

      const skipBtn = document.createElement("button");
      skipBtn.className = "question-skip-btn";
      skipBtn.textContent = "Skip";
      skipBtn.addEventListener("click", () => {
        if (card.classList.contains("disabled")) return;
        card.classList.add("disabled");
        sendDirectMessage("Skip");
      });

      const submitBtn = document.createElement("button");
      submitBtn.className = "question-submit-btn";
      submitBtn.textContent = "Submit \u21B5";
      submitBtn.addEventListener("click", () => {
        if (card.classList.contains("disabled")) return;
        if (!selectedOptionText.trim()) {
          alert("Please select an option or write an answer!");
          return;
        }
        card.classList.add("disabled");
        sendDirectMessage(selectedOptionText);
      });

      actions.appendChild(skipBtn);
      actions.appendChild(submitBtn);
      card.appendChild(actions);
    }

    container.appendChild(card);
  }

  function bindTypingCancelButton(row, taskId = null) {
    const cancelBtn = row?.querySelector(".typing-cancel-btn");
    if (!cancelBtn) return;
    cancelBtn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      const resolvedTaskId = taskId || row.getAttribute("data-task-id");
      if (resolvedTaskId) {
        cancelTaskById(resolvedTaskId);
      } else {
        cancelActivePrompt();
      }
    };
  }

  function appendTypingIndicator(taskId = null) {
    const row = document.createElement("div");
    row.className = "message-row assistant typing-row";
    if (taskId) {
      row.setAttribute("data-task-id", taskId);
    }

    const avatar = document.createElement("div");
    avatar.className = "avatar assistant";
    avatar.textContent = "G";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.innerHTML = `
      <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px;">
        <div class="typing-dots">
          <span></span>
          <span></span>
          <span></span>
        </div>
        <button type="button" class="typing-cancel-btn" title="Stop prompt (Cancel)">
          <span>■</span> Stop
        </button>
      </div>
    `;

    bindTypingCancelButton(row, taskId);

    row.appendChild(avatar);
    row.appendChild(bubble);
    messagesContainer.appendChild(row);
    chatScroll.scrollTop = chatScroll.scrollHeight;

    return row;
  }

  function updateTypingProgress(row, events, taskId = null) {
    if (!row || !events.length) return;
    const bubble = row.querySelector(".message-bubble");
    if (!bubble) return;

    const lines = events.slice(-8).map(event => {
      const marker = event.type === "error" ? "Error" : "Progress";
      return `- **${marker}:** ${event.message}`;
    }).join("\n");

    const content = `**Running task...**\n\n${lines}`;
    const parsedHtml = window.marked ? window.marked.parse(content) : content;
    bubble.innerHTML = `
      <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; gap: 12px;">
        <span style="font-weight: 600; font-size: 13px; color: var(--text-primary);">Running task...</span>
        <button type="button" class="typing-cancel-btn" title="Stop prompt (Cancel)">
          <span>■</span> Stop
        </button>
      </div>
      <div>${parsedHtml}</div>
    `;

    bindTypingCancelButton(row, taskId || row.getAttribute("data-task-id"));

    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  // --- Dropdown Layout Helpers ---
  function positionDropdown(btn, dropdown, direction = "down") {
    dropdown.classList.remove("hidden");
    if (window.innerWidth <= 600) {
      dropdown.style.top = "";
      dropdown.style.left = "";
      dropdown.style.bottom = "";
      return;
    }
    const rect = btn.getBoundingClientRect();
    const dropdownWidth = dropdown.offsetWidth || 260;
    let left = rect.left;
    if (left + dropdownWidth > window.innerWidth - 12) {
      left = Math.max(12, window.innerWidth - dropdownWidth - 12);
    }
    if (direction === "up") {
      dropdown.style.top = "";
      dropdown.style.bottom = `${window.innerHeight - rect.top + 8}px`;
      dropdown.style.left = `${left}px`;
    } else {
      dropdown.style.bottom = "";
      dropdown.style.top = `${rect.bottom + 8}px`;
      dropdown.style.left = `${left}px`;
    }
  }

  window.addEventListener("click", (e) => {
    if (workspaceDropdown && !workspaceDropdown.contains(e.target) && (!projectPickerBtn || !projectPickerBtn.contains(e.target)) && (!multiProjectModeBtn || !multiProjectModeBtn.contains(e.target))) {
      workspaceDropdown.classList.add("hidden");
    }
    if (activeTasksDropdown && !activeTasksDropdown.contains(e.target) && (!activeTasksHeaderBtn || !activeTasksHeaderBtn.contains(e.target))) {
      activeTasksDropdown.classList.add("hidden");
    }
    if (!modelBtn.contains(e.target) && !modelDropdown.contains(e.target)) {
      modelDropdown.classList.add("hidden");
    }
    if (codexEffortBtn && !codexEffortBtn.contains(e.target) && !codexEffortDropdown.contains(e.target) && !claudeEffortDropdown?.contains(e.target)) {
      codexEffortDropdown.classList.add("hidden");
      claudeEffortDropdown?.classList.add("hidden");
    }
    if (codexSpeedBtn && !codexSpeedBtn.contains(e.target) && !codexSpeedDropdown.contains(e.target)) {
      codexSpeedDropdown.classList.add("hidden");
    }
    if (!targetBtn.contains(e.target) && !targetDropdown.contains(e.target)) {
      targetDropdown.classList.add("hidden");
    }
    const plusMenu = document.getElementById("plusMenu");
    if (plusMenu && !plusBtn.contains(e.target) && !plusMenu.contains(e.target)) {
      plusMenu.classList.add("hidden");
    }
  });

  if (projectPickerBtn) {
    projectPickerBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      modelDropdown.classList.add("hidden");
      targetDropdown.classList.add("hidden");
      if (workspaceDropdown.classList.contains("hidden")) {
        positionDropdown(projectPickerBtn, workspaceDropdown, "down");
      } else {
        workspaceDropdown.classList.add("hidden");
      }
    });
  }

  modelBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    workspaceDropdown.classList.add("hidden");
    targetDropdown.classList.add("hidden");
    codexEffortDropdown.classList.add("hidden");
    claudeEffortDropdown?.classList.add("hidden");
    codexSpeedDropdown.classList.add("hidden");
    if (modelDropdown.classList.contains("hidden")) {
      positionDropdown(modelBtn, modelDropdown, "up");
    } else {
      modelDropdown.classList.add("hidden");
    }
  });

  codexEffortBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    modelDropdown.classList.add("hidden");
    codexSpeedDropdown.classList.add("hidden");
    const effortDropdown = ["claude", "xai", "muse"].includes(currentProvider)
      ? claudeEffortDropdown
      : codexEffortDropdown;
    if (effortDropdown?.classList.contains("hidden")) {
      positionDropdown(codexEffortBtn, effortDropdown, "up");
    } else {
      effortDropdown?.classList.add("hidden");
    }
  });

  codexSpeedBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    if (["claude", "xai", "muse", "local"].includes(currentProvider)) {
      const reasoningCapability = CLAUDE_MODELS[currentModel] || XAI_MODELS[currentModel] || MUSE_MODELS[currentModel] || localThinkingCapability(currentModel);
      if (!reasoningCapability?.thinkingRequired) {
        if (currentProvider === "local" || isLocalProviderModel(currentModel)) {
          currentLocalThinking = !currentLocalThinking;
        } else {
          currentClaudeThinking = !currentClaudeThinking;
        }
        updateCodexControls();
        saveAppPreferences();
      }
      return;
    }
    modelDropdown.classList.add("hidden");
    codexEffortDropdown.classList.add("hidden");
    if (codexSpeedDropdown.classList.contains("hidden")) {
      positionDropdown(codexSpeedBtn, codexSpeedDropdown, "up");
    } else {
      codexSpeedDropdown.classList.add("hidden");
    }
  });

  targetBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    workspaceDropdown.classList.add("hidden");
    modelDropdown.classList.add("hidden");
    if (targetDropdown.classList.contains("hidden")) {
      positionDropdown(targetBtn, targetDropdown, "up");
    } else {
      targetDropdown.classList.add("hidden");
    }
  });

  workspaceDropdown.addEventListener("click", (e) => {
    const removeBtn = e.target.closest("[data-ws-remove]");
    if (removeBtn) {
      e.stopPropagation();
      const targetName = removeBtn.getAttribute("data-ws-remove");
      if (targetName) {
        void removeCustomWorkspaceFolder(targetName);
      }
      return;
    }

    const actionBtn = e.target.closest("[data-ws-action]");
    if (actionBtn) {
      e.stopPropagation();
      const action = actionBtn.getAttribute("data-ws-action");
      if (action === "toggle-multi") {
        toggleMultiProjectMode();
      } else if (action === "select-all") {
        const projects = Array.isArray(projectsList) ? projectsList : [];
        const allSelected = projects.length > 0 && projects.every(p => selectedBatchProjects.has(p));
        selectedBatchProjects.clear();
        if (!allSelected) {
          projects.forEach(p => selectedBatchProjects.add(p));
        }
        renderMultiProjectTargetBar();
        renderWorkspaceDropdown();
      } else if (action === "add-folder") {
        workspaceDropdown.classList.add("hidden");
        openAddFolderModal();
      }
      return;
    }

    const item = e.target.closest(".dropdown-item");
    if (!item || item.classList.contains("disabled")) return;
    const val = item.getAttribute("data-value");
    if (!val) return;

    if (multiProjectMode) {
      e.stopPropagation();
      if (selectedBatchProjects.has(val)) {
        selectedBatchProjects.delete(val);
      } else {
        selectedBatchProjects.add(val);
      }
      renderMultiProjectTargetBar();
      renderWorkspaceDropdown();
      return;
    }

    workspaceDropdown.querySelectorAll(".dropdown-item").forEach(el => el.classList.remove("active"));
    item.classList.add("active");
    currentWorkspace = val;
    if (headerProject) headerProject.textContent = val;
    workspaceDropdown.classList.add("hidden");
    saveAppPreferences();
    fetchWorkspaceFiles(val);
    startNewConversation();
  });

  modelDropdown.addEventListener("click", (e) => {
    const item = e.target.closest(".dropdown-item");
    if (!item) return;
    modelDropdown.querySelectorAll(".dropdown-item").forEach(el => el.classList.remove("active"));
    item.classList.add("active");
    const val = item.getAttribute("data-value");
    applyModelSelection(val);
    modelDropdown.classList.add("hidden");
    saveAppPreferences();
    refreshUsageDisplay();
  });

  codexEffortDropdown.addEventListener("click", (e) => {
    const item = e.target.closest(".dropdown-item");
    if (!item || item.classList.contains("hidden")) return;
    currentCodexEffort = item.getAttribute("data-value");
    updateCodexControls();
    codexEffortDropdown.classList.add("hidden");
    saveAppPreferences();
  });

  claudeEffortDropdown?.addEventListener("click", (e) => {
    const item = e.target.closest(".dropdown-item");
    if (!item || item.classList.contains("hidden")) return;
    currentClaudeEffort = item.getAttribute("data-value");
    updateCodexControls();
    claudeEffortDropdown.classList.add("hidden");
    saveAppPreferences();
  });

  codexSpeedDropdown.addEventListener("click", (e) => {
    const item = e.target.closest(".dropdown-item");
    if (!item || item.classList.contains("hidden")) return;
    currentCodexSpeed = item.getAttribute("data-value");
    updateCodexControls();
    codexSpeedDropdown.classList.add("hidden");
    saveAppPreferences();
  });

  targetDropdown.addEventListener("click", (e) => {
    const item = e.target.closest(".dropdown-item");
    if (!item) return;
    targetDropdown.querySelectorAll(".dropdown-item").forEach(el => el.classList.remove("active"));
    item.classList.add("active");
    const val = item.getAttribute("data-value");
    currentTarget = val;
    currentTargetText.textContent = val;
    targetDropdown.classList.add("hidden");
    saveAppPreferences();
  });

  const plusMenu = document.getElementById("plusMenu");
  const mediaFileInput = document.getElementById("mediaFileInput");
  const plusItemMedia = document.getElementById("plusItemMedia");
  const plusItemMentions = document.getElementById("plusItemMentions");
  const plusItemActions = document.getElementById("plusItemActions");
  const plusItemBrowser = document.getElementById("plusItemBrowser");

  plusBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    plusMenu.classList.toggle("hidden");
  });

  plusItemMedia.addEventListener("click", () => {
    mediaFileInput.click();
    plusMenu.classList.add("hidden");
  });

  mediaFileInput.addEventListener("change", async () => {
    if (mediaFileInput.files.length === 0) return;
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      alert("Media upload from the web client is localhost-only. Open http://localhost:8080.");
      mediaFileInput.value = "";
      return;
    }
    const files = Array.from(mediaFileInput.files);
    if (!activeConversationId) {
      activeConversationId = generateUUID();
    }
    const uploadConvoId = activeConversationId;
    const uploadWorkspace = currentWorkspace;

    try {
      let uploadedAny = false;
      for (const file of files) {
        const response = await fetch(`/api/upload-media?conversation_id=${encodeURIComponent(uploadConvoId)}&filename=${encodeURIComponent(file.name)}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream"
          },
          body: file
        });
        const res = await response.json();
        if (response.status === 401) {
          handleProtectedApiUnauthorized();
          alert("Media upload from the web client is localhost-only. Open http://localhost:8080.");
          return;
        }
        if (res.status === "success") {
          uploadedAny = true;
          pendingUploadedConvoIds.add(uploadConvoId);
        } else {
          alert("Upload failed: " + res.detail);
        }
      }
      if (uploadedAny && activeConversationId === uploadConvoId) {
        // Reload conversation details only if the user is still viewing that conversation
        loadConversation(uploadConvoId, uploadWorkspace);
      }
    } catch (err) {
      console.error("Upload error:", err);
      alert("Error uploading image: " + err.message);
    }
    mediaFileInput.value = ""; // reset picker
  });

  plusItemMentions.addEventListener("click", () => {
    plusMenu.classList.add("hidden");
    const cursor = promptTextarea.selectionStart;
    const text = promptTextarea.value;
    promptTextarea.value = text.substring(0, cursor) + "@" + text.substring(cursor);
    promptTextarea.selectionStart = promptTextarea.selectionEnd = cursor + 1;
    promptTextarea.focus();
    adjustTextareaHeight();
    filterSuggestions();
  });

  plusItemActions.addEventListener("click", () => {
    plusMenu.classList.add("hidden");
    const cursor = promptTextarea.selectionStart;
    const text = promptTextarea.value;
    promptTextarea.value = text.substring(0, cursor) + "/" + text.substring(cursor);
    promptTextarea.selectionStart = promptTextarea.selectionEnd = cursor + 1;
    promptTextarea.focus();
    adjustTextareaHeight();
    filterSuggestions();
  });

  plusItemBrowser.addEventListener("click", () => {
    plusMenu.classList.add("hidden");
    const cursor = promptTextarea.selectionStart;
    const text = promptTextarea.value;
    promptTextarea.value = text.substring(0, cursor) + "/browser " + text.substring(cursor);
    promptTextarea.selectionStart = promptTextarea.selectionEnd = cursor + 9;
    promptTextarea.focus();
    adjustTextareaHeight();
    filterSuggestions();
  });

  // --- Settings Modal Logic ---
  const settingsBtn = document.getElementById("settingsBtn");
  const settingsModal = document.getElementById("settingsModal");
  const settingsCloseBtn = document.getElementById("settingsCloseBtn");
  const settingsSaveBtn = document.getElementById("settingsSaveBtn");
  const settingsDefaultModel = document.getElementById("settingsDefaultModel");
  const settingsCodexEffort = document.getElementById("settingsCodexEffort");
  const settingsCodexSpeed = document.getElementById("settingsCodexSpeed");
  const settingsClaudeEffort = document.getElementById("settingsClaudeEffort");
  const settingsClaudeThinking = document.getElementById("settingsClaudeThinking");
  const settingsDefaultTarget = document.getElementById("settingsDefaultTarget");
  const settingsSpeechLang = document.getElementById("settingsSpeechLang");
  const settingsThemeMode = document.getElementById("settingsThemeMode");
  const modelCatalogEditor = document.getElementById("modelCatalogEditor");
  const modelCatalogSummary = document.getElementById("modelCatalogSummary");
  const modelCatalogMessage = document.getElementById("modelCatalogMessage");
  const modelCatalogRefreshBtn = document.getElementById("modelCatalogRefreshBtn");
  const modelCatalogSaveBtn = document.getElementById("modelCatalogSaveBtn");
  const cliConnectionsList = document.getElementById("cliConnectionsList");
  const cliRequirementsSummary = document.getElementById("cliRequirementsSummary");
  const cliRefreshBtn = document.getElementById("cliRefreshBtn");
  const CLI_STATUS_TIMEOUT_MS = 15000;
  let cliStatusLoading = false;
  const localConnectBtn = document.getElementById("localConnectBtn");
  const localConnectionStatus = document.getElementById("localConnectionStatus");
  const localConnectionUrl = document.getElementById("localConnectionUrl");
  const localConnectionUrlInput = document.getElementById("localConnectionUrlInput");
  const localConnectionMessage = document.getElementById("localConnectionMessage");
  let localConnectionLoading = false;

  async function loadLocalConnection(connect = false) {
    if (!localConnectBtn || localConnectionLoading) return;
    localConnectionLoading = true;
    localConnectBtn.disabled = true;
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 20000);
    if (connect) {
      localConnectBtn.textContent = "Connecting…";
      localConnectionStatus.textContent = "Checking";
      localConnectionStatus.className = "cli-status-pill installing";
      localConnectionMessage.textContent = "Looking for models on the local server…";
      localConnectionMessage.classList.remove("error");
    }
    try {
      const fetchOptions = {
        method: connect ? "POST" : "GET",
        signal: controller.signal
      };
      if (connect && localConnectionUrlInput) {
        const editedUrl = localConnectionUrlInput.value.trim();
        const currentUrl = (localConnectionUrl.textContent || "").trim();
        if (editedUrl && editedUrl !== currentUrl) {
          fetchOptions.headers = { "Content-Type": "application/json" };
          fetchOptions.body = JSON.stringify({ url: editedUrl });
        }
      }
      const response = await fetch(connect ? "/api/local/connect" : "/api/local/status", fetchOptions);
      // An old backend falls through to StaticFiles: GET returns 404, POST 405.
      if (response.status === 404 || response.status === 405) {
        throw new Error("Restart KookAI to enable Local LLM connections, then refresh this page.");
      }
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not check the local server.");
      localConnectionUrl.textContent = data.url;
      if (localConnectionUrlInput && (!connect || localConnectionUrlInput.value.trim() !== data.url)) {
        localConnectionUrlInput.value = data.url;
      }
      if (connect) {
        // Refresh even an empty inventory to remove models that have stopped.
        if (!renderModelCatalog(data.catalog)) throw new Error("Could not update the model list. Try Connect again.");
        const ready = data.status === "ready" && data.models.length > 0;
        localConnectionStatus.textContent = ready ? "Connected" : "No models";
        localConnectionStatus.className = `cli-status-pill ${ready ? "installed" : "missing"}`;
        const harnessId = data.harness?.id;
        const harnessName = data.harness?.name || (
          harnessId === "claude"
            ? "Claude Code"
            : (harnessId === "dsh" ? "DeepSeek Harness" : "Qwen Code")
        );
        const harnessModeNote = harnessId === "claude"
          ? "Workspace tools enabled via Claude Code harness (Sandbox: dontAsk; Real: full access)."
          : (harnessId === "dsh"
            ? "Workspace tools enabled via DeepSeek Harness (Sandbox: workspace-write; Real: full access)."
            : "Workspace tools enabled via Qwen Code harness (Sandbox: file edits; Real: file edits + shell).");
        localConnectionMessage.textContent = ready
          ? (data.harness?.enabled
            ? `Found ${data.models.length} model${data.models.length === 1 ? "" : "s"}: ${data.models.map(model => model.label).join(", ")}. Choose a model under Local LLM in chat. ${harnessModeNote}`
            : `Found ${data.models.length} model${data.models.length === 1 ? "" : "s"}: ${data.models.map(model => model.label).join(", ")}. Choose a model under Local LLM in chat. Text chat only; install ${harnessName} CLI below to enable workspace tools.`)
          : "No models found. Start the local server and load a model, or enter another server address above (or in .env) and click Connect.";
        localConnectionMessage.classList.toggle("error", !ready);
      }
    } catch (error) {
      if (!connect) localConnectionUrl.textContent = "Server address unavailable";
      localConnectionStatus.textContent = "Check failed";
      localConnectionStatus.className = "cli-status-pill error";
      localConnectionMessage.textContent = error?.name === "AbortError"
        ? "Connection check timed out. Check the local server and try again."
        : (error.message || "Connection check failed. Try again.");
      localConnectionMessage.classList.add("error");
    } finally {
      clearTimeout(timeoutId);
      localConnectionLoading = false;
      localConnectBtn.disabled = false;
      localConnectBtn.textContent = "Connect";
    }
  }

  localConnectBtn?.addEventListener("click", () => loadLocalConnection(true));
  localConnectionUrlInput?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      loadLocalConnection(true);
    }
  });

  function setModelCatalogMessage(message, isError = false) {
    if (!modelCatalogMessage) return;
    modelCatalogMessage.textContent = message;
    modelCatalogMessage.classList.toggle("error", isError);
  }

  async function loadModelCatalogEditor() {
    if (!modelCatalogEditor || !canUseProtectedWorkspaceApis()) return;
    if (modelCatalogRefreshBtn) modelCatalogRefreshBtn.disabled = true;
    setModelCatalogMessage("Loading…");
    try {
      const response = await fetch("/api/models?include_disabled=true");
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Failed to load model catalog");
      }
      modelCatalogEditor.value = JSON.stringify(data, null, 2);
      if (modelCatalogSummary) {
        modelCatalogSummary.textContent =
          `Version ${data.catalog_version} · ${data.models.length} configured models`;
      }
      setModelCatalogMessage("");
    } catch (error) {
      setModelCatalogMessage(error.message || "Failed to load model catalog", true);
    } finally {
      if (modelCatalogRefreshBtn) modelCatalogRefreshBtn.disabled = false;
    }
  }

  async function saveModelCatalogEditor() {
    if (!modelCatalogEditor || !modelCatalogSaveBtn) return;
    let payload;
    try {
      payload = JSON.parse(modelCatalogEditor.value);
    } catch (error) {
      setModelCatalogMessage(`Invalid JSON: ${error.message}`, true);
      return;
    }

    modelCatalogSaveBtn.disabled = true;
    setModelCatalogMessage("Validating and saving…");
    try {
      const response = await fetch("/api/models", {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Failed to save model catalog");
      }
      renderModelCatalog(data);
      modelCatalogEditor.value = JSON.stringify({
        schema_version: data.schema_version,
        catalog_version: data.catalog_version,
        default_model: data.default_model,
        models: data.models
      }, null, 2);
      if (modelCatalogSummary) {
        modelCatalogSummary.textContent =
          `Version ${data.catalog_version} · ${data.models.length} configured models`;
      }
      setModelCatalogMessage("Saved. Web and mobile clients will refresh automatically.");
    } catch (error) {
      setModelCatalogMessage(error.message || "Failed to save model catalog", true);
    } finally {
      modelCatalogSaveBtn.disabled = false;
    }
  }

  modelCatalogRefreshBtn?.addEventListener("click", loadModelCatalogEditor);
  modelCatalogSaveBtn?.addEventListener("click", saveModelCatalogEditor);

  const CLI_ICON_LABELS = {
    agy: "AG",
    kimi: "KI",
    zai: "ZA",
    grok: "GX",
    muse: "MU",
    claude: "CL",
    codex: "CX",
    qwen: "QW",
    dsh: "DH"
  };

  function renderCliStatuses(payload) {
    if (!cliConnectionsList) return;
    const clis = Array.isArray(payload?.clis) ? payload.clis : [];
    const canManage = payload?.can_manage === true;
    const installedCount = clis.filter(cli => cli.installed).length;

    if (cliRequirementsSummary) {
      const accessNote = canManage ? "" : " · Admin access required to manage";
      cliRequirementsSummary.textContent =
        `${installedCount} of ${clis.length} required tools installed${accessNote}`;
    }

    if (!clis.length) {
      cliConnectionsList.innerHTML =
        '<div class="cli-empty">No CLI requirements were found in requirements.txt.</div>';
      return;
    }

    cliConnectionsList.innerHTML = clis.map(cli => {
      const status = ["installed", "installing", "error"].includes(cli.status)
        ? cli.status
        : (cli.installed ? "installed" : "missing");
      const statusLabel = {
        installed: "Installed",
        installing: "Installing",
        error: "Install failed",
        missing: "Missing"
      }[status];
      const detail = cli.message || cli.version || cli.connect_help || "";
      const detailClass = status === "error" ? " error" : "";
      const installLabel = status === "error" ? "Retry install" : "Install";
      const disableInstall = !canManage || status === "installing";
      const disableConnect = !canManage || !cli.installed || status === "installing";

      return `
        <div class="cli-connection-card" data-cli-card="${escapeHtml(cli.id)}">
          <div class="cli-provider-icon">${escapeHtml(CLI_ICON_LABELS[cli.id] || cli.id.slice(0, 2).toUpperCase())}</div>
          <div class="cli-provider-info">
            <div class="cli-provider-title-row">
              <span class="cli-provider-name">${escapeHtml(cli.name)}</span>
              <span class="cli-status-pill ${status}">${statusLabel}</span>
            </div>
            <div class="cli-provider-detail${detailClass}">${escapeHtml(detail)}</div>
          </div>
          <div class="cli-actions">
            <button
              type="button"
              class="cli-action-btn"
              data-cli-action="install"
              data-cli-id="${escapeHtml(cli.id)}"
              ${cli.installed ? "hidden" : ""}
              ${disableInstall ? "disabled" : ""}
            >${installLabel}</button>
            <button
              type="button"
              class="cli-action-btn primary"
              data-cli-action="connect"
              data-cli-id="${escapeHtml(cli.id)}"
              ${disableConnect ? "disabled" : ""}
            >Connect</button>
          </div>
          <div class="cli-action-message hidden" data-cli-message></div>
        </div>
      `;
    }).join("");
  }

  function renderCliStatusError(message) {
    if (cliRequirementsSummary) {
      cliRequirementsSummary.textContent = "Could not load CLI requirements";
    }
    if (cliConnectionsList) {
      cliConnectionsList.innerHTML =
        `<div class="cli-empty">${escapeHtml(message)}</div>`;
    }
  }

  async function loadCliStatuses() {
    if (cliStatusLoading) return;
    cliStatusLoading = true;
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), CLI_STATUS_TIMEOUT_MS);
    if (cliRefreshBtn) {
      cliRefreshBtn.disabled = true;
      cliRefreshBtn.textContent = "Checking…";
    }
    try {
      const response = await fetch("/api/cli/status", {
        signal: controller.signal
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Failed to load CLI status");
      }
      renderCliStatuses(data);
    } catch (error) {
      const message = error?.name === "AbortError"
        ? "CLI status check timed out. Click Refresh to try again."
        : (error.message || "Failed to load CLI status");
      renderCliStatusError(message);
    } finally {
      clearTimeout(timeoutId);
      cliStatusLoading = false;
      if (cliRefreshBtn) {
        cliRefreshBtn.disabled = false;
        cliRefreshBtn.textContent = "Refresh";
      }
    }
  }

  function setCliActionMessage(cliId, message, isError = false) {
    const card = cliConnectionsList?.querySelector(
      `[data-cli-card="${CSS.escape(cliId)}"]`
    );
    const messageElement = card?.querySelector("[data-cli-message]");
    if (!messageElement) return;
    messageElement.textContent = message;
    messageElement.classList.toggle("error", isError);
    messageElement.classList.toggle("hidden", !message);
  }

  async function runCliAction(cliId, action) {
    const card = cliConnectionsList?.querySelector(
      `[data-cli-card="${CSS.escape(cliId)}"]`
    );
    const buttons = card?.querySelectorAll(".cli-action-btn") || [];
    buttons.forEach(button => { button.disabled = true; });
    setCliActionMessage(
      cliId,
      action === "install"
        ? "Downloading and installing this CLI…"
        : "Opening the sign-in flow on the server computer…"
    );

    try {
      const response = await fetch(`/api/cli/${encodeURIComponent(cliId)}/${action}`, {
        method: "POST"
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = data.detail || data.message || data.cli?.message || "CLI action failed";
        const manualCommand = data.command ? ` Run manually: ${data.command}` : "";
        throw new Error(detail + manualCommand);
      }
      if (action === "connect") {
        setCliActionMessage(cliId, data.message || "Sign-in terminal opened.");
        buttons.forEach(button => {
          if (button.dataset.cliAction === "connect") button.disabled = false;
        });
      } else {
        await loadCliStatuses();
      }
    } catch (error) {
      setCliActionMessage(cliId, error.message || "CLI action failed", true);
      buttons.forEach(button => { button.disabled = false; });
    }
  }

  if (cliRefreshBtn) {
    cliRefreshBtn.addEventListener("click", () => {
      loadCliStatuses();
      loadLocalConnection(true);
    });
  }

  if (cliConnectionsList) {
    cliConnectionsList.addEventListener("click", event => {
      const button = event.target.closest("[data-cli-action]");
      if (!button || button.disabled) return;
      runCliAction(button.dataset.cliId, button.dataset.cliAction);
    });
  }

  const harnessProfilesList = document.getElementById("harnessProfilesList");
  const addProfileBtn = document.getElementById("addProfileBtn");
  const newProfileCli = document.getElementById("newProfileCli");
  const newProfileLabel = document.getElementById("newProfileLabel");
  const profileFormMessage = document.getElementById("profileFormMessage");

  function setProfileFormMessage(message, isError = false) {
    if (!profileFormMessage) return;
    profileFormMessage.textContent = message;
    profileFormMessage.classList.toggle("error", isError);
    profileFormMessage.classList.toggle("hidden", !message);
  }

  async function loadHarnessProfiles() {
    if (!harnessProfilesList) return;
    try {
      const response = await fetch("/api/harness/profiles");
      if (!response.ok) throw new Error("Failed to load profiles");
      const data = await response.json();
      const profiles = data.profiles || [];
      renderHarnessProfiles(profiles);
    } catch (err) {
      harnessProfilesList.innerHTML = `<div class="cli-loading" style="color:var(--danger,#f44336);">Error loading profiles: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderHarnessProfiles(profiles) {
    if (!harnessProfilesList) return;
    if (profiles.length === 0) {
      harnessProfilesList.innerHTML = `<div class="cli-loading" style="opacity:0.7;">No multi-user profiles created yet. Use the form above to add one.</div>`;
      return;
    }

    harnessProfilesList.innerHTML = profiles.map(p => `
      <div class="cli-connection-card" data-profile-card="${escapeHtml(p.id)}" style="display:flex; justify-content:space-between; align-items:center; padding:12px; margin-bottom:8px; border-radius:8px; background:var(--bg-primary); border:1px solid var(--border-color);">
        <div>
          <div style="display:flex; align-items:center; gap:8px;">
            <strong style="font-size:14px; color:var(--text-primary);">${escapeHtml(p.label)}</strong>
            <span class="badge" style="font-size:11px; padding:2px 6px; border-radius:4px; background:var(--bg-active); color:var(--text-secondary); font-weight:600;">${escapeHtml(p.cli_id.toUpperCase())}</span>
            ${p.is_default ? '<span class="badge" style="font-size:11px; padding:2px 6px; border-radius:4px; background:#10b981; color:#fff; font-weight:600;">Default</span>' : ''}
          </div>
          <div style="font-size:12px; color:var(--text-muted); margin-top:4px;">ID: <code>${escapeHtml(p.id)}</code></div>
          <div class="cli-action-message hidden" data-profile-message="${escapeHtml(p.id)}"></div>
        </div>
        <div style="display:flex; gap:6px;">
          <button type="button" class="cli-action-btn primary" data-profile-action="connect" data-profile-id="${escapeHtml(p.id)}" title="Open sign-in terminal on server">Connect</button>
          ${!p.is_default ? `<button type="button" class="cli-action-btn" data-profile-action="default" data-profile-id="${escapeHtml(p.id)}">Make Default</button>` : ''}
          <button type="button" class="cli-action-btn danger" data-profile-action="delete" data-profile-id="${escapeHtml(p.id)}">Delete</button>
        </div>
      </div>
    `).join("");
  }

  async function handleProfileCardAction(profileId, action) {
    const card = harnessProfilesList?.querySelector(`[data-profile-card="${CSS.escape(profileId)}"]`);
    const messageEl = card?.querySelector(`[data-profile-message="${CSS.escape(profileId)}"]`);
    const buttons = card?.querySelectorAll("button") || [];

    const setMessage = (msg, isErr = false) => {
      if (!messageEl) return;
      messageEl.textContent = msg;
      messageEl.classList.toggle("error", isErr);
      messageEl.classList.toggle("hidden", !msg);
    };

    if (action === "connect") {
      buttons.forEach(b => b.disabled = true);
      setMessage("Opening sign-in window on server computer…");
      try {
        const res = await fetch(`/api/harness/profiles/${encodeURIComponent(profileId)}/connect`, { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || data.message || "Failed to launch login");
        setMessage(data.message || "Sign-in terminal opened.");
      } catch (err) {
        setMessage(err.message, true);
      } finally {
        buttons.forEach(b => b.disabled = false);
      }
    } else if (action === "default") {
      try {
        const res = await fetch(`/api/harness/profiles/${encodeURIComponent(profileId)}/default`, { method: "POST" });
        if (!res.ok) {
          const data = await res.json();
          throw new Error(data.detail || "Failed to set default profile");
        }
        await loadHarnessProfiles();
      } catch (err) {
        setMessage(err.message, true);
      }
    } else if (action === "delete") {
      if (!confirm("Are you sure you want to delete this profile and its isolated credentials?")) return;
      try {
        const res = await fetch(`/api/harness/profiles/${encodeURIComponent(profileId)}`, { method: "DELETE" });
        if (!res.ok) {
          const data = await res.json();
          throw new Error(data.detail || "Failed to delete profile");
        }
        await loadHarnessProfiles();
      } catch (err) {
        setMessage(err.message, true);
      }
    }
  }

  if (addProfileBtn) {
    addProfileBtn.addEventListener("click", async () => {
      const cli_id = newProfileCli ? newProfileCli.value : "codex";
      const label = newProfileLabel ? newProfileLabel.value.trim() : "";
      if (!label) {
        setProfileFormMessage("Please enter an account label", true);
        return;
      }
      addProfileBtn.disabled = true;
      setProfileFormMessage("Creating profile…");
      try {
        const res = await fetch("/api/harness/profiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cli_id, label })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to create profile");
        if (newProfileLabel) newProfileLabel.value = "";
        setProfileFormMessage(`Created profile "${label}" successfully! Click Connect to authenticate.`);
        await loadHarnessProfiles();
      } catch (err) {
        setProfileFormMessage(err.message, true);
      } finally {
        addProfileBtn.disabled = false;
      }
    });
  }

  if (harnessProfilesList) {
    harnessProfilesList.addEventListener("click", event => {
      const btn = event.target.closest("[data-profile-action]");
      if (!btn || btn.disabled) return;
      handleProfileCardAction(btn.dataset.profileId, btn.dataset.profileAction);
    });
  }

  const DEFAULT_SETTINGS_TAB = "settingsGeneral";

  function activateSettingsTab(targetId = DEFAULT_SETTINGS_TAB) {
    const settingsTabs = settingsModal.querySelector(".settings-tabs");
    const targetTab = settingsModal.querySelector(
      `.settings-tab[data-target="${CSS.escape(targetId)}"]`
    );
    const targetContent = document.getElementById(targetId);
    if (!targetTab || !targetContent) return;

    settingsModal.querySelectorAll(".settings-tab").forEach(tab => {
      tab.classList.toggle("active", tab === targetTab);
    });
    settingsModal.querySelectorAll(".settings-tab-content").forEach(content => {
      content.classList.toggle("hidden", content !== targetContent);
    });
    targetContent.scrollTop = 0;
    if (targetId === DEFAULT_SETTINGS_TAB && settingsTabs) {
      settingsTabs.scrollLeft = 0;
    }

    if (targetId === "settingsCli") {
      loadCliStatuses();
      loadLocalConnection();
      loadHarnessProfiles();
    } else if (targetId === "settingsModels") {
      loadModelCatalogEditor();
    }
  }

  const settingsWhisperKey = document.getElementById("settingsWhisperKey");
  const settingsWhisperHint = document.getElementById("settingsWhisperHint");

  async function loadServerSettings() {
    if (!settingsWhisperKey) return;
    try {
      const res = await fetch("/api/settings");
      if (res.ok) {
        const data = await res.json();
        if (data.has_groq_key) {
          settingsWhisperKey.placeholder = `${data.groq_api_key_masked} (${data.groq_key_count} active keys)`;
          if (settingsWhisperHint) {
            settingsWhisperHint.textContent = `Currently active (${data.groq_key_count} key(s)): ${data.groq_api_key_masked}. Enter new key(s) to add/update.`;
          }
        } else {
          settingsWhisperKey.placeholder = "gsk_key1, gsk_key2 (Multiple keys supported)";
          if (settingsWhisperHint) {
            settingsWhisperHint.textContent = "No Whisper key configured. Get a free key at console.groq.com/keys";
          }
        }
      }
    } catch (err) {
      console.warn("Failed to load server settings:", err);
    }
  }

  settingsBtn.addEventListener("click", () => {
    // Populate with current configurations
    settingsDefaultModel.value = currentModel;
    settingsCodexSpeed.value = currentCodexSpeed;
    settingsClaudeEffort.value = currentClaudeEffort;
    settingsClaudeThinking.value = activeThinkingForModel(currentModel) ? "On" : "Off";
    updateCodexControls();
    settingsDefaultTarget.value = currentTarget;
    setThemeModeControl(currentThemeMode);
    if (recognition) {
      settingsSpeechLang.value = recognition.lang || "th-TH";
    }
    loadServerSettings();
    activateSettingsTab();
    settingsModal.classList.remove("hidden");
  });

  settingsDefaultModel.addEventListener("change", () => {
    const capability = CODEX_MODELS[settingsDefaultModel.value];
    const claudeCapability = CLAUDE_MODELS[settingsDefaultModel.value];
    const xaiCapability = XAI_MODELS[settingsDefaultModel.value];
    const museCapability = MUSE_MODELS[settingsDefaultModel.value];
    const reasoningCapability = claudeCapability || xaiCapability || museCapability || localThinkingCapability(settingsDefaultModel.value);
    const effortGroupLabel = document.querySelector(
      "#settingsClaudeEffortGroup label"
    );
    const thinkingGroupLabel = document.querySelector(
      "#settingsClaudeThinkingGroup label"
    );
    if (effortGroupLabel) {
      effortGroupLabel.textContent = museCapability
        ? "Muse Reasoning Effort"
        : (xaiCapability ? "Grok Reasoning Effort" : "Claude Effort");
    }
    if (thinkingGroupLabel) {
      thinkingGroupLabel.textContent = localThinkingCapability(settingsDefaultModel.value)
        ? "Local Thinking"
        : (museCapability
          ? "Muse Reasoning"
          : (xaiCapability ? "Grok Reasoning" : "Claude Thinking"));
    }
    const codexEfforts = codexEffortsFor(capability);
    document.getElementById("settingsCodexEffortGroup")?.classList.toggle("hidden", !codexEfforts.length);
    document.getElementById("settingsCodexSpeedGroup")?.classList.toggle("hidden", !capability);
    document.getElementById("settingsClaudeEffortGroup")?.classList.toggle("hidden", !reasoningCapability?.effort);
    document.getElementById("settingsClaudeThinkingGroup")?.classList.toggle("hidden", !reasoningCapability);
    updateSettingsCodexEfforts(codexEfforts, settingsCodexEffort.value || currentCodexEffort);
    const fastOption = settingsCodexSpeed.querySelector('option[value="Fast"]');
    fastOption.disabled = !capability?.fast;
    if (!capability?.fast && settingsCodexSpeed.value === "Fast") {
      settingsCodexSpeed.value = "Standard";
    }
    const settingsEfforts = xaiCapability?.efforts || museCapability?.efforts;
    settingsClaudeEffort.querySelectorAll("option").forEach(option => {
      option.disabled = settingsEfforts?.length
        ? !settingsEfforts.includes(option.value)
        : option.value === "Extra" && !reasoningCapability?.extra;
    });
    if (
      settingsEfforts?.length
      && !settingsEfforts.includes(settingsClaudeEffort.value)
    ) {
      settingsClaudeEffort.value = settingsEfforts.includes("Medium")
        ? "Medium"
        : settingsEfforts[0];
    } else if (!reasoningCapability?.extra && settingsClaudeEffort.value === "Extra") {
      settingsClaudeEffort.value = "High";
    }
    settingsClaudeThinking.querySelector('option[value="Off"]').disabled = Boolean(reasoningCapability?.thinkingRequired);
    if (reasoningCapability?.thinkingRequired) {
      settingsClaudeThinking.value = "On";
    } else if (localThinkingCapability(settingsDefaultModel.value)) {
      settingsClaudeThinking.value = currentLocalThinking ? "On" : "Off";
    } else {
      settingsClaudeThinking.value = currentClaudeThinking ? "On" : "Off";
    }
  });

  settingsThemeMode.addEventListener("click", (e) => {
    const button = e.target.closest(".theme-segment");
    if (!button) return;
    setThemeModeControl(button.getAttribute("data-theme-mode"));
  });

  settingsCloseBtn.addEventListener("click", () => {
    settingsModal.classList.add("hidden");
  });

  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) {
      settingsModal.classList.add("hidden");
    }
  });

  // Settings tab selection
  settingsModal.querySelectorAll(".settings-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      const targetId = tab.getAttribute("data-target");
      activateSettingsTab(targetId);
    });
  });

  // Save settings
  settingsSaveBtn.addEventListener("click", () => {
    if (isCodexModel(settingsDefaultModel.value) && settingsCodexEffort.value) {
      currentCodexEffort = settingsCodexEffort.value;
    }
    currentCodexSpeed = settingsCodexSpeed.value;
    currentClaudeEffort = settingsClaudeEffort.value;
    if (isLocalProviderModel(settingsDefaultModel.value)) {
      currentLocalThinking = settingsClaudeThinking.value === "On";
    } else {
      currentClaudeThinking = settingsClaudeThinking.value === "On";
    }
    applyModelSelection(settingsDefaultModel.value);

    // Update active dropdown element highlight
    modelDropdown.querySelectorAll(".dropdown-item").forEach(item => {
      if (item.getAttribute("data-value") === currentModel) {
        item.classList.add("active");
      } else {
        item.classList.remove("active");
      }
    });

    currentTarget = settingsDefaultTarget.value;
    currentTargetText.textContent = currentTarget;
    targetDropdown.querySelectorAll(".dropdown-item").forEach(item => {
      if (item.getAttribute("data-value") === currentTarget) {
        item.classList.add("active");
      } else {
        item.classList.remove("active");
      }
    });

    if (recognition) {
      recognition.lang = settingsSpeechLang.value;
    }

    
    if (settingsWhisperKey && settingsWhisperKey.value.trim()) {
      const newKey = settingsWhisperKey.value.trim();
      fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ groq_api_key: newKey })
      }).then(r => r.json()).then(d => {
        console.log("Whisper settings updated:", d);
        settingsWhisperKey.value = "";
        loadServerSettings();
      }).catch(err => console.error("Failed to update Whisper key:", err));
    }

    currentThemeMode = settingsThemeMode.querySelector(".theme-segment.active")?.getAttribute("data-theme-mode") || "system";
    applyThemeMode();
    saveAppPreferences();
    refreshUsageDisplay();
    settingsModal.classList.add("hidden");
  });

  // --- Resource Usage limits panel logic ---
  // Everything in this panel comes from /api/usage-limits, which reads each
  // provider's live account usage for the sign-in its own CLI stored on the
  // host. Nothing is estimated client-side: a provider without data says why.
  const usageBtn = document.getElementById("usageBtn");
  const usagePopup = document.getElementById("usagePopup");
  const usageToggleSwitch = document.getElementById("usageToggleSwitch");
  const usagePrimaryTitle = document.getElementById("usagePrimaryTitle");
  const usagePrimaryBadge = document.getElementById("usagePrimaryBadge");
  const usagePrimaryNote = document.getElementById("usagePrimaryNote");
  const usagePrimaryRows = document.getElementById("usagePrimaryRows");
  const usageOtherRows = document.getElementById("usageOtherRows");
  const usageFetchedAt = document.getElementById("usageFetchedAt");
  const mainUsageCircle = document.getElementById("mainUsageBtnChartCircle");

  const USAGE_PROVIDER_ORDER = ["claude", "codex", "antigravity", "antigravity_claude", "kimi", "grok", "muse", "deepseek", "zai"];
  const USAGE_PROVIDER_NAMES = {
    claude: "Claude Code",
    codex: "Codex (ChatGPT)",
    antigravity: "Gemini (Antigravity)",
    antigravity_claude: "Claude & GPT via Antigravity",
    kimi: "Kimi Code",
    grok: "Grok Build (xAI)",
    muse: "Muse Code (Meta)",
    deepseek: "DeepSeek",
    zai: "GLM (Z.ai Coding Plan)"
  };
  const USAGE_STATUS_LABELS = {
    ok: "Live",
    local: "Unlimited",
    stale: "Last run",
    not_logged_in: "Not signed in",
    token_expired: "Sign-in expired",
    auth_rejected: "Key rejected",
    unsupported: "No usage API",
    unavailable: "Unavailable",
    loading: "Loading"
  };

  let usageData = null;             // last successful /api/usage-limits payload
  let usageLoadError = "";          // last fetch failure, shown in the panel footer
  let usageFocusProviderId = null;  // provider pinned from the "Other providers" list
  let usageFocusModel = null;       // the model that pin was made for

  async function fetchUsageLimits(forceRefresh = false) {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      return;
    }
    try {
      const response = await fetch(`/api/usage-limits${forceRefresh ? "?refresh=true" : ""}`);
      if (response.status === 401) {
        handleProtectedApiUnauthorized();
        return;
      }
      if (!response.ok) {
        usageLoadError = `Usage request failed (HTTP ${response.status}).`;
      } else {
        usageData = await response.json();
        usageLoadError = "";
      }
    } catch (err) {
      console.error("Error loading usage limits:", err);
      usageLoadError = "Could not load usage from the KookAI server.";
    }
    refreshUsageDisplay();
  }

  usageBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    usagePopup.classList.toggle("hidden");
    if (!usagePopup.classList.contains("hidden")) {
      // Opening the panel is an explicit request for fresh numbers.
      fetchUsageLimits(true);
    }
  });

  // Toggle click usage vs remaining
  usageToggleSwitch.querySelectorAll(".toggle-mode-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      usageToggleSwitch.querySelectorAll(".toggle-mode-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      updateUsageDataDisplay(btn.getAttribute("data-mode"));
    });
  });

  function refreshUsageDisplay() {
    const activeToggleBtn = usageToggleSwitch ? usageToggleSwitch.querySelector(".toggle-mode-btn.active") : null;
    const mode = activeToggleBtn ? activeToggleBtn.getAttribute("data-mode") : "usage";
    updateUsageDataDisplay(mode);
  }

  // Map the selected model to the provider whose account actually meters it.
  function usageProviderIdForModel(model) {
    const catalog = getCatalogModel(model);
    const provider = catalog?.provider;
    if (provider === "local") return "local";
    if (provider === "codex" || isCodexModel(model)) return "codex";
    if (provider === "xai" || isXaiModel(model)) return "grok";
    if (provider === "muse" || isMuseModel(model)) return "muse";
    if (provider === "kimi") return "kimi";
    if (provider === "deepseek") return "deepseek";
    if (provider === "zai") return "zai";
    if (provider === "agy") {
      // Antigravity meters Gemini separately from the Claude/GPT models it serves.
      return (catalog?.usage_bucket === "claude" || catalog?.usage_bucket === "gpt") ? "antigravity_claude" : "antigravity";
    }
    if (provider === "claude" || isClaudeModel(model)) return "claude";
    const lower = getModelLabel(model).toLowerCase();
    if (lower.includes("gemini")) return "antigravity";
    if (lower.includes("kimi")) return "kimi";
    if (lower.includes("glm")) return "zai";
    if (lower.includes("deepseek")) return "deepseek";
    if (lower.includes("grok")) return "grok";
    if (lower.includes("muse")) return "muse";
    if (lower.includes("gpt")) return "codex";
    return "claude";
  }

  function formatResetDuration(resetIso) {
    if (!resetIso) return '';
    try {
      const resetMs = new Date(resetIso).getTime();
      if (!Number.isFinite(resetMs)) return '';
      const diffMs = resetMs - Date.now();
      if (diffMs <= 0) return 'shortly';
      const diffMins = Math.round(diffMs / 60000);
      if (diffMins < 60) return `in ${diffMins} minutes`;
      const diffHours = Math.floor(diffMins / 60);
      const remainingMins = diffMins % 60;
      if (diffHours < 24) return remainingMins > 0 ? `in ${diffHours}h ${remainingMins}m` : `in ${diffHours} hours`;
      const diffDays = Math.floor(diffHours / 24);
      const remHours = diffHours % 24;
      return remHours > 0 ? `in ${diffDays}d ${remHours}h` : `in ${diffDays} days`;
    } catch {
      return '';
    }
  }

  function formatClock(iso) {
    if (!iso) return "";
    try {
      const date = new Date(iso);
      if (!Number.isFinite(date.getTime())) return "";
      return date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  }

  function windowDisplayPercent(win, isUsage) {
    const used = Number(win.usedPercent || 0);
    const remaining = Number(win.remainingPercent ?? Math.max(0, 100 - used));
    return isUsage ? used : remaining;
  }

  function windowDescription(win, isUsage) {
    const used = Number(win.usedPercent || 0);
    const remaining = Number(win.remainingPercent ?? Math.max(0, 100 - used));
    const resetText = formatResetDuration(win.resetTime);
    const resetSuffix = resetText ? `, resets ${resetText}` : "";
    const detail = (win.description || "").trim();
    const detailIsSentence = /[.!]$/.test(detail);
    if (isUsage) {
      return `Used ${used.toFixed(0)}% of this limit${resetSuffix}.${detail && !detailIsSentence ? ` (${detail})` : ""}`;
    }
    if (detailIsSentence) return detail;
    return `${remaining.toFixed(0)}% remaining${resetSuffix}.${detail ? ` (${detail})` : ""}`;
  }

  function makeUsageRing(percent) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 36 36");
    svg.setAttribute("class", "chart-small green-chart");
    const arc = "M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831";
    const bg = document.createElementNS(ns, "path");
    bg.setAttribute("class", "circle-bg");
    bg.setAttribute("d", arc);
    const fg = document.createElementNS(ns, "path");
    fg.setAttribute("class", "circle");
    fg.setAttribute("stroke-dasharray", `${Math.max(0, Math.min(100, Number(percent) || 0))}, 100`);
    fg.setAttribute("d", arc);
    svg.append(bg, fg);
    return svg;
  }

  function buildUsageRow({ label, desc, hint, percentText, ringPercent, statusRow }) {
    const row = document.createElement("div");
    row.className = "usage-row-item" + (statusRow ? " status-row" : "");
    const left = document.createElement("div");
    left.className = "usage-row-left";
    const labelEl = document.createElement("div");
    labelEl.className = "usage-label";
    labelEl.textContent = label;
    const descEl = document.createElement("div");
    descEl.className = "usage-desc";
    descEl.textContent = desc || "";
    left.append(labelEl, descEl);
    if (hint) {
      const hintEl = document.createElement("div");
      hintEl.className = "usage-desc hint";
      hintEl.textContent = hint;
      left.appendChild(hintEl);
    }
    const right = document.createElement("div");
    right.className = "usage-row-right";
    const pctEl = document.createElement("span");
    pctEl.className = "usage-percent-text";
    pctEl.textContent = percentText;
    right.appendChild(pctEl);
    if (ringPercent !== null && ringPercent !== undefined) right.appendChild(makeUsageRing(ringPercent));
    row.append(left, right);
    return row;
  }

  function formatBalance(balance) {
    const total = Number(balance?.total);
    const amount = Number.isFinite(total)
      ? total.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })
      : "—";
    return `${amount} ${balance?.currency || ""}`.trim();
  }

  function shortWindowLabel(win) {
    if (win.kind === "five_hour") return "5h";
    if (win.kind === "weekly") return "Weekly";
    if (win.kind === "monthly") return "Monthly";
    return win.label || win.id || "Window";
  }

  function providerSummary(provider, isUsage) {
    if (!provider) return "No data";
    if (provider.available) {
      const parts = (provider.windows || []).map(win => `${shortWindowLabel(win)} ${windowDisplayPercent(win, isUsage).toFixed(0)}%${isUsage ? "" : " left"}`);
      (provider.balances || []).forEach(balance => parts.push(`Balance ${formatBalance(balance)}`));
      const suffix = provider.status === "stale" ? " (from KookAI's last Claude run)" : "";
      return (parts.join(" · ") || "No windows reported") + suffix;
    }
    return provider.description || USAGE_STATUS_LABELS[provider.status] || "Unavailable";
  }

  function providerBadgeText(provider) {
    const account = provider?.account || {};
    if (provider?.available) {
      return account.plan || account.label || account.email || USAGE_STATUS_LABELS[provider.status] || "Live";
    }
    return provider?.status === "local" ? "Local" : USAGE_STATUS_LABELS[provider?.status] || "Unavailable";
  }

  function placeholderProvider(id) {
    if (id === "local") return {
      id, name: "Local LLM", status: "local", available: false,
      windows: [], balances: [], description: "Runs on your inference server; no cloud account quota.",
    };
    return {
      id,
      name: USAGE_PROVIDER_NAMES[id] || id,
      status: usageData ? "unavailable" : "loading",
      available: false,
      windows: [],
      balances: [],
      account: null,
      signInHint: null,
      description: usageData
        ? "The KookAI server did not report this provider."
        : (usageLoadError || "Loading usage from the KookAI server…")
    };
  }

  function currentUsageProviderId() {
    if (usageFocusProviderId && usageFocusModel === currentModel) return usageFocusProviderId;
    usageFocusProviderId = null;
    return usageProviderIdForModel(currentModel);
  }

  function updateUsageDataDisplay(mode) {
    const isUsage = (mode !== "remain");
    const providers = usageData?.providers || {};
    const modelProviderId = usageProviderIdForModel(currentModel);
    const primaryId = currentUsageProviderId();
    const primary = providers[primaryId] || placeholderProvider(primaryId);

    // The header ring mirrors the selected provider's 5-hour (or first) window.
    const ringValue = primary.available && Number.isFinite(Number(primary.usedPercent))
      ? (isUsage ? Number(primary.usedPercent) : Number(primary.remainingPercent ?? (100 - Number(primary.usedPercent))))
      : 0;
    if (mainUsageCircle) {
      mainUsageCircle.setAttribute("stroke-dasharray", `${Math.max(0, Math.min(100, ringValue))}, 100`);
    }

    if (!usagePrimaryRows) return;

    if (usagePrimaryTitle) {
      usagePrimaryTitle.textContent = `${primary.name || USAGE_PROVIDER_NAMES[primaryId] || primaryId}${primaryId !== modelProviderId ? " (pinned)" : ""}`;
      usagePrimaryTitle.title = primaryId !== modelProviderId ? "Click to return to the selected model's provider" : "";
    }
    if (usagePrimaryBadge) {
      usagePrimaryBadge.textContent = providerBadgeText(primary);
      usagePrimaryBadge.className = `usage-plan-badge status-${primary.status || "loading"}`;
    }

    const account = primary.account || {};
    const noteParts = [];
    if (account.email) {
      noteParts.push(`Signed in as ${account.email}${account.organization ? ` · ${account.organization}` : ""}`);
    } else if (account.label && primary.available) {
      noteParts.push(account.label);
    }
    if (primary.available && primary.description) noteParts.push(primary.description);
    if (usagePrimaryNote) {
      usagePrimaryNote.textContent = noteParts.join(" — ");
      usagePrimaryNote.classList.toggle("hidden", noteParts.length === 0);
    }

    usagePrimaryRows.replaceChildren();
    if (primary.available) {
      (primary.windows || []).forEach(win => {
        const pct = windowDisplayPercent(win, isUsage);
        usagePrimaryRows.appendChild(buildUsageRow({
          label: win.label || win.id || "Usage Limit",
          desc: windowDescription(win, isUsage),
          percentText: `${pct.toFixed(0)}%`,
          ringPercent: pct
        }));
      });
      (primary.balances || []).forEach(balance => {
        const breakdown = [];
        if (Number.isFinite(Number(balance.granted))) breakdown.push(`granted ${Number(balance.granted).toFixed(2)}`);
        if (Number.isFinite(Number(balance.toppedUp))) breakdown.push(`topped up ${Number(balance.toppedUp).toFixed(2)}`);
        usagePrimaryRows.appendChild(buildUsageRow({
          label: `Balance (${balance.currency || "credits"})`,
          desc: breakdown.join(" · ") || "Prepaid balance reported by the provider.",
          percentText: formatBalance(balance),
          ringPercent: null
        }));
      });
    } else {
      usagePrimaryRows.appendChild(buildUsageRow({
        label: USAGE_STATUS_LABELS[primary.status] || "Unavailable",
        desc: primary.description || "",
        hint: primary.signInHint || "",
        percentText: "—",
        ringPercent: null,
        statusRow: true
      }));
    }

    if (usageOtherRows) {
      usageOtherRows.replaceChildren();
      USAGE_PROVIDER_ORDER.filter(id => id !== primaryId).forEach(id => {
        const provider = providers[id] || placeholderProvider(id);
        const row = document.createElement("button");
        row.type = "button";
        row.className = "usage-other-row";
        row.dataset.providerId = id;
        row.title = `Show ${provider.name || id}`;
        const name = document.createElement("span");
        name.className = "usage-other-name";
        name.textContent = provider.name || USAGE_PROVIDER_NAMES[id] || id;
        const pill = document.createElement("span");
        pill.className = `usage-status-pill status-${provider.status || "loading"}`;
        pill.textContent = USAGE_STATUS_LABELS[provider.status] || provider.status || "…";
        const summary = document.createElement("span");
        summary.className = "usage-other-summary";
        summary.textContent = providerSummary(provider, isUsage);
        row.append(name, pill, summary);
        usageOtherRows.appendChild(row);
      });
    }

    if (usageFetchedAt) {
      if (usageLoadError) {
        usageFetchedAt.textContent = usageLoadError;
      } else if (usageData?.generatedAt) {
        usageFetchedAt.textContent = `Updated ${formatClock(usageData.generatedAt)}`;
      } else {
        usageFetchedAt.textContent = "";
      }
    }
  }

  if (usageOtherRows) {
    usageOtherRows.addEventListener("click", (e) => {
      const row = e.target.closest(".usage-other-row");
      if (!row) return;
      e.stopPropagation();
      usageFocusProviderId = row.dataset.providerId;
      usageFocusModel = currentModel;
      refreshUsageDisplay();
    });
  }
  if (usagePrimaryTitle) {
    usagePrimaryTitle.addEventListener("click", (e) => {
      if (!usageFocusProviderId) return;
      e.stopPropagation();
      usageFocusProviderId = null;
      refreshUsageDisplay();
    });
  }

  // Initialize display on load
  refreshUsageDisplay();

  // Close popup when clicking outside
  document.addEventListener("click", (e) => {
    if (!usagePopup.classList.contains("hidden") && !usagePopup.contains(e.target) && e.target !== usageBtn && !usageBtn.contains(e.target)) {
      usagePopup.classList.add("hidden");
    }
  });

  // --- Pairing Modal Logic ---
  const linkMobileBtn = document.getElementById("linkMobileBtn");
  const pairingModal = document.getElementById("pairingModal");
  const closePairingModalBtn = document.getElementById("closePairingModalBtn");
  const pairingQrImg = document.getElementById("pairingQrImg");
  const pairingPinText = document.getElementById("pairingPinText");

  if (linkMobileBtn) {
    const qrLoader = document.getElementById("qrLoader");

    // Smooth transition from loader to QR code when loaded
    pairingQrImg.addEventListener("load", () => {
      if (qrLoader) qrLoader.style.display = "none";
      pairingQrImg.style.display = "block";
      setTimeout(() => {
        pairingQrImg.style.opacity = "1";
      }, 50);
    });

    linkMobileBtn.addEventListener("click", async () => {
      try {
        pairingPinText.textContent = "Loading...";

        // Reset loader/image states
        if (qrLoader) qrLoader.style.display = "flex";
        pairingQrImg.style.display = "none";
        pairingQrImg.style.opacity = "0";
        pairingQrImg.src = "";

        pairingModal.classList.remove("hidden");

        const response = await fetch("/api/pairing-code");
        if (!response.ok) throw new Error("Failed to fetch pairing code");

        const data = await response.json();
        const pin = data.pin;
        pairingPinText.textContent = pin;
        // The QR contains only the mobile deep link. Pairing codes are generated
        // from localhost and Cloudflare does not serve the web landing page.
        const pairingLink = data.pairing_deep_link || `kookai://pair?pin=${encodeURIComponent(pin)}`;
        pairingQrImg.src = `https://api.qrserver.com/v1/create-qr-code/?data=${encodeURIComponent(pairingLink)}&size=200x200&color=0f172a`;
      } catch (err) {
        console.error(err);
        pairingPinText.textContent = "ERROR";
        if (qrLoader) qrLoader.style.display = "none";
      }
    });
  }

  if (closePairingModalBtn) {
    closePairingModalBtn.addEventListener("click", () => {
      pairingModal.classList.add("hidden");
    });
  }

  // --- Add Workspace Folder Modal Logic ---
  const addFolderModal = document.getElementById("addFolderModal");
  const closeAddFolderModalBtn = document.getElementById("closeAddFolderModalBtn");
  const cancelAddFolderBtn = document.getElementById("cancelAddFolderBtn");
  const submitAddFolderBtn = document.getElementById("submitAddFolderBtn");
  const addFolderExistingPanel = document.getElementById("addFolderExistingPanel");
  const addFolderCreatePanel = document.getElementById("addFolderCreatePanel");
  const addFolderPathInput = document.getElementById("addFolderPathInput");
  const addFolderAliasInput = document.getElementById("addFolderAliasInput");
  const createFolderNameInput = document.getElementById("createFolderNameInput");
  const browseFolderBtn = document.getElementById("browseFolderBtn");
  const addFolderError = document.getElementById("addFolderError");
  const addFolderRootHint = document.getElementById("addFolderRootHint");
  const addFolderTabBtns = document.querySelectorAll("[data-add-folder-tab]");

  let addFolderActiveTab = "existing";
  let addFolderSubmitting = false;

  function setAddFolderError(msg) {
    if (!addFolderError) return;
    if (!msg) {
      addFolderError.textContent = "";
      addFolderError.classList.add("hidden");
    } else {
      addFolderError.textContent = msg;
      addFolderError.classList.remove("hidden");
    }
  }

  function setAddFolderTab(tab) {
    addFolderActiveTab = tab === "create" ? "create" : "existing";
    setAddFolderError("");
    addFolderTabBtns.forEach(btn => {
      const isActive = btn.getAttribute("data-add-folder-tab") === addFolderActiveTab;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    if (addFolderExistingPanel) {
      addFolderExistingPanel.classList.toggle("hidden", addFolderActiveTab !== "existing");
    }
    if (addFolderCreatePanel) {
      addFolderCreatePanel.classList.toggle("hidden", addFolderActiveTab !== "create");
    }
    if (submitAddFolderBtn) {
      submitAddFolderBtn.textContent = addFolderActiveTab === "create" ? "Create Folder" : "Add Folder";
    }
    setTimeout(() => {
      if (addFolderActiveTab === "create") {
        createFolderNameInput?.focus();
      } else {
        addFolderPathInput?.focus();
      }
    }, 20);
  }

  function openAddFolderModal() {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      return;
    }
    if (!addFolderModal) return;
    if (addFolderPathInput) addFolderPathInput.value = "";
    if (addFolderAliasInput) addFolderAliasInput.value = "";
    if (createFolderNameInput) createFolderNameInput.value = "";
    if (addFolderRootHint) {
      addFolderRootHint.textContent = defaultWorkspaceRootDir || "workspace root";
    }
    setAddFolderError("");
    addFolderModal.classList.remove("hidden");
    setAddFolderTab("existing");
  }

  function closeAddFolderModal() {
    if (!addFolderModal) return;
    addFolderModal.classList.add("hidden");
    setAddFolderError("");
  }

  function syncProjectsStateFromResponse(data) {
    if (Array.isArray(data.projects)) {
      projectsList = data.projects;
    }
    if (Array.isArray(data.custom_projects)) {
      customProjectsMap = new Map();
      data.custom_projects.forEach(entry => {
        if (entry && typeof entry.name === "string" && typeof entry.path === "string") {
          customProjectsMap.set(entry.name, entry.path);
        }
      });
    }
  }

  async function submitAddFolderModal() {
    if (addFolderSubmitting) return;
    setAddFolderError("");

    let endpoint = "/api/projects/add-folder";
    let payload = {};
    if (addFolderActiveTab === "create") {
      const name = (createFolderNameInput?.value || "").trim();
      if (!name) {
        setAddFolderError("Please enter a folder name.");
        createFolderNameInput?.focus();
        return;
      }
      endpoint = "/api/projects";
      payload = { name };
    } else {
      const folderPath = (addFolderPathInput?.value || "").trim();
      const alias = (addFolderAliasInput?.value || "").trim();
      if (!folderPath) {
        setAddFolderError("Please enter a folder path or click Browse.");
        addFolderPathInput?.focus();
        return;
      }
      endpoint = "/api/projects/add-folder";
      payload = { path: folderPath, name: alias || null };
    }

    addFolderSubmitting = true;
    if (submitAddFolderBtn) {
      submitAddFolderBtn.disabled = true;
      submitAddFolderBtn.textContent = addFolderActiveTab === "create" ? "Creating…" : "Adding…";
    }

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Request failed (${res.status})`);
      }

      syncProjectsStateFromResponse(data);
      const addedProject = typeof data.project === "string" ? data.project : "";
      if (addedProject && !projectsList.includes(addedProject)) {
        projectsList.push(addedProject);
      }
      if (addedProject) {
        currentWorkspace = addedProject;
        if (headerProject) headerProject.textContent = addedProject;
        saveAppPreferences();
        fetchWorkspaceFiles(addedProject);
        startNewConversation();
      }
      renderProjectsTree();
      renderWorkspaceDropdown();
      closeAddFolderModal();
      showKookaiToast(
        addFolderActiveTab === "create"
          ? `Created folder "${addedProject}"`
          : `Added folder "${addedProject}"`
      );
    } catch (err) {
      setAddFolderError(err?.message || "Could not add folder.");
    } finally {
      addFolderSubmitting = false;
      if (submitAddFolderBtn) {
        submitAddFolderBtn.disabled = false;
        submitAddFolderBtn.textContent = addFolderActiveTab === "create" ? "Create Folder" : "Add Folder";
      }
    }
  }

  async function removeCustomWorkspaceFolder(projectName) {
    if (!canUseProtectedWorkspaceApis()) {
      handleProtectedApiUnauthorized();
      return;
    }
    try {
      const res = await fetch(`/api/projects/custom/${encodeURIComponent(projectName)}`, {
        method: "DELETE",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Failed to remove folder (${res.status})`);
      }
      syncProjectsStateFromResponse(data);
      selectedBatchProjects.delete(projectName);
      if (currentWorkspace === projectName) {
        currentWorkspace = projectsList[0] || "";
        if (headerProject) headerProject.textContent = currentWorkspace || "No workspace";
        saveAppPreferences();
        if (currentWorkspace) {
          fetchWorkspaceFiles(currentWorkspace);
        }
      }
      renderProjectsTree();
      renderWorkspaceDropdown();
      renderMultiProjectTargetBar();
      showKookaiToast(`Removed "${projectName}" from Workspaces`);
    } catch (err) {
      showKookaiToast(err?.message || "Could not remove folder.");
    }
  }

  addFolderTabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      setAddFolderTab(btn.getAttribute("data-add-folder-tab"));
    });
  });

  if (browseFolderBtn) {
    browseFolderBtn.addEventListener("click", async () => {
      setAddFolderError("");
      browseFolderBtn.disabled = true;
      const origText = browseFolderBtn.textContent;
      browseFolderBtn.textContent = "Opening…";
      try {
        const res = await fetch("/api/projects/browse", { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `Failed to open folder picker (${res.status})`);
        }
        if (data.path && addFolderPathInput) {
          addFolderPathInput.value = data.path;
          addFolderPathInput.focus();
        }
      } catch (err) {
        setAddFolderError(err?.message || "Could not open folder picker.");
      } finally {
        browseFolderBtn.disabled = false;
        browseFolderBtn.textContent = origText;
      }
    });
  }

  if (submitAddFolderBtn) {
    submitAddFolderBtn.addEventListener("click", () => {
      void submitAddFolderModal();
    });
  }
  if (closeAddFolderModalBtn) {
    closeAddFolderModalBtn.addEventListener("click", closeAddFolderModal);
  }
  if (cancelAddFolderBtn) {
    cancelAddFolderBtn.addEventListener("click", closeAddFolderModal);
  }
  if (addFolderModal) {
    addFolderModal.addEventListener("click", (e) => {
      if (e.target === addFolderModal) closeAddFolderModal();
    });
  }
  [addFolderPathInput, addFolderAliasInput, createFolderNameInput].forEach(input => {
    if (!input) return;
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        void submitAddFolderModal();
      } else if (e.key === "Escape") {
        closeAddFolderModal();
      }
    });
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && addFolderModal && !addFolderModal.classList.contains("hidden")) {
      closeAddFolderModal();
    }
  });

  // Helper for escaping HTML strings safely
  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // --- Local Access State & Logic ---
  const authLoggedOut = document.getElementById("authLoggedOut");
  const authLoggedIn = document.getElementById("authLoggedIn");
  const userProfileBadge = document.getElementById("userProfileBadge");
  const userMenuDropdown = document.getElementById("userMenuDropdown");
  const userAvatar = document.getElementById("userAvatar");
  const userName = document.getElementById("userName");
  const userEmail = document.getElementById("userEmail");
  const userRoleBadge = document.getElementById("userRoleBadge");

  function initLocalAccessUI() {
    if (authLoggedOut) authLoggedOut.classList.add("hidden");
    if (authLoggedIn) authLoggedIn.classList.remove("hidden");
    if (userName) userName.textContent = "Local Workspace";
    if (userEmail) userEmail.textContent = "localhost only";
    if (userRoleBadge) {
      userRoleBadge.classList.remove("hidden");
      userRoleBadge.textContent = "Local";
    }
    if (userAvatar) {
      userAvatar.src = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'><rect width='32' height='32' rx='16' fill='%232563eb'/><text x='50%25' y='50%25' dominant-baseline='central' text-anchor='middle' fill='white' font-family='sans-serif' font-weight='bold' font-size='13'>L</text></svg>";
      userAvatar.style.display = "block";
    }
  }

  if (userProfileBadge) {
    userProfileBadge.addEventListener("click", (e) => {
      e.stopPropagation();
      if (userMenuDropdown) {
        userMenuDropdown.classList.toggle("hidden");
      }
    });
  }

  document.addEventListener("click", (e) => {
    if (userMenuDropdown && !userMenuDropdown.contains(e.target) && !userProfileBadge?.contains(e.target)) {
      userMenuDropdown.classList.add("hidden");
    }
  });

  // Run initializations
  initApp();
});
