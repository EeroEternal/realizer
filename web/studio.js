"use strict";

const app = document.getElementById("app");
const announcer = document.getElementById("studio-announcer");
const studioTabs = [
  { id: "script", label: "剧本" },
  { id: "shots", label: "镜头设计" },
  { id: "production", label: "视频制作" },
  { id: "master", label: "成片" },
];
const tabButtons = new Map();
const tabPanels = new Map();
const shotForms = new Map();
const shotDrafts = new Map();
const shotSyncWarnings = new Map();
const shotDesignFields = [
  "beat",
  "characters",
  "duration",
  "dialogue",
  "screen_text",
  "shot_design",
  "prompt_brief",
  "continuity",
  "from_shot",
];

let currentProject = null;
let currentProjectId = "";
let activeTab = "script";
let draftTitle = "";
let draftScript = "";
let scriptDirty = false;
let listLoading = false;
let saving = false;
let planning = false;
let savingShotId = "";
let planningShotId = "";
let chatSending = false;
let chatApplying = false;
let pendingChat = null;
let listRequestGeneration = 0;
let detailRequestGeneration = 0;
let pollTimer = null;
let pollGeneration = 0;

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function makeButton(label, className, onClick) {
  const button = makeElement("button", className, label);
  button.type = "button";
  if (onClick) button.addEventListener("click", onClick);
  return button;
}

function record(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : null;
}

function asText(value, fallback = "—") {
  if (typeof value === "string" && value.trim()) return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function countValue(value) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.max(0, number) : 0;
}

function formatDate(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds) || seconds <= 0) return "未知";
  const date = new Date(seconds * 1000);
  if (Number.isNaN(date.getTime())) return "未知";
  return new Intl.DateTimeFormat("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

function statusTone(status) {
  if (["complete", "scene_ready", "succeeded", "accepted"].includes(status)) {
    return "is-success";
  }
  if (["failed", "error"].includes(status)) return "is-danger";
  if (["stale", "needs_retake"].includes(status)) return "is-warning";
  return "is-progress";
}

function announce(message) {
  announcer.textContent = message;
}

function setFormStatus(element, message, tone = "") {
  if (!element) return;
  const structuralClass = element.id === "chat-status"
    ? " chat-status"
    : (element.id === "script-status" ? " workspace-action-status" : "");
  element.className = `form-status${structuralClass}${tone ? ` is-${tone}` : ""}`;
  element.textContent = message;
  element.setAttribute("role", tone === "error" ? "alert" : "status");
}

function sameOriginMediaUrl(value) {
  if (typeof value !== "string" || !value.startsWith("/api/projects/")) return null;
  try {
    const url = new URL(value, window.location.origin);
    if (url.origin !== window.location.origin || !url.pathname.startsWith("/api/projects/")) {
      return null;
    }
    return url.href;
  } catch (_error) {
    return null;
  }
}

async function apiRequest(path, options = {}) {
  const headers = { Accept: "application/json", ...(options.headers || {}) };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { ...options, headers });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const body = record(payload);
    let detail = body ? body.detail : null;
    if (typeof detail !== "string" && detail !== undefined) {
      detail = JSON.stringify(detail);
    }
    const error = new Error(asText(detail, `HTTP ${response.status}`));
    error.status = response.status;
    throw error;
  }
  return payload;
}

function projectFromPayload(payload) {
  const body = record(payload);
  const project = body ? record(body.project) : null;
  if (!project || typeof project.id !== "string" || !project.id
      || !Number.isFinite(Number(project.revision))) {
    throw new Error("项目接口返回格式不正确。");
  }
  return project;
}

function makeState(title, detail, tone = "loading") {
  const state = makeElement("div", `state state--${tone}`);
  state.setAttribute("role", tone === "error" ? "alert" : "status");
  state.setAttribute("aria-live", "polite");
  state.append(
    makeElement("p", "state-title", title),
    makeElement("p", "state-detail", detail),
  );
  return state;
}

function coverPlaceholder() {
  const placeholder = makeElement("div", "cover-placeholder");
  placeholder.append(
    makeElement("strong", "", "Realizer"),
    makeElement("span", "", "暂无封面"),
  );
  return placeholder;
}

function makeStat(label, value) {
  const item = makeElement("div");
  item.append(makeElement("dt", "", label), makeElement("dd", "", value));
  return item;
}

function createProjectCard(project) {
  const item = record(project);
  const id = item ? asText(item.id, "").trim() : "";
  if (!id) return null;

  const title = asText(item.title, id);
  const status = asText(item.status, "draft");
  const card = makeElement("a", "project-card");
  card.href = `/studio/${encodeURIComponent(id)}?tab=script`;
  card.setAttribute("aria-label", `打开项目 ${title}`);

  const media = makeElement("div", "project-card-media");
  const coverUrl = sameOriginMediaUrl(item.cover_url);
  if (coverUrl) {
    const image = makeElement("img", "project-cover");
    image.src = coverUrl;
    image.alt = `${title} 封面`;
    image.loading = "lazy";
    image.addEventListener("error", () => image.replaceWith(coverPlaceholder()), { once: true });
    media.append(image);
  } else {
    media.append(coverPlaceholder());
  }

  const body = makeElement("div", "project-card-body");
  const heading = makeElement("div", "project-card-heading");
  heading.append(
    makeElement("h3", "", title),
    makeElement("span", `status-badge ${statusTone(status)}`, status),
  );
  const total = countValue(item.shot_count);
  const accepted = countValue(item.accepted_count);
  const stats = makeElement("dl", "project-stats");
  stats.append(
    makeStat("镜头", `${accepted} / ${total} 已接受`),
    makeStat("更新时间", formatDate(item.updated_at)),
  );
  body.append(heading, stats, makeElement("span", "project-open", "打开工作区 →"));
  card.append(media, body);
  return card;
}

function renderProjectList() {
  stopJobPolling();
  listRequestGeneration += 1;
  detailRequestGeneration += 1;
  currentProject = null;
  currentProjectId = "";
  scriptDirty = false;
  shotDrafts.clear();
  shotSyncWarnings.clear();
  shotForms.clear();
  pendingChat = null;
  document.title = "Realizer · Studio";

  const section = makeElement("section", "studio-list");
  const heading = makeElement("header", "page-heading");
  const headingText = makeElement("div");
  headingText.append(
    makeElement("p", "eyebrow", "AGENT FILM PROJECTS"),
    makeElement("h2", "", "项目"),
    makeElement("p", "page-description", "从剧本开始，逐步完成分镜、镜头制作与成片。现有 /tasks 任务中心仍用于只读历史记录。"),
  );
  const refresh = makeButton("刷新", "button", () => { void loadProjects(); });
  refresh.id = "project-list-refresh";
  heading.append(headingText, refresh);

  const layout = makeElement("div", "list-layout");
  const projectsSection = makeElement("section", "projects-section");
  projectsSection.setAttribute("aria-labelledby", "projects-title");
  projectsSection.append(makeElement("h2", "section-heading", "我的项目"));
  projectsSection.firstChild.id = "projects-title";
  const listState = makeElement("div");
  listState.id = "project-list-state";
  const list = makeElement("div", "project-grid");
  list.id = "project-list";
  list.setAttribute("aria-busy", "true");
  projectsSection.append(listState, list);

  const form = makeElement("form", "new-project-panel");
  form.id = "new-project";
  form.append(
    makeElement("h2", "", "新建项目"),
    makeElement("p", "panel-description", "先提交剧本；生成分镜、制作视频和合成都由你逐步确认。"),
  );
  const titleField = makeElement("div", "field");
  const titleLabel = makeElement("label", "", "项目标题（可选）");
  titleLabel.htmlFor = "new-project-title";
  const titleInput = makeElement("input", "text-input");
  titleInput.id = "new-project-title";
  titleInput.name = "title";
  titleInput.type = "text";
  titleInput.maxLength = 200;
  titleInput.autocomplete = "off";
  titleInput.placeholder = "未命名项目";
  titleField.append(titleLabel, titleInput);

  const scriptField = makeElement("div", "field");
  const scriptLabel = makeElement("label", "", "剧本");
  scriptLabel.htmlFor = "new-project-script";
  const scriptInput = makeElement("textarea", "script-textarea");
  scriptInput.id = "new-project-script";
  scriptInput.name = "script";
  scriptInput.required = true;
  scriptInput.rows = 14;
  scriptInput.placeholder = "输入场景、角色、动作与对白…";
  scriptField.append(scriptLabel, scriptInput);

  const submit = makeElement("button", "button button--primary", "创建项目");
  submit.type = "submit";
  submit.id = "create-project-submit";
  const status = makeElement("p", "form-status");
  status.id = "new-project-status";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  form.append(titleField, scriptField, submit, status);
  form.addEventListener("submit", createProject);

  layout.append(projectsSection, form);
  section.append(heading, layout);
  app.replaceChildren(section);
  void loadProjects();
}

async function loadProjects() {
  if (listLoading) return;
  listLoading = true;
  const generation = ++listRequestGeneration;
  const list = document.getElementById("project-list");
  const state = document.getElementById("project-list-state");
  const refresh = document.getElementById("project-list-refresh");
  if (!list || !state || !refresh) {
    listLoading = false;
    return;
  }

  refresh.disabled = true;
  list.setAttribute("aria-busy", "true");
  list.replaceChildren();
  state.replaceChildren(makeState("正在加载项目…", "正在读取 Studio 项目列表。"));

  try {
    const response = await fetch("/api/projects", {
      headers: { Accept: "application/json" },
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      const body = record(payload);
      throw new Error(asText(body?.detail, `HTTP ${response.status}`));
    }
    const body = record(payload);
    if (!body || !Array.isArray(body.projects)) {
      throw new Error("项目列表接口返回格式不正确。");
    }
    if (generation !== listRequestGeneration || currentProjectId) return;

    const fragment = document.createDocumentFragment();
    let count = 0;
    for (const project of body.projects) {
      const card = createProjectCard(project);
      if (card) {
        fragment.append(card);
        count += 1;
      }
    }
    list.replaceChildren(fragment);
    state.replaceChildren();
    if (count === 0) {
      state.append(makeState("暂无项目", "在右侧输入剧本，创建第一个 Studio 项目。", "empty"));
    } else if (count < body.projects.length) {
      state.append(makeState("部分项目无法显示", "格式不正确的项目记录已跳过。", "error"));
    }
  } catch (error) {
    if (generation !== listRequestGeneration) return;
    const message = error instanceof Error ? error.message : "未知错误";
    state.replaceChildren(makeState("项目加载失败", `${message} 请点击“刷新”重试。`, "error"));
  } finally {
    if (generation === listRequestGeneration) {
      listLoading = false;
      refresh.disabled = false;
      list.setAttribute("aria-busy", "false");
    }
  }
}

async function createProject(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const titleInput = document.getElementById("new-project-title");
  const scriptInput = document.getElementById("new-project-script");
  const submit = document.getElementById("create-project-submit");
  const status = document.getElementById("new-project-status");
  const title = titleInput.value.trim();
  const script = scriptInput.value.trim();
  if (!script) {
    setFormStatus(status, "请输入剧本后再创建项目。", "error");
    scriptInput.focus();
    return;
  }

  submit.disabled = true;
  titleInput.disabled = true;
  scriptInput.disabled = true;
  setFormStatus(status, "正在创建项目…");
  try {
    const payload = await apiRequest("/api/projects", {
      method: "POST",
      body: JSON.stringify({ title, script }),
    });
    const project = projectFromPayload(payload);
    announce(`项目 ${asText(project.title, project.id)} 已创建。`);
    window.location.assign(`/studio/${encodeURIComponent(project.id)}?tab=script`);
  } catch (error) {
    const message = error instanceof Error ? error.message : "未知错误";
    setFormStatus(status, `创建失败：${message}`, "error");
  } finally {
    if (document.contains(form)) {
      submit.disabled = false;
      titleInput.disabled = false;
      scriptInput.disabled = false;
    }
  }
}

function projectIdFromPath(pathname) {
  const match = /^\/studio\/([^/]+)\/?$/.exec(pathname);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch (_error) {
    return match[1];
  }
}

function isJobActive(project = currentProject) {
  const job = project ? record(project.active_job) : null;
  return Boolean(job && ["queued", "running"].includes(job.status));
}

function isWorkspaceBusy() {
  return saving || planning || Boolean(savingShotId) || Boolean(planningShotId)
    || chatSending || chatApplying;
}

function jobKindLabel(kind) {
  if (kind === "plan_scene") return "分镜规划";
  if (kind === "plan_shot") return "镜头提示词规划";
  if (kind === "generate") return "视频生成";
  if (kind === "mix") return "成片合成";
  return asText(kind, "项目任务");
}

function jobStateLabel(status) {
  const labels = {
    queued: "排队中",
    running: "运行中",
    succeeded: "已完成",
    failed: "失败",
  };
  return labels[status] || asText(status, "未知");
}

function stopJobPolling() {
  pollGeneration += 1;
  if (pollTimer !== null) window.clearTimeout(pollTimer);
  pollTimer = null;
}

function startJobPolling() {
  if (!isJobActive()) return;
  if (pollTimer !== null) window.clearTimeout(pollTimer);
  const generation = ++pollGeneration;
  pollTimer = window.setTimeout(() => { void pollProjectJob(generation); }, 2000);
}

async function pollProjectJob(generation) {
  if (generation !== pollGeneration || !currentProject || !isJobActive()) return;
  pollTimer = null;
  let project;
  try {
    project = await loadProject({ preserveEditor: true, fromPoll: true });
  } catch (error) {
    if (generation !== pollGeneration) return;
    const jobStatus = document.getElementById("job-status");
    if (jobStatus) {
      jobStatus.className = "job-status is-error";
      jobStatus.replaceChildren(makeElement(
        "p",
        "",
        `任务状态刷新失败：${error instanceof Error ? error.message : "未知错误"} 将继续刷新状态；不会自动重试任务。`,
      ));
    }
    if (isJobActive()) {
      pollTimer = window.setTimeout(() => { void pollProjectJob(generation); }, 2000);
    }
    return;
  }
  if (!project || generation !== pollGeneration) return;
  if (isJobActive()) {
    pollTimer = window.setTimeout(() => { void pollProjectJob(generation); }, 2000);
  } else {
    const lastJob = record(project.last_job);
    if (lastJob) announce(`${jobKindLabel(lastJob.kind)}${jobStateLabel(lastJob.status)}。`);
  }
}

function renderWorkspaceShell(projectId) {
  tabButtons.clear();
  tabPanels.clear();
  const section = makeElement("section", "studio-workspace");
  const back = makeElement("a", "back-link", "← 返回项目列表");
  back.href = "/studio";

  const header = makeElement("header", "workspace-header");
  const heading = makeElement("div", "workspace-heading");
  const titleRow = makeElement("div", "workspace-title-row");
  const title = makeElement("h2", "", "正在加载项目…");
  title.id = "workspace-title";
  const badge = makeElement("span", "status-badge is-progress", "loading");
  badge.id = "workspace-status";
  titleRow.append(title, badge);
  const description = makeElement("p", "workspace-description", `项目 ID：${projectId}`);
  description.id = "workspace-project-id";
  const meta = makeElement("dl", "workspace-meta");
  const revision = makeStat("修订版本", "—");
  revision.id = "workspace-revision";
  const updated = makeStat("更新时间", "—");
  updated.id = "workspace-updated";
  meta.append(revision, updated);
  heading.append(makeElement("p", "eyebrow", "PROJECT WORKSPACE"), titleRow, description, meta);

  const actions = makeElement("div", "workspace-actions");
  const save = makeButton("保存剧本", "button button--primary", () => { void saveScript(); });
  save.id = "workspace-save";
  save.disabled = true;
  const refresh = makeButton("刷新", "button", () => { void refreshProject(false); });
  refresh.id = "workspace-refresh";
  actions.append(save, refresh);
  header.append(heading, actions);

  const jobStatus = makeElement("div", "job-status");
  jobStatus.id = "job-status";
  jobStatus.setAttribute("role", "status");
  jobStatus.setAttribute("aria-live", "polite");
  jobStatus.setAttribute("aria-atomic", "true");
  jobStatus.append(makeElement("p", "", "正在读取任务状态…"));

  const actionStatus = makeElement("p", "form-status workspace-action-status");
  actionStatus.id = "script-status";
  actionStatus.setAttribute("role", "status");
  actionStatus.setAttribute("aria-live", "polite");
  actionStatus.setAttribute("aria-atomic", "true");

  const layout = makeElement("div", "workspace-layout");
  const main = makeElement("div", "workspace-main");
  const tabs = makeElement("div", "studio-tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "项目制作阶段");
  const panels = document.createDocumentFragment();

  studioTabs.forEach((tab, index) => {
    const button = makeButton(tab.label, "tab", () => navigateStudioTab(tab.id));
    button.id = `studio-tab-${tab.id}`;
    button.setAttribute("role", "tab");
    button.setAttribute("aria-controls", `studio-panel-${tab.id}`);
    button.addEventListener("keydown", (event) => handleTabKeydown(event, index));
    tabButtons.set(tab.id, button);
    tabs.append(button);

    const panel = makeElement("section", "tabpanel");
    panel.id = `studio-panel-${tab.id}`;
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", button.id);
    panel.tabIndex = 0;
    panel.hidden = true;
    tabPanels.set(tab.id, panel);
    panels.append(panel);
  });
  main.append(tabs, panels);

  const agent = makeElement("aside", "agent-panel");
  renderAgentPanel(agent);
  layout.append(main, agent);
  section.append(back, header, jobStatus, actionStatus, layout);
  app.replaceChildren(section);
  renderWorkspaceFromUrl();
}

function navigateStudioTab(tab) {
  if (!studioTabs.some((entry) => entry.id === tab) || tab === activeTab) return;
  const params = new URLSearchParams(window.location.search);
  params.set("tab", tab);
  const url = new URL(window.location.href);
  url.search = params.toString();
  history.pushState({ tab }, "", url);
  renderWorkspaceFromUrl();
}

function handleTabKeydown(event, index) {
  let nextIndex = null;
  if (event.key === "ArrowRight") nextIndex = (index + 1) % studioTabs.length;
  if (event.key === "ArrowLeft") nextIndex = (index - 1 + studioTabs.length) % studioTabs.length;
  if (event.key === "Home") nextIndex = 0;
  if (event.key === "End") nextIndex = studioTabs.length - 1;
  if (nextIndex === null) return;
  event.preventDefault();
  const next = studioTabs[nextIndex];
  navigateStudioTab(next.id);
  tabButtons.get(next.id).focus();
}

function renderWorkspaceFromUrl() {
  if (!currentProjectId || tabPanels.size === 0) return;
  const params = new URLSearchParams(window.location.search);
  const requested = params.get("tab");
  const tab = studioTabs.some((entry) => entry.id === requested) ? requested : "script";
  if (requested !== tab) {
    params.set("tab", tab);
    const url = new URL(window.location.href);
    url.search = params.toString();
    history.replaceState({ tab }, "", url);
  }
  activeTab = tab;

  for (const entry of studioTabs) {
    const selected = entry.id === tab;
    const button = tabButtons.get(entry.id);
    const panel = tabPanels.get(entry.id);
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  }
  renderActivePanel();
}

function renderActivePanel() {
  const panel = tabPanels.get(activeTab);
  if (!panel) return;
  if (!currentProject) {
    panel.replaceChildren(makeState("正在加载项目…", "正在读取项目剧本与分镜状态。"));
    return;
  }
  if (activeTab === "script") {
    renderScriptTab(panel);
  } else if (activeTab === "shots") {
    renderShotsTab(panel);
  } else {
    renderPlaceholder(panel, activeTab);
  }
  updateWorkspaceHeader();
}

function renderPlaceholder(panel, tab) {
  const content = {
    shots: ["镜头设计", "分镜生成后，这里将提供镜头卡片、分页与手动编辑。该阶段将在后续任务中开放。"],
    production: ["视频制作", "这里将提供提示词编辑、逐镜生成、评审与接受/重拍。本任务不会启动 H3 或自动生成视频。"],
    master: ["成片", "接受全部镜头后，这里将提供成片合成与播放。该阶段将在后续任务中开放。"],
  };
  const [title, detail] = content[tab] || content.shots;
  const placeholder = makeElement("div", "placeholder-panel");
  placeholder.append(makeElement("h3", "", title), makeElement("p", "", detail));
  panel.replaceChildren(placeholder);
}

function updateWorkspaceHeader() {
  if (!currentProject) return;
  const title = document.getElementById("workspace-title");
  const badge = document.getElementById("workspace-status");
  const revision = document.getElementById("workspace-revision");
  const updated = document.getElementById("workspace-updated");
  if (!title || !badge || !revision || !updated) return;

  const projectTitle = asText(currentProject.title, currentProject.id);
  const status = asText(currentProject.status, "draft");
  title.textContent = projectTitle;
  badge.className = `status-badge ${statusTone(status)}`;
  badge.textContent = status;
  revision.replaceChildren(
    makeElement("dt", "", "修订版本"),
    makeElement("dd", "", `r${asText(currentProject.revision, "0")}`),
  );
  updated.replaceChildren(
    makeElement("dt", "", "更新时间"),
    makeElement("dd", "", formatDate(currentProject.updated_at)),
  );
  document.title = `${projectTitle} · Realizer Studio`;
  renderJobStatus();
  updateEditorControls();
}

function renderJobStatus() {
  const container = document.getElementById("job-status");
  if (!container || !currentProject) return;
  const activeJob = record(currentProject.active_job);
  const lastJob = record(currentProject.last_job);
  container.className = "job-status";
  const lines = [];

  if (isJobActive()) {
    container.classList.add("is-active");
    lines.push(`${jobKindLabel(activeJob.kind)}：${jobStateLabel(activeJob.status)}。每 2 秒刷新项目状态；编辑与重新规划暂时不可用。`);
  } else if (lastJob) {
    lines.push(`最近任务 · ${jobKindLabel(lastJob.kind)}：${jobStateLabel(lastJob.status)}。`);
    if (lastJob.status === "failed") {
      container.classList.add("is-error");
      lines.push(`错误：${asText(lastJob.error, "任务未记录错误详情。")}`);
    }
  } else {
    lines.push("项目任务：尚未运行。");
  }
  lines.push("H3：本阶段仅编辑剧本、镜头设计和规划提示词，不生成视频。请单独准备 H3 服务供后续制作阶段使用。");
  container.replaceChildren(...lines.map((line) => makeElement("p", line.startsWith("H3：") ? "h3-note" : "", line)));
}

function renderScriptTab(panel) {
  const form = makeElement("form", "script-editor");
  form.id = "script-editor";
  const titleField = makeElement("div", "field");
  const titleLabel = makeElement("label", "", "项目标题");
  titleLabel.htmlFor = "project-title";
  const titleInput = makeElement("input", "text-input");
  titleInput.id = "project-title";
  titleInput.name = "title";
  titleInput.type = "text";
  titleInput.maxLength = 200;
  titleInput.autocomplete = "off";
  titleInput.value = scriptDirty ? draftTitle : asText(currentProject.title, "");
  titleField.append(titleLabel, titleInput);

  const scriptField = makeElement("div", "field");
  const scriptLabel = makeElement("label", "", "剧本");
  scriptLabel.htmlFor = "project-script";
  const scriptInput = makeElement("textarea", "script-textarea");
  scriptInput.id = "project-script";
  scriptInput.name = "script";
  scriptInput.required = true;
  scriptInput.rows = 20;
  scriptInput.value = scriptDirty ? draftScript : asText(currentProject.script, "");
  scriptInput.setAttribute("aria-describedby", "project-script-hint");
  const hint = makeElement("p", "field-hint", "保存使用当前修订版本；若他处已修改项目，保存会返回冲突而不会覆盖新内容。");
  hint.id = "project-script-hint";
  scriptField.append(scriptLabel, scriptInput, hint);

  function updateDraft() {
    draftTitle = titleInput.value;
    draftScript = scriptInput.value;
    scriptDirty = draftTitle !== asText(currentProject.title, "")
      || draftScript !== asText(currentProject.script, "");
    updateEditorControls();
  }
  titleInput.addEventListener("input", updateDraft);
  scriptInput.addEventListener("input", updateDraft);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void saveScript();
  });

  const warnings = makeElement("div");
  warnings.id = "script-warnings";
  const actions = makeElement("div", "form-actions");
  const primaryActions = makeElement("div", "script-primary-actions");
  const save = makeElement("button", "button button--primary", "保存剧本");
  save.type = "submit";
  save.id = "script-save";
  const plan = makeButton("生成分镜", "button", () => { void startPlanScene(); });
  plan.id = "plan-scene";
  primaryActions.append(save, plan);
  actions.append(primaryActions);
  form.append(titleField, scriptField, warnings, actions);

  const summary = makeElement("section", "summary-section");
  summary.setAttribute("aria-labelledby", "plan-summary-title");
  const summaryHeading = makeElement("div", "summary-header");
  const summaryTitle = makeElement("h3", "", "场景与角色");
  summaryTitle.id = "plan-summary-title";
  const planName = makeElement("span", "summary-count");
  planName.id = "scene-plan-title";
  summaryHeading.append(summaryTitle, planName);
  const logline = makeElement("p", "scene-plan-logline");
  logline.id = "scene-plan-logline";

  const sceneHeading = makeElement("h3", "", "场景摘要");
  const scenes = makeElement("div");
  scenes.id = "scene-summary";
  const characterHeading = makeElement("h3", "", "角色摘要");
  const characters = makeElement("div");
  characters.id = "character-summary";
  summary.append(summaryHeading, logline, sceneHeading, scenes, characterHeading, characters);

  panel.replaceChildren(form, summary);
  draftTitle = titleInput.value;
  draftScript = scriptInput.value;
  renderScriptWarnings();
  renderPlanSummaries();
  updateEditorControls();
}

function updateEditorControls() {
  const active = isJobActive();
  const titleInput = document.getElementById("project-title");
  const scriptInput = document.getElementById("project-script");
  const save = document.getElementById("script-save");
  const headerSave = document.getElementById("workspace-save");
  const refresh = document.getElementById("workspace-refresh");
  const plan = document.getElementById("plan-scene");
  const busy = isWorkspaceBusy();
  const script = scriptInput ? scriptInput.value : draftScript;
  const hasPlan = Boolean(currentProject && (record(currentProject.scene_plan)
    || (Array.isArray(currentProject.shots) && currentProject.shots.length > 0)));

  if (titleInput) titleInput.disabled = active || busy;
  if (scriptInput) scriptInput.disabled = active || busy;
  if (save) save.disabled = active || busy || !scriptDirty;
  if (headerSave) headerSave.disabled = active || busy || !scriptDirty || activeTab !== "script";
  if (refresh) refresh.disabled = busy;
  if (plan) {
    plan.textContent = hasPlan ? "重新生成分镜" : "生成分镜";
    plan.disabled = active || busy || scriptDirty || !script.trim();
    plan.title = scriptDirty
      ? "请先保存剧本，再生成分镜。"
      : (!script.trim() ? "请输入并保存剧本。" : "使用已保存的剧本规划场景与镜头；不会生成视频。");
  }
  updateShotControls();
  updateChatControls();
}

function renderScriptWarnings() {
  const container = document.getElementById("script-warnings");
  if (!container || !currentProject) return;
  const warnings = [];
  if (currentProject.scene_plan_stale) {
    warnings.push("剧本已修改，当前分镜可能已过期。请检查内容并重新生成分镜；旧分镜在替换前仍可查看。");
  }
  const hasPlan = Boolean(record(currentProject.scene_plan)
    || (Array.isArray(currentProject.shots) && currentProject.shots.length > 0));
  if (hasPlan) {
    warnings.push("替换现有分镜时，当前项目、镜头与已有结果会先归档，再按已保存剧本重新规划。不会自动接受或重拍任何镜头。");
  }
  container.replaceChildren(...warnings.map((warning) => makeElement("p", "inline-warning", warning)));
}

function renderPlanSummaries() {
  if (!currentProject) return;
  const plan = record(currentProject.scene_plan);
  const title = document.getElementById("scene-plan-title");
  const logline = document.getElementById("scene-plan-logline");
  if (title) {
    const sceneCount = plan && Array.isArray(plan.scenes) ? plan.scenes.length : 0;
    const shotCount = Array.isArray(currentProject.shots) ? currentProject.shots.length : 0;
    title.textContent = plan
      ? `${asText(plan.title, "未命名分镜")} · ${sceneCount} 个场景 · ${shotCount} 个镜头`
      : "尚未生成分镜";
  }
  if (logline) logline.textContent = plan ? asText(plan.logline, "") : "";
  renderSceneSummary(document.getElementById("scene-summary"), plan);
  renderCharacterSummary(document.getElementById("character-summary"), plan);
}

function renderSceneSummary(container, scenePlan) {
  if (!container) return;
  const scenes = scenePlan && Array.isArray(scenePlan.scenes) ? scenePlan.scenes : [];
  if (scenes.length === 0) {
    container.replaceChildren(makeElement("p", "empty-summary", "暂无场景。保存剧本后点击“生成分镜”。"));
    return;
  }
  const grid = makeElement("div", "scene-grid");
  const shots = Array.isArray(currentProject.shots) ? currentProject.shots : [];
  scenes.forEach((value, index) => {
    const scene = record(value) || {};
    const card = makeElement("article", "scene-card");
    card.append(makeElement("h4", "", `${index + 1}. ${asText(scene.heading, "未命名场景")}`));
    const details = [
      ["地点", scene.location],
      ["时间", scene.time_of_day],
      ["天气", scene.weather],
      ["风格", scene.style],
      ["道具", Array.isArray(scene.objects) ? scene.objects.join("、") : scene.objects],
    ];
    for (const [label, detail] of details) {
      const text = asText(detail, "");
      if (text) card.append(makeElement("p", "scene-detail", `${label}：${text}`));
    }
    const shotCount = shots.filter((shot) => record(shot)?.scene_index === index).length;
    card.append(makeElement("p", "scene-detail", `${shotCount} 个镜头`));
    grid.append(card);
  });
  container.replaceChildren(grid);
}

function renderCharacterSummary(container, scenePlan) {
  if (!container) return;
  const characters = scenePlan && Array.isArray(scenePlan.characters) ? scenePlan.characters : [];
  if (characters.length === 0) {
    container.replaceChildren(makeElement("p", "empty-summary", "暂无角色信息。"));
    return;
  }
  const grid = makeElement("div", "character-grid");
  characters.forEach((value, index) => {
    const character = record(value) || {};
    const card = makeElement("article", "character-card");
    card.append(makeElement("h4", "", asText(character.name ?? character.id, `角色 ${index + 1}`)));
    const details = [
      ["ID", character.id],
      ["性别", character.gender],
      ["年龄", character.age],
      ["外貌", character.appearance],
      ["服装", character.costume],
      ["备注", character.notes],
    ];
    for (const [label, detail] of details) {
      const text = asText(detail, "");
      if (text) card.append(makeElement("p", "character-detail", `${label}：${text}`));
    }
    grid.append(card);
  });
  container.replaceChildren(grid);
}

function renderAgentPanel(agent) {
  agent.setAttribute("aria-labelledby", "agent-panel-title");
  const agentTitle = makeElement("h2", "", "Agent 助手");
  agentTitle.id = "agent-panel-title";
  const description = makeElement(
    "p",
    "panel-description",
    "通过对话修改剧本、角色、场景与镜头。Agent 只提出修改；你确认前不会应用。",
  );
  const messages = makeElement("div", "chat-messages");
  messages.id = "chat-messages";
  messages.setAttribute("role", "log");
  messages.setAttribute("aria-live", "polite");
  messages.setAttribute("aria-relevant", "additions text");

  const preview = makeElement("section", "chat-preview");
  preview.id = "chat-preview";
  preview.hidden = true;
  preview.setAttribute("aria-labelledby", "chat-preview-title");
  const previewTitle = makeElement("h3", "", "修改预览（尚未应用）");
  previewTitle.id = "chat-preview-title";
  const diff = makeElement("ol", "chat-diff");
  diff.id = "chat-diff";
  const previewActions = makeElement("div", "chat-preview-actions");
  const apply = makeButton("应用修改", "button button--primary", () => { void applyChatChanges(); });
  apply.id = "chat-apply";
  apply.disabled = true;
  const cancel = makeButton("取消", "button", cancelChatChanges);
  cancel.id = "chat-cancel";
  cancel.disabled = true;
  previewActions.append(apply, cancel);
  preview.append(previewTitle, diff, previewActions);

  const form = makeElement("form", "chat-form");
  form.id = "chat-form";
  const field = makeElement("div", "field");
  const label = makeElement("label", "", "告诉 Agent 要修改什么");
  label.htmlFor = "chat-input";
  const input = makeTextArea(4);
  input.id = "chat-input";
  input.name = "message";
  input.disabled = true;
  input.placeholder = "例如：把第二镜改为清晨，并说明需要修改的字段…";
  input.addEventListener("input", updateChatControls);
  field.append(label, input);
  const send = makeButton("发送", "button button--primary", () => { void sendChatMessage(); });
  send.id = "chat-send";
  send.disabled = true;
  const status = makeElement("p", "form-status chat-status");
  status.id = "chat-status";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.setAttribute("aria-atomic", "true");
  form.append(field, send, status);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void sendChatMessage();
  });
  agent.append(agentTitle, description, messages, preview, form);
  renderChatMessages();
  renderChatProposal();
  updateChatControls();
}

function renderChatMessages() {
  const container = document.getElementById("chat-messages");
  if (!container) return;
  const history = currentProject && Array.isArray(currentProject.chat) ? currentProject.chat : [];
  if (history.length === 0) {
    container.replaceChildren(makeElement("p", "chat-empty", "暂无对话。描述你希望修改的项目内容。"));
    return;
  }
  const fragment = document.createDocumentFragment();
  for (const value of history) {
    const message = record(value);
    if (!message || typeof message.content !== "string") continue;
    const role = message.role === "assistant" ? "assistant" : "user";
    const article = makeElement("article", `chat-message is-${role}`);
    article.append(
      makeElement("strong", "chat-message-role", role === "assistant" ? "Agent" : "你"),
      makeElement("p", "chat-message-content", message.content),
    );
    fragment.append(article);
  }
  container.replaceChildren(fragment);
}

function formatDiffValue(value) {
  if (value === undefined || value === null) return "（无）";
  if (typeof value === "string") return value;
  const serialized = JSON.stringify(value, null, 2);
  return serialized === undefined ? String(value) : serialized;
}

function renderChatProposal() {
  const preview = document.getElementById("chat-preview");
  const list = document.getElementById("chat-diff");
  if (!preview || !list) return;
  if (!pendingChat) {
    preview.hidden = true;
    list.replaceChildren();
    updateChatControls();
    return;
  }

  const fragment = document.createDocumentFragment();
  const entries = Array.isArray(pendingChat.diff) ? pendingChat.diff : [];
  entries.forEach((value) => {
    const entry = record(value) || {};
    const item = makeElement("li", "chat-diff-entry");
    const values = makeElement("div", "chat-diff-values");
    item.append(makeElement("code", "chat-diff-path", asText(entry.path, "项目")), values);
    const before = makeElement("div", "chat-diff-before");
    before.append(makeElement("span", "", "修改前"), makeElement("pre", "", formatDiffValue(entry.before)));
    const after = makeElement("div", "chat-diff-after");
    after.append(makeElement("span", "", "修改后"), makeElement("pre", "", formatDiffValue(entry.after)));
    values.append(before, after);
    fragment.append(item);
  });
  if (entries.length === 0) {
    fragment.append(makeElement("li", "chat-diff-empty", "Agent 没有提出可应用的字段变化。"));
  }
  list.replaceChildren(fragment);
  preview.hidden = false;
  const apply = document.getElementById("chat-apply");
  if (apply) apply.hidden = entries.length === 0;
  updateChatControls();
}

function updateChatControls() {
  const input = document.getElementById("chat-input");
  const send = document.getElementById("chat-send");
  const apply = document.getElementById("chat-apply");
  const cancel = document.getElementById("chat-cancel");
  const disabled = !currentProject || isJobActive() || isWorkspaceBusy();
  if (input) input.disabled = disabled || Boolean(pendingChat);
  if (send) send.disabled = disabled || Boolean(pendingChat);
  if (apply) apply.disabled = disabled;
  if (cancel) cancel.disabled = disabled;
}

async function sendChatMessage() {
  if (!currentProject || isWorkspaceBusy() || isJobActive()) return;
  const input = document.getElementById("chat-input");
  const status = document.getElementById("chat-status");
  if (pendingChat) {
    setFormStatus(status, "请先应用或取消当前修改预览。", "error");
    return;
  }
  const message = input ? input.value.trim() : "";
  if (!message) {
    setFormStatus(status, "请输入要交给 Agent 的修改要求。", "error");
    if (input) input.focus();
    return;
  }

  const projectId = currentProjectId;
  chatSending = true;
  setFormStatus(status, "正在等待 Agent 回复；返回的修改不会自动应用…");
  updateEditorControls();
  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}/chat`, {
      method: "POST",
      body: JSON.stringify({ message }),
    });
    if (projectId !== currentProjectId) return;
    const body = record(payload);
    const changes = body ? record(body.changes) : null;
    if (!body || typeof body.reply !== "string" || !changes || !Array.isArray(body.diff)
        || !Number.isFinite(Number(body.base_revision))) {
      throw new Error("Agent 对话接口返回格式不正确。");
    }
    pendingChat = {
      reply: body.reply,
      changes,
      diff: body.diff,
      base_revision: Number(body.base_revision),
    };
    const history = Array.isArray(currentProject.chat) ? currentProject.chat : [];
    const now = Date.now() / 1000;
    currentProject.chat = [
      ...history,
      { role: "user", content: message, at: now },
      { role: "assistant", content: body.reply, at: now },
    ];
    if (input) input.value = "";
    renderChatMessages();
    renderChatProposal();
    setFormStatus(document.getElementById("chat-status"), "Agent 已回复。请检查差异，再选择应用或取消。", "success");
    announce("Agent 修改预览已就绪，尚未应用。");
  } catch (error) {
    showProjectError(error, document.getElementById("chat-status"));
  } finally {
    chatSending = false;
    updateEditorControls();
  }
}

async function applyChatChanges() {
  if (!currentProject || !pendingChat || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("chat-status");
  if (Number(pendingChat.base_revision) !== Number(currentProject.revision)) {
    const error = new Error("项目修订已变化，这份修改预览已过期。请重新加载并再次请求 Agent 修改。");
    error.status = 409;
    showProjectError(error, status);
    return;
  }

  const projectId = currentProjectId;
  const proposal = pendingChat;
  chatApplying = true;
  setFormStatus(status, "正在应用已确认的 Agent 修改…");
  updateEditorControls();
  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      body: JSON.stringify({
        base_revision: currentProject.revision,
        changes: proposal.changes,
      }),
    });
    if (projectId !== currentProjectId) return;
    adoptProject(projectFromPayload(payload));
    pendingChat = null;
    renderWorkspaceFromUrl();
    renderChatMessages();
    renderChatProposal();
    setFormStatus(
      document.getElementById("chat-status"),
      `已应用 Agent 修改 · 修订 r${currentProject.revision}`,
      "success",
    );
    announce("Agent 修改已应用。");
  } catch (error) {
    showProjectError(error, document.getElementById("chat-status"));
  } finally {
    chatApplying = false;
    updateEditorControls();
  }
}

function cancelChatChanges() {
  if (!pendingChat || chatApplying || chatSending || isJobActive()) return;
  pendingChat = null;
  renderChatProposal();
  setFormStatus(document.getElementById("chat-status"), "已取消本次 Agent 修改；项目未更改。", "success");
  announce("已取消 Agent 修改预览。");
}

function shotById(shotId) {
  const shots = currentProject && Array.isArray(currentProject.shots) ? currentProject.shots : [];
  return shots.find((shot) => record(shot)?.id === shotId) || null;
}

function shotDraftFromShot(shot) {
  return {
    beat: asText(shot.beat, ""),
    characters: Array.isArray(shot.characters) ? shot.characters.join(", ") : "",
    duration: String(shot.duration ?? 6),
    dialogue: Array.isArray(shot.dialogue) ? shot.dialogue.join("\n") : "",
    screen_text: Array.isArray(shot.screen_text) ? shot.screen_text.join("\n") : "",
    shot_design: asText(shot.shot_design, ""),
    prompt_brief: asText(shot.prompt_brief, ""),
    continuity: asText(shot.continuity, "hard_cut"),
    from_shot: asText(shot.from_shot, ""),
  };
}

function getShotDraft(shot) {
  if (!shotDrafts.has(shot.id)) shotDrafts.set(shot.id, shotDraftFromShot(shot));
  return shotDrafts.get(shot.id);
}

function shotDraftChangedFields(draft, original) {
  const changed = shotDesignFields.filter((field) => (
    field !== "from_shot" && draft[field] !== original[field]
  ));
  if (draft.continuity === "from_shot" && draft.from_shot !== original.from_shot) {
    changed.push("from_shot");
  }
  return changed;
}

function shotDraftDiffersFromShot(shotId, shot) {
  const draft = shotDrafts.get(shotId);
  if (!draft) return false;
  return shotDraftChangedFields(draft, shotDraftFromShot(shot)).length > 0;
}

function reconcileShotDrafts(project) {
  const oldShots = new Map(
    (Array.isArray(currentProject?.shots) ? currentProject.shots : [])
      .filter((shot) => record(shot)?.id)
      .map((shot) => [shot.id, shot]),
  );
  const newShots = new Map(
    (Array.isArray(project.shots) ? project.shots : [])
      .filter((shot) => record(shot)?.id)
      .map((shot) => [shot.id, shot]),
  );
  for (const [shotId, draft] of [...shotDrafts]) {
    const newShot = newShots.get(shotId);
    const oldShot = oldShots.get(shotId);
    if (!newShot || !oldShot || !shotDraftDiffersFromShot(shotId, oldShot)) {
      if (newShot) shotDrafts.set(shotId, shotDraftFromShot(newShot));
      else shotDrafts.delete(shotId);
      shotSyncWarnings.delete(shotId);
      continue;
    }

    const newOriginal = shotDraftFromShot(newShot);
    const oldOriginal = shotDraftFromShot(oldShot);
    const merged = { ...newOriginal };
    const locallyChanged = new Set(shotDraftChangedFields(draft, oldOriginal));
    for (const field of locallyChanged) merged[field] = draft[field];
    const remainsDirty = shotDraftChangedFields(merged, newOriginal).length > 0;
    if (!remainsDirty) {
      shotDrafts.set(shotId, newOriginal);
      shotSyncWarnings.delete(shotId);
      continue;
    }
    shotDrafts.set(shotId, merged);

    const serverChanged = shotDesignFields.some((field) => oldOriginal[field] !== newOriginal[field]);
    if (serverChanged) {
      shotSyncWarnings.set(
        shotId,
        "服务器或 Agent 已更新此镜头；你的未保存修改已保留。后续保存只提交你修改过的字段；若同名字段也被更新，请先核对，或重新加载以放弃本地修改。",
      );
    } else {
      shotSyncWarnings.delete(shotId);
    }
  }
  for (const shotId of shotSyncWarnings.keys()) {
    if (!shotDrafts.has(shotId)) shotSyncWarnings.delete(shotId);
  }
}

function adoptProject(project, { preserveDirtyDrafts = true } = {}) {
  if (preserveDirtyDrafts) {
    reconcileShotDrafts(project);
  } else {
    shotDrafts.clear();
    shotSyncWarnings.clear();
  }
  currentProject = project;
}

function shotIsDirty(shotId) {
  const shot = shotById(shotId);
  return Boolean(shot && shotDraftDiffersFromShot(shotId, shot));
}

function hasDirtyShots() {
  return Array.isArray(currentProject?.shots)
    && currentProject.shots.some((shot) => record(shot) && shotIsDirty(shot.id));
}

function readShotPagination(shotCount) {
  const params = new URLSearchParams(window.location.search);
  const requestedSize = Number(params.get("per_page") || 3);
  const perPage = [3, 6].includes(requestedSize) ? requestedSize : 3;
  const totalPages = Math.max(1, Math.ceil(shotCount / perPage));
  const requestedPage = Number(params.get("page") || 1);
  const normalizedPage = Number.isFinite(requestedPage) ? Math.floor(requestedPage) : 1;
  const page = Math.min(totalPages, Math.max(1, normalizedPage));
  if (params.get("page") !== String(page) || params.get("per_page") !== String(perPage)) {
    params.set("tab", "shots");
    params.set("page", String(page));
    params.set("per_page", String(perPage));
    const url = new URL(window.location.href);
    url.search = params.toString();
    history.replaceState({ tab: "shots", page, perPage }, "", url);
  }
  return { page, perPage, totalPages };
}

function navigateShotPage(page) {
  const params = new URLSearchParams(window.location.search);
  const perPage = [3, 6].includes(Number(params.get("per_page")))
    ? Number(params.get("per_page"))
    : 3;
  params.set("tab", "shots");
  params.set("page", String(page));
  params.set("per_page", String(perPage));
  const url = new URL(window.location.href);
  url.search = params.toString();
  history.pushState({ tab: "shots", page, perPage }, "", url);
  renderWorkspaceFromUrl();
}

function changeShotPageSize(perPage) {
  const normalized = [3, 6].includes(Number(perPage)) ? Number(perPage) : 3;
  const params = new URLSearchParams(window.location.search);
  params.set("tab", "shots");
  params.set("page", "1");
  params.set("per_page", String(normalized));
  const url = new URL(window.location.href);
  url.search = params.toString();
  history.pushState({ tab: "shots", page: 1, perPage: normalized }, "", url);
  renderWorkspaceFromUrl();
}

function appendShotField(form, shot, draft, controls, name, label, control, eventName = "input") {
  const wrapper = makeElement("div", `field shot-field shot-field--${name.replaceAll("_", "-")}`);
  const fieldLabel = makeElement("label", "", label);
  control.id = `shot-${shot.id}-${name}`;
  control.name = name;
  control.value = draft[name];
  fieldLabel.htmlFor = control.id;
  control.addEventListener(eventName, () => {
    const currentDraft = getShotDraft(shot);
    currentDraft[name] = control.value;
    updateShotControls();
  });
  wrapper.append(fieldLabel, control);
  form.append(wrapper);
  controls[name] = control;
}

function makeTextArea(rows) {
  const input = makeElement("textarea", "text-input shot-textarea");
  input.rows = rows;
  return input;
}

function renderShotCard(shot) {
  const draft = getShotDraft(shot);
  const form = makeElement("form", "shot-card");
  form.id = `shot-card-${shot.id}`;
  form.setAttribute("aria-labelledby", `shot-title-${shot.id}`);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void saveShot(shot.id);
  });

  const heading = makeElement("div", "shot-card-heading");
  const title = makeElement("h3", "", shot.id);
  title.id = `shot-title-${shot.id}`;
  const badges = makeElement("div", "shot-badges");
  badges.append(makeElement("span", `status-badge ${statusTone(shot.status)}`, asText(shot.status, "needs_plan")));
  if (shot.plan_stale) {
    badges.append(makeElement("span", "status-badge is-warning", "提示词已过期"));
  }
  if (shot.stale) {
    badges.append(makeElement("span", "status-badge is-warning", "结果已过期"));
  }
  heading.append(title, badges);
  form.append(heading);

  const plan = record(currentProject.scene_plan);
  const scene = plan && Array.isArray(plan.scenes) ? record(plan.scenes[Number(shot.scene_index)]) : null;
  const characterList = plan && Array.isArray(plan.characters) ? plan.characters : [];
  const names = (Array.isArray(shot.characters) ? shot.characters : []).map((id) => {
    const character = characterList.find((value) => record(value)?.id === id);
    return character ? `${asText(character.name, id)} (${id})` : id;
  });
  const metadata = makeElement(
    "p",
    "shot-meta",
    `场景 ${Number(shot.scene_index) + 1}：${scene ? asText(scene.heading, "未命名场景") : "未知场景"} · 角色：${names.join("、") || "无"}`,
  );
  form.append(metadata);
  const syncWarning = shotSyncWarnings.get(shot.id);
  if (syncWarning) {
    const warning = makeElement("p", "inline-warning shot-sync-warning", syncWarning);
    warning.setAttribute("role", "alert");
    form.append(warning);
  }

  const controls = {};
  const beat = makeElement("input", "text-input");
  beat.type = "text";
  beat.maxLength = 1000;
  appendShotField(form, shot, draft, controls, "beat", "节拍", beat);

  const characters = makeElement("input", "text-input");
  characters.type = "text";
  characters.setAttribute("aria-describedby", `shot-${shot.id}-characters-hint`);
  appendShotField(form, shot, draft, controls, "characters", "角色 ID（逗号分隔）", characters);
  const characterHint = makeElement(
    "p",
    "field-hint",
    `可用角色：${characterList.map((value) => `${asText(record(value)?.name, "角色")}=${asText(record(value)?.id, "")}`).join("；") || "无"}`,
  );
  characterHint.id = `shot-${shot.id}-characters-hint`;
  form.append(characterHint);

  const duration = makeElement("input", "text-input");
  duration.type = "number";
  duration.min = "1";
  duration.step = "1";
  duration.inputMode = "numeric";
  appendShotField(form, shot, draft, controls, "duration", "时长（秒）", duration);
  appendShotField(form, shot, draft, controls, "dialogue", "对白（每行一条）", makeTextArea(3));
  appendShotField(form, shot, draft, controls, "screen_text", "屏幕文字（每行一条）", makeTextArea(3));
  appendShotField(form, shot, draft, controls, "shot_design", "镜头设计", makeTextArea(5));
  appendShotField(form, shot, draft, controls, "prompt_brief", "提示词简述", makeTextArea(4));

  const continuity = makeElement("select", "text-input shot-select");
  for (const [value, label] of [
    ["hard_cut", "硬切（hard_cut）"],
    ["continue_previous", "承接上一镜（continue_previous）"],
    ["from_shot", "指定镜头（from_shot）"],
  ]) {
    const option = makeElement("option", "", label);
    option.value = value;
    continuity.append(option);
  }
  appendShotField(form, shot, draft, controls, "continuity", "连续性", continuity, "change");

  const fromShot = makeElement("select", "text-input shot-select");
  const none = makeElement("option", "", "无");
  none.value = "";
  fromShot.append(none);
  const shots = Array.isArray(currentProject.shots) ? currentProject.shots : [];
  const shotIndex = shots.findIndex((value) => record(value)?.id === shot.id);
  shots.slice(0, Math.max(0, shotIndex)).forEach((value) => {
    const earlier = record(value);
    if (!earlier) return;
    const option = makeElement("option", "", earlier.id);
    option.value = earlier.id;
    fromShot.append(option);
  });
  appendShotField(form, shot, draft, controls, "from_shot", "首帧来源镜头（from_shot）", fromShot, "change");

  const actions = makeElement("div", "form-actions shot-actions");
  const save = makeButton("保存镜头", "button button--primary", () => { void saveShot(shot.id); });
  save.id = `save-shot-${shot.id}`;
  const planButton = makeButton("生成提示词", "button", () => { void startPlanShot(shot.id); });
  planButton.id = `plan-shot-${shot.id}`;
  actions.append(save, planButton);
  form.append(
    actions,
    makeElement("p", "field-hint", "保存使用当前项目修订版本。生成提示词只启动 plan_shot 规划任务，不会生成视频。"),
  );
  shotForms.set(shot.id, { controls, save, plan: planButton });
  return form;
}

function renderShotsTab(panel) {
  shotForms.clear();
  const shots = Array.isArray(currentProject.shots)
    ? currentProject.shots.filter((shot) => record(shot)?.id)
    : [];
  const { page, perPage, totalPages } = readShotPagination(shots.length);
  const container = makeElement("div", "shots-stage");
  const heading = makeElement("div", "shots-heading");
  const headingText = makeElement("div");
  headingText.append(
    makeElement("h3", "", "镜头设计"),
    makeElement("p", "panel-description", "逐镜检查场景、角色与设计字段。所有保存和 Agent 修改都需要明确确认。"),
  );
  const sizeLabel = makeElement("label", "page-size-label", "每页镜头数");
  sizeLabel.htmlFor = "shot-page-size";
  const pageSize = makeElement("select", "text-input shot-page-size");
  pageSize.id = "shot-page-size";
  for (const size of [3, 6]) {
    const option = makeElement("option", "", String(size));
    option.value = String(size);
    pageSize.append(option);
  }
  pageSize.value = String(perPage);
  pageSize.addEventListener("change", () => changeShotPageSize(pageSize.value));
  heading.append(headingText, sizeLabel, pageSize);
  container.append(heading);

  const metadata = makeElement("details", "shot-metadata");
  metadata.open = true;
  metadata.append(makeElement("summary", "", "场景与角色元数据"));
  const sceneSummary = makeElement("div");
  sceneSummary.id = "shots-scene-summary";
  const characterSummary = makeElement("div");
  characterSummary.id = "shots-character-summary";
  metadata.append(sceneSummary, characterSummary);
  container.append(metadata);

  const start = (page - 1) * perPage;
  const visibleShots = shots.slice(start, start + perPage);
  const grid = makeElement("div", "shot-grid");
  grid.id = "shot-grid";
  visibleShots.forEach((shot) => grid.append(renderShotCard(shot)));
  if (visibleShots.length === 0) {
    grid.append(makeState("暂无镜头", "请先在剧本页保存剧本并点击“生成分镜”。", "empty"));
  }
  container.append(grid);

  const pagination = makeElement("nav", "shots-pagination");
  pagination.id = "shots-pagination";
  pagination.setAttribute("aria-label", "镜头分页");
  const previous = makeButton("上一页", "button", () => navigateShotPage(page - 1));
  previous.id = "shots-previous";
  previous.disabled = page <= 1;
  const next = makeButton("下一页", "button", () => navigateShotPage(page + 1));
  next.id = "shots-next";
  next.disabled = page >= totalPages;
  pagination.append(previous);
  for (let number = 1; number <= totalPages; number += 1) {
    const pageButton = makeButton(String(number), "button shot-page-number", () => navigateShotPage(number));
    pageButton.setAttribute("aria-label", `第 ${number} 页`);
    if (number === page) pageButton.setAttribute("aria-current", "page");
    pagination.append(pageButton);
  }
  pagination.append(next, makeElement("p", "pagination-status", `第 ${page} / ${totalPages} 页 · 共 ${shots.length} 个镜头`));
  container.append(pagination);
  panel.replaceChildren(container);
  renderSceneSummary(sceneSummary, record(currentProject.scene_plan));
  renderCharacterSummary(characterSummary, record(currentProject.scene_plan));
  updateShotControls();
}

function updateShotControls() {
  const disabled = isJobActive() || isWorkspaceBusy();
  for (const [shotId, form] of shotForms) {
    const draft = shotDrafts.get(shotId);
    for (const [field, control] of Object.entries(form.controls)) {
      control.disabled = disabled || (field === "from_shot" && draft?.continuity !== "from_shot");
    }
    const dirty = shotIsDirty(shotId);
    form.save.disabled = disabled || !dirty;
    form.plan.disabled = disabled || dirty || scriptDirty;
    form.plan.title = dirty
      ? "请先保存此镜头，再生成提示词。"
      : (scriptDirty ? "请先保存剧本，再生成提示词。" : "启动 plan_shot 任务；不会生成视频。");
  }
  const pageSize = document.getElementById("shot-page-size");
  if (pageSize) pageSize.disabled = disabled;
}

function parseShotDesign(draft, original) {
  const duration = Number(draft.duration);
  if (draft.duration !== original.duration && (!Number.isInteger(duration) || duration <= 0)) {
    throw new Error("镜头时长必须是大于 0 的整数秒数。");
  }
  if (draft.continuity === "from_shot" && !draft.from_shot
      && (draft.continuity !== original.continuity || draft.from_shot !== original.from_shot)) {
    throw new Error("连续性为 from_shot 时，请选择首帧来源镜头。");
  }
  const uniqueCharacters = [...new Set(
    draft.characters.split(/[,，\n]/).map((value) => value.trim()).filter(Boolean),
  )];
  const lines = (value) => value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const parsed = {
    beat: draft.beat,
    characters: uniqueCharacters,
    duration,
    dialogue: lines(draft.dialogue),
    screen_text: lines(draft.screen_text),
    shot_design: draft.shot_design,
    prompt_brief: draft.prompt_brief,
    continuity: draft.continuity,
    from_shot: draft.continuity === "from_shot" ? draft.from_shot : null,
  };
  const changes = {};
  for (const field of shotDesignFields) {
    if (field === "from_shot") continue;
    if (draft[field] !== original[field]) changes[field] = parsed[field];
  }
  if (draft.continuity !== original.continuity
      || (draft.continuity === "from_shot" && draft.from_shot !== original.from_shot)) {
    changes.from_shot = parsed.from_shot;
  }
  return changes;
}

async function saveShot(shotId) {
  if (!currentProject || !shotById(shotId) || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (!shotIsDirty(shotId)) {
    setFormStatus(status, `镜头 ${shotId} 没有待保存修改。`);
    updateShotControls();
    return;
  }
  let shotChanges;
  try {
    shotChanges = parseShotDesign(
      getShotDraft(shotById(shotId)),
      shotDraftFromShot(shotById(shotId)),
    );
  } catch (error) {
    setFormStatus(status, error instanceof Error ? error.message : "镜头字段无效。", "error");
    return;
  }

  const projectId = currentProjectId;
  savingShotId = shotId;
  setFormStatus(status, `正在保存镜头 ${shotId}…`);
  updateEditorControls();
  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      body: JSON.stringify({
        base_revision: currentProject.revision,
        changes: { shots: { [shotId]: shotChanges } },
      }),
    });
    if (projectId !== currentProjectId) return;
    adoptProject(projectFromPayload(payload));
    shotDrafts.delete(shotId);
    shotSyncWarnings.delete(shotId);
    renderWorkspaceFromUrl();
    setFormStatus(
      document.getElementById("script-status"),
      `镜头 ${shotId} 已保存 · 修订 r${currentProject.revision}`,
      "success",
    );
    announce(`镜头 ${shotId} 已保存。`);
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    savingShotId = "";
    updateEditorControls();
  }
}

async function startPlanShot(shotId) {
  if (!currentProject || !shotById(shotId) || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (shotIsDirty(shotId) || scriptDirty) {
    setFormStatus(status, "请先保存剧本和此镜头的修改，再生成提示词。", "error");
    return;
  }

  const projectId = currentProjectId;
  planningShotId = shotId;
  setFormStatus(status, `正在提交镜头 ${shotId} 的提示词规划任务…`);
  updateEditorControls();
  try {
    const payload = await apiRequest(
      `/api/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}/plan`,
      { method: "POST" },
    );
    if (projectId !== currentProjectId) return;
    const body = record(payload);
    const job = body ? record(body.job) : null;
    if (!job || typeof job.id !== "string" || !job.id) {
      throw new Error("镜头提示词任务接口返回格式不正确。");
    }
    currentProject.active_job = job;
    updateWorkspaceHeader();
    setFormStatus(
      document.getElementById("script-status"),
      `镜头 ${shotId} 的提示词规划任务已提交；不会自动生成视频。`,
      "success",
    );
    announce("镜头提示词规划任务已提交。每 2 秒刷新一次状态。");
    startJobPolling();
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    planningShotId = "";
    updateEditorControls();
  }
}

function showProjectError(error, statusElement) {
  const message = error instanceof Error ? error.message : "未知错误";
  setFormStatus(statusElement, `操作失败：${message}`, "error");
  if (error?.status === 409 && statusElement) {
    const reload = makeButton("重新加载", "button conflict-reload", () => {
      scriptDirty = false;
      shotDrafts.clear();
      shotSyncWarnings.clear();
      pendingChat = null;
      renderChatProposal();
      void refreshProject(true);
    });
    reload.setAttribute("aria-label", "放弃本地修改并重新加载项目");
    statusElement.append(document.createTextNode(" 可重新加载服务器版本（将放弃未保存修改）。"), reload);
  }
}

async function saveScript() {
  if (!currentProject || isWorkspaceBusy() || isJobActive() || !scriptDirty) return;
  const titleInput = document.getElementById("project-title");
  const scriptInput = document.getElementById("project-script");
  const status = document.getElementById("script-status");
  const title = titleInput ? titleInput.value : draftTitle;
  const script = scriptInput ? scriptInput.value : draftScript;
  const changes = {};
  if (title !== asText(currentProject.title, "")) changes.title = title;
  if (script !== asText(currentProject.script, "")) changes.script = script;
  if (Object.keys(changes).length === 0) {
    scriptDirty = false;
    updateEditorControls();
    return;
  }

  saving = true;
  setFormStatus(status, "正在保存剧本…");
  updateEditorControls();
  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}`, {
      method: "PATCH",
      body: JSON.stringify({
        base_revision: currentProject.revision,
        changes,
      }),
    });
    adoptProject(projectFromPayload(payload));
    draftTitle = asText(currentProject.title, "");
    draftScript = asText(currentProject.script, "");
    scriptDirty = false;
    const currentTitleInput = document.getElementById("project-title");
    const currentScriptInput = document.getElementById("project-script");
    if (currentTitleInput) currentTitleInput.value = draftTitle;
    if (currentScriptInput) currentScriptInput.value = draftScript;
    updateWorkspaceHeader();
    renderScriptWarnings();
    renderPlanSummaries();
    setFormStatus(
      document.getElementById("script-status"),
      `已保存 · 修订 r${currentProject.revision}`,
      "success",
    );
    announce("剧本修改已保存。");
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    saving = false;
    updateEditorControls();
  }
}

async function startPlanScene() {
  if (!currentProject || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  const scriptInput = document.getElementById("project-script");
  const script = scriptInput ? scriptInput.value : draftScript;
  if (scriptDirty) {
    setFormStatus(status, "请先保存剧本，再生成分镜。", "error");
    return;
  }
  if (!script.trim()) {
    setFormStatus(status, "请输入并保存非空剧本。", "error");
    if (scriptInput) scriptInput.focus();
    return;
  }

  const shots = Array.isArray(currentProject.shots) ? currentProject.shots : [];
  const hasExistingPlan = Boolean(record(currentProject.scene_plan) || shots.length > 0);
  const replace = hasExistingPlan;
  if (hasExistingPlan) {
    const confirmed = window.confirm(
      "替换现有分镜？当前项目、镜头和已有生成结果将先归档，再由已保存剧本生成新分镜。此操作不会自动生成或接受视频。",
    );
    if (!confirmed) return;
  }

  planning = true;
  setFormStatus(status, replace ? "正在提交替换分镜任务…" : "正在提交分镜任务…");
  updateEditorControls();
  try {
    const payload = await apiRequest(
      `/api/projects/${encodeURIComponent(currentProjectId)}/plan-scene`,
      {
        method: "POST",
        body: JSON.stringify({ replace }),
      },
    );
    const body = record(payload);
    const job = body ? record(body.job) : null;
    if (!job || typeof job.id !== "string" || !job.id) {
      throw new Error("分镜任务接口返回格式不正确。");
    }
    currentProject.active_job = job;
    updateWorkspaceHeader();
    setFormStatus(
      document.getElementById("script-status"),
      "分镜任务已提交；请等待任务完成，不要重复提交。",
      "success",
    );
    announce("分镜任务已提交。每 2 秒刷新一次状态。");
    startJobPolling();
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    planning = false;
    updateEditorControls();
  }
}

async function loadProject({ preserveEditor = false, fromPoll = false } = {}) {
  const projectId = currentProjectId;
  const generation = ++detailRequestGeneration;
  const refresh = document.getElementById("workspace-refresh");
  if (refresh && !fromPoll) refresh.disabled = true;

  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, {
      headers: { Accept: "application/json" },
    });
    if (generation !== detailRequestGeneration || projectId !== currentProjectId) return null;
    const project = projectFromPayload(payload);
    adoptProject(project, { preserveDirtyDrafts: preserveEditor });
    if (!preserveEditor) {
      setFormStatus(document.getElementById("script-status"), "");
      setFormStatus(document.getElementById("chat-status"), "");
      scriptDirty = false;
      draftTitle = asText(project.title, "");
      draftScript = asText(project.script, "");
      renderWorkspaceFromUrl();
    } else {
      if (!scriptDirty) {
        draftTitle = asText(project.title, "");
        draftScript = asText(project.script, "");
        const titleInput = document.getElementById("project-title");
        const scriptInput = document.getElementById("project-script");
        if (titleInput) titleInput.value = draftTitle;
        if (scriptInput) scriptInput.value = draftScript;
      }
      if (activeTab === "shots") renderShotsTab(tabPanels.get("shots"));
      updateWorkspaceHeader();
      renderScriptWarnings();
      renderPlanSummaries();
      updateEditorControls();
    }
    renderChatMessages();
    renderChatProposal();
    return project;
  } catch (error) {
    if (generation !== detailRequestGeneration || fromPoll) throw error;
    const panel = tabPanels.get(activeTab);
    if (panel) {
      const state = makeState(
        "项目加载失败",
        `${error instanceof Error ? error.message : "未知错误"} 请检查项目 ID 或重新加载。`,
        "error",
      );
      state.append(makeButton("重新加载", "button", () => { void refreshProject(true); }));
      panel.replaceChildren(state);
    }
    return null;
  } finally {
    if (refresh && generation === detailRequestGeneration) {
      refresh.disabled = isWorkspaceBusy();
    }
  }
}

async function refreshProject(force) {
  if (!currentProjectId || isWorkspaceBusy()) return;
  if (!force && (scriptDirty || hasDirtyShots())
      && !window.confirm("放弃未保存的剧本和镜头修改并重新加载项目？")) return;
  if (force) pendingChat = null;
  stopJobPolling();
  const project = await loadProject({ preserveEditor: false });
  if (project && isJobActive()) startJobPolling();
}

async function openWorkspace(projectId) {
  stopJobPolling();
  listRequestGeneration += 1;
  currentProject = null;
  currentProjectId = projectId;
  activeTab = "script";
  scriptDirty = false;
  saving = false;
  planning = false;
  savingShotId = "";
  planningShotId = "";
  chatSending = false;
  chatApplying = false;
  pendingChat = null;
  shotDrafts.clear();
  shotSyncWarnings.clear();
  shotForms.clear();
  renderWorkspaceShell(projectId);
  const project = await loadProject();
  if (project && isJobActive()) startJobPolling();
}

window.addEventListener("popstate", () => {
  if (currentProjectId && projectIdFromPath(window.location.pathname) === currentProjectId) {
    renderWorkspaceFromUrl();
  }
});

const initialProjectId = projectIdFromPath(window.location.pathname);
if (initialProjectId) {
  void openWorkspace(initialProjectId);
} else {
  renderProjectList();
}
