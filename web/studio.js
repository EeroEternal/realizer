"use strict";

const app = document.getElementById("app");
const announcer = document.getElementById("studio-announcer");
const studioTabs = [
  { id: "script", label: "剧本" },
  { id: "cast", label: "演员与参考" },
  { id: "shots", label: "镜头设计" },
  { id: "production", label: "视频制作" },
  { id: "sound", label: "声音与配音" },
  { id: "master", label: "剪辑与成片" },
];
const tabButtons = new Map();
const tabPanels = new Map();
const shotForms = new Map();
const shotDrafts = new Map();
const shotSyncWarnings = new Map();
const productionForms = new Map();
const productionDrafts = new Map();
const productionSyncWarnings = new Map();
const productionFields = ["prompt", "storyboard_prompt"];
const defaultReviewScoreMinimum = 60;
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
let savingProductionShotId = "";
let generatingShotId = "";
let acceptingAttemptKey = "";
let mixing = false;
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
  if (typeof value !== "string") return null;
  if (document.documentElement && document.documentElement.dataset && document.documentElement.dataset.cloud === "h3") {
    if (value.startsWith("blob:") || value.startsWith("data:image/") || value.startsWith("/api/showcase/media/")) return value;
    if (value.startsWith("https://")) {
      try {
        const parsed = new URL(value);
        const host = parsed.hostname;
        if (["minimax.io", "minimax.cn", "minimaxi.com", "hailuoai.video", "myqcloud.com"].some((d) => host === d || host.endsWith("." + d))) {
          return parsed.href;
        }
      } catch (_error) {
        return null;
      }
    }
  }
  if (!value.startsWith("/api/projects/")) return null;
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
  card.href = `/studio/${encodeURIComponent(id)}?tab=${status === "complete" ? "master" : "script"}`;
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
  body.append(heading, stats, makeElement("span", "project-open", status === "complete" ? "观看成片 →" : "打开工作区 →"));
  card.append(media, body);
  if (item.showcase) {
    const seconds = Number(item.duration_s);
    stats.replaceChildren(makeStat("来源", "公开展映"));
    if (seconds > 0) stats.append(makeStat("时长", Math.round(seconds) + " 秒"));
    return card;
  }
  const shell = makeElement("div", "project-card-shell");
  const remove = makeButton("删除", "button button--danger project-delete", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void deleteProject(id, title);
  });
  remove.setAttribute("aria-label", `删除项目 ${title}`);
  shell.append(card, remove);
  return shell;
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
  productionDrafts.clear();
  productionSyncWarnings.clear();
  productionForms.clear();
  pendingChat = null;
  document.title = "Realizer · Studio";

  const section = makeElement("section", "studio-list");
  const heading = makeElement("header", "page-heading");
  const headingText = makeElement("div");
  headingText.append(
    makeElement("p", "eyebrow", "AGENT FILM PROJECTS"),
    makeElement("h2", "", "项目"),
    makeElement("p", "page-description", "从剧本开始，逐步完成分镜、镜头制作与成片。"),
  );
  function projectDialog(id, panel, initialFocus) {
    const dialog = makeElement("dialog", "project-dialog");
    dialog.id = id;
    panel.firstChild.id = id + "-title";
    dialog.setAttribute("aria-labelledby", panel.firstChild.id);
    const close = makeButton("关闭 ×", "button project-dialog-close", () => dialog.close());
    dialog.append(panel, close);
    section.append(dialog);
    const trigger = makeButton(panel.firstChild.textContent, "button", () => {
      dialog.showModal();
      dialog.scrollTop = 0;
      if (!initialFocus.disabled) initialFocus.focus();
    });
    trigger.setAttribute("aria-haspopup", "dialog");
    trigger.setAttribute("aria-controls", id);
    return trigger;
  }

  const refresh = makeButton("刷新", "button", () => { void loadProjects(); });
  refresh.id = "project-list-refresh";
  const actions = makeElement("div", "project-actions");
  heading.append(headingText, actions);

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
    makeElement("p", "panel-description", "提交剧本后，你可以逐步确认分镜、视频和成片。"),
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

  const importPanel = makeElement("div", "new-project-panel import-panel");
  importPanel.append(
    makeElement("h2", "", "导入已有 Task"),
    makeElement(
      "p",
      "panel-description",
      "复制任务的剧本、分镜、生成结果和评审记录，创建可编辑的项目。原任务保持不变。",
    ),
  );
  const importField = makeElement("div", "field");
  const importLabel = makeElement("label", "", "选择 Task");
  importLabel.htmlFor = "import-task-select";
  const importSelect = makeElement("select", "text-input");
  importSelect.id = "import-task-select";
  importSelect.disabled = true;
  const importButton = makeElement("button", "button button--primary", "导入为 Studio 项目");
  importButton.type = "button";
  importButton.id = "import-task-submit";
  importButton.disabled = true;
  const importStatus = makeElement("p", "form-status");
  importStatus.id = "import-task-status";
  importStatus.setAttribute("role", "status");
  importStatus.setAttribute("aria-live", "polite");
  importField.append(importLabel, importSelect);
  importPanel.append(importField, importButton, importStatus);
  importButton.addEventListener("click", importTaskFromExisting);

  const importJump = projectDialog("import-dialog", importPanel, importSelect);
  importJump.id = "import-task-jump";
  const newProject = projectDialog("create-dialog", form, titleInput);
  newProject.classList.add("button--primary");
  actions.append(refresh, importJump, newProject);
  section.append(heading, projectsSection);
  app.replaceChildren(section);
  void loadProjects();
  void loadImportCandidates();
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
      state.append(makeState("暂无项目", "点击“新建项目”，输入第一份剧本。", "empty"));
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

async function loadImportCandidates() {
  const select = document.getElementById("import-task-select");
  const submit = document.getElementById("import-task-submit");
  const status = document.getElementById("import-task-status");
  if (!select || !submit || !status) return;
  try {
    const response = await fetch("/api/film-tasks", {
      headers: { Accept: "application/json" },
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      const body = record(payload);
      throw new Error(asText(body?.detail, `HTTP ${response.status}`));
    }
    const tasks = Array.isArray(record(payload)?.tasks) ? record(payload).tasks : [];
    select.replaceChildren();
    if (tasks.length === 0) {
      const option = makeElement("option", "", "暂无可导入的 Task");
      option.value = "";
      select.append(option);
      select.disabled = true;
      submit.disabled = true;
      return;
    }
    for (const task of tasks) {
      const id = asText(task?.id, "");
      if (!id) continue;
      const option = makeElement("option", "", `${asText(task?.title, id)} · ${id} · ${asText(task?.status, "unknown")}`);
      option.value = id;
      select.append(option);
    }
    select.disabled = false;
    submit.disabled = false;
  } catch (error) {
    const message = error instanceof Error ? error.message : "未知错误";
    setFormStatus(status, `无法读取已有 Task：${message}`, "error");
  }
}

async function importTaskFromExisting() {
  const select = document.getElementById("import-task-select");
  const submit = document.getElementById("import-task-submit");
  const status = document.getElementById("import-task-status");
  if (!select || !submit || !status) return;
  const taskId = select.value;
  if (!taskId) {
    setFormStatus(status, "请先选择一个已有 Task。", "error");
    return;
  }
  submit.disabled = true;
  select.disabled = true;
  setFormStatus(status, "正在导入 Task…");
  try {
    const payload = await apiRequest("/api/projects/import", {
      method: "POST",
      body: JSON.stringify({ task_id: taskId }),
    });
    const project = projectFromPayload(payload);
    announce(`已从 Task ${taskId} 导入项目 ${asText(project.title, project.id)}。`);
    window.location.assign(`/studio/${encodeURIComponent(project.id)}?tab=script`);
  } catch (error) {
    const message = error instanceof Error ? error.message : "未知错误";
    setFormStatus(status, `导入失败：${message}`, "error");
    submit.disabled = false;
    select.disabled = false;
  }
}

async function deleteProject(projectId, title) {
  if (!projectId) return;
  if (!window.confirm(`删除项目“${title || projectId}”？会删除项目文件和所有生成媒体，无法恢复。`)) return;
  try {
    await apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, { method: "DELETE" });
    announce(`项目 ${title || projectId} 已删除。`);
    if (currentProjectId === projectId) {
      window.location.assign("/studio");
    } else {
      await loadProjects();
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : "未知错误";
    const state = document.getElementById("project-list-state");
    if (state) state.replaceChildren(makeState("删除失败", `${message} 请刷新后重试。`, "error"));
    else window.alert(`删除失败：${message}`);
  }
}

async function cancelActiveJob() {
  if (!currentProjectId) return;
  const button = document.getElementById("job-cancel");
  if (button) button.disabled = true;
  try {
    await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}/cancel`, { method: "POST" });
    announce("已请求取消当前任务。");
    await loadProject({ preserveEditor: true, fromPoll: true });
  } catch (error) {
    const message = error instanceof Error ? error.message : "未知错误";
    const container = document.getElementById("job-status");
    if (container) {
      container.className = "job-status is-error";
      container.replaceChildren(makeElement("p", "", `取消任务失败：${message}`));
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
    || Boolean(savingProductionShotId) || Boolean(generatingShotId)
    || Boolean(acceptingAttemptKey) || mixing || chatSending || chatApplying;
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
  const remove = makeButton("删除项目", "button button--danger", () => {
    void deleteProject(currentProjectId, asText(currentProject?.title, currentProjectId));
  });
  remove.id = "workspace-delete";
  actions.append(save, refresh, remove);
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
  main.append(panels);

  const agent = makeElement("aside", "agent-panel");
  renderAgentPanel(agent);
  layout.append(main, agent);
  const playback = makeElement("div", "workspace-playback");
  playback.id = "workspace-playback";
  section.append(back, header, tabs, playback, jobStatus, actionStatus, layout);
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
  if (activeTab === "master" && tab !== "master") {
    document.getElementById("master-player")?.pause();
    document.getElementById("workspace-playback").replaceChildren();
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
  } else if (activeTab === "cast") {
    renderCastTab(panel);
  } else if (activeTab === "shots") {
    renderShotsTab(panel);
  } else if (activeTab === "production") {
    renderProductionTab(panel);
  } else if (activeTab === "sound") {
    renderSoundTab(panel);
  } else if (activeTab === "master") {
    renderMasterTab(panel);
  } else {
    renderPlaceholder(panel, activeTab);
  }
  updateWorkspaceHeader();
}

function renderPlaceholder(panel, tab) {
  const content = {
    shots: ["镜头设计", "分镜生成后，这里将提供镜头卡片、分页与手动编辑。该阶段将在后续任务中开放。"],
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
    lines.push(`${jobKindLabel(activeJob.kind)}：${jobStateLabel(activeJob.status)}。每 2 秒刷新项目状态；编辑、生成、接受与重拍暂时不可用。`);
  } else if (lastJob) {
    lines.push(`最近任务 · ${jobKindLabel(lastJob.kind)}：${jobStateLabel(lastJob.status)}。`);
    if (lastJob.status === "failed") {
      container.classList.add("is-error");
      lines.push(`错误：${asText(lastJob.error, "任务未记录错误详情。")}`);
    }
  } else {
    lines.push("项目任务：尚未运行。");
  }
  lines.push("H3：只有你点击“生成视频”或“重拍”才会启动生成；请单独准备 H3 服务。Agent 评审后仍需手动接受，不会自动接受或重拍。");
  container.replaceChildren(...lines.map((line) => makeElement("p", line.startsWith("H3：") ? "h3-note" : "", line)));
  if (isJobActive()) {
    const cancel = makeButton("取消任务", "button button--danger job-cancel", () => { void cancelActiveJob(); });
    cancel.id = "job-cancel";
    container.append(cancel);
  }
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
  updateProductionControls();
  updateMasterControls();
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

function productionDraftFromShot(shot) {
  const plan = record(shot.plan);
  return {
    prompt: asText(plan?.prompt, ""),
    storyboard_prompt: asText(shot.storyboard_prompt, ""),
  };
}

function getProductionDraft(shot) {
  if (!productionDrafts.has(shot.id)) {
    productionDrafts.set(shot.id, productionDraftFromShot(shot));
  }
  return productionDrafts.get(shot.id);
}

function productionDraftChangedFields(draft, original) {
  return productionFields.filter((field) => draft[field] !== original[field]);
}

function productionShotIsDirty(shotId) {
  const shot = shotById(shotId);
  const draft = productionDrafts.get(shotId);
  if (!shot || !draft) return false;
  return productionDraftChangedFields(draft, productionDraftFromShot(shot)).length > 0;
}

function hasDirtyProduction() {
  return Array.isArray(currentProject?.shots)
    && currentProject.shots.some((shot) => record(shot) && productionShotIsDirty(shot.id));
}

function reconcileProductionDrafts(project) {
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
  for (const [shotId, draft] of [...productionDrafts]) {
    const newShot = newShots.get(shotId);
    const oldShot = oldShots.get(shotId);
    const oldOriginal = oldShot ? productionDraftFromShot(oldShot) : null;
    if (!newShot || !oldOriginal
        || productionDraftChangedFields(draft, oldOriginal).length === 0) {
      if (newShot) productionDrafts.set(shotId, productionDraftFromShot(newShot));
      else productionDrafts.delete(shotId);
      productionSyncWarnings.delete(shotId);
      continue;
    }

    const newOriginal = productionDraftFromShot(newShot);
    const merged = { ...newOriginal };
    for (const field of productionDraftChangedFields(draft, oldOriginal)) {
      merged[field] = draft[field];
    }
    if (productionDraftChangedFields(merged, newOriginal).length === 0) {
      productionDrafts.set(shotId, newOriginal);
      productionSyncWarnings.delete(shotId);
      continue;
    }
    productionDrafts.set(shotId, merged);
    const serverChanged = productionFields.some((field) => oldOriginal[field] !== newOriginal[field]);
    if (serverChanged) {
      productionSyncWarnings.set(
        shotId,
        "服务器或 Agent 已更新此镜头的制作提示词；你的未保存修改已保留。后续保存只提交你修改过的字段；若同名字段也被更新，请先核对，或重新加载以放弃本地修改。",
      );
    } else {
      productionSyncWarnings.delete(shotId);
    }
  }
  for (const shotId of productionSyncWarnings.keys()) {
    if (!productionDrafts.has(shotId)) productionSyncWarnings.delete(shotId);
  }
}

function adoptProject(project, { preserveDirtyDrafts = true } = {}) {
  if (preserveDirtyDrafts) {
    reconcileShotDrafts(project);
    reconcileProductionDrafts(project);
  } else {
    shotDrafts.clear();
    shotSyncWarnings.clear();
    productionDrafts.clear();
    productionSyncWarnings.clear();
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
    const productionDirty = productionShotIsDirty(shotId);
    form.save.disabled = disabled || !dirty;
    form.plan.disabled = disabled || dirty || productionDirty || scriptDirty;
    form.plan.title = dirty || productionDirty
      ? "请先保存此镜头和制作提示词，再生成提示词。"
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
  if (shotIsDirty(shotId) || productionShotIsDirty(shotId) || scriptDirty) {
    setFormStatus(status, "请先保存剧本、此镜头和制作提示词的修改，再生成提示词。", "error");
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

function firstFrameDependents(shotId) {
  const shots = Array.isArray(currentProject?.shots) ? currentProject.shots : [];
  const dependents = [];
  const seen = new Set([shotId]);
  const queue = [shotId];
  while (queue.length > 0) {
    const sourceId = queue.shift();
    for (const shot of shots) {
      const id = record(shot)?.id;
      const plan = record(shot)?.plan;
      if (!id || seen.has(id) || record(plan)?.first_frame_source !== sourceId) continue;
      seen.add(id);
      dependents.push(id);
      queue.push(id);
    }
  }
  return dependents;
}

function renderFirstFrameDependencies(shot) {
  const container = makeElement("div", "first-frame-dependencies");
  container.append(makeElement("h4", "", "首帧与连续性"));
  const plan = record(shot.plan);
  if (!plan) {
    container.append(makeElement(
      "p",
      "field-hint",
      "尚未生成提示词；首帧来源与连续性将在 plan_shot 规划后确定。",
    ));
    return container;
  }

  const effective = asText(plan.effective_continuity, asText(shot.continuity, "hard_cut"));
  const sourceId = asText(plan.first_frame_source, "");
  const sourceAttempt = Number(plan.first_frame_attempt);
  if (shot.continuity_warning) {
    container.append(makeElement("p", "inline-warning first-frame-warning", shot.continuity_warning));
  }
  if (sourceId) {
    const source = shotById(sourceId);
    const acceptedSource = source && source.status === "accepted"
      && Number(source.selected_attempt) === sourceAttempt
      && (Array.isArray(source.attempts) ? source.attempts : []).some((attempt) => (
        Number(record(attempt)?.attempt) === sourceAttempt && record(attempt)?.accepted === true
      ));
    const dependency = acceptedSource
      ? `首帧来源：${sourceId} 第 ${sourceAttempt} 次已接受版本。更换上游接受版本会使本镜头过期并需重新规划。`
      : `首帧依赖已变化：本镜头规划使用 ${sourceId} 第 ${sourceAttempt || "未知"} 次已接受版本，但当前来源不匹配。请重新生成提示词；不要直接生成视频。`;
    container.append(makeElement(
      "p",
      acceptedSource ? "field-hint first-frame-info" : "inline-warning first-frame-warning",
      dependency,
    ));
  } else if (effective === "hard_cut") {
    container.append(makeElement("p", "field-hint", "首帧：硬切，不依赖其他镜头的已接受版本。"));
  } else {
    container.append(makeElement(
      "p",
      "inline-warning first-frame-warning",
      `连续性为 ${effective}，但未记录可用的已接受首帧来源。请重新生成提示词并先接受来源镜头。`,
    ));
  }
  if (shot.plan_stale) {
    container.append(makeElement(
      "p",
      "inline-warning",
      "镜头或首帧上下文已变化，当前提示词已过期。请重新生成提示词后再生成视频。",
    ));
  }
  const dependents = firstFrameDependents(shot.id);
  if (dependents.length > 0) {
    container.append(makeElement(
      "p",
      "field-hint dependency-note",
      `下游镜头：${dependents.join("、")} 使用此镜头首帧。接受此镜头的其他版本会使这些下游镜头过期并需重新规划。`,
    ));
  }
  return container;
}

function attemptNeedsReviewOverride(attempt) {
  const review = record(attempt.review);
  const score = Number(review?.score);
  return !review || review.accepted !== true
    || !Number.isFinite(score) || score < defaultReviewScoreMinimum;
}

function attemptGateProblem(shot, attempt) {
  if (Number(attempt.state_revision) !== Number(shot.state_revision)) {
    return "此版本基于旧镜头状态，不能接受。旧版本仍可查看，请针对当前提示词重拍。";
  }
  if (attempt.technical_pass !== true) {
    return "技术检查未通过，不能接受；覆盖 Agent 评审也不能绕过技术门槛。";
  }
  return "";
}

function renderAttemptCard(shot, attempt, productionForm) {
  const attemptNo = Number(attempt.attempt);
  const card = makeElement("article", "attempt-card");
  card.id = `attempt-${shot.id}-${attemptNo}`;
  const heading = makeElement("div", "shot-card-heading");
  const title = makeElement("h4", "", `第 ${attemptNo} 次生成 · seed ${asText(attempt.seed, "未知")}`);
  const badges = makeElement("div", "shot-badges");
  const current = Number(attempt.state_revision) === Number(shot.state_revision);
  const selected = Number(shot.selected_attempt) === attemptNo;
  badges.append(makeElement(
    "span",
    `status-badge ${current ? "is-success" : "is-warning"}`,
    current ? "当前镜头版本" : "旧版本",
  ));
  badges.append(makeElement(
    "span",
    `status-badge ${attempt.technical_pass === true ? "is-success" : "is-danger"}`,
    attempt.technical_pass === true ? "技术通过" : "技术未通过",
  ));
  const review = record(attempt.review);
  if (review) {
    badges.append(makeElement(
      "span",
      `status-badge ${review.accepted === true ? "is-success" : "is-warning"}`,
      review.accepted === true ? "Agent 接受" : "Agent 未接受",
    ));
  }
  if (selected) badges.append(makeElement("span", "status-badge is-success", "当前已接受"));
  heading.append(title, badges);
  card.append(heading);

  const media = makeElement("div", "attempt-media");
  const clipUrl = sameOriginMediaUrl(attempt.clip_url);
  if (clipUrl) {
    const video = makeElement("video", "attempt-video");
    video.controls = true;
    video.preload = "metadata";
    video.src = clipUrl;
    video.setAttribute("aria-label", `${shot.id} 第 ${attemptNo} 次生成视频`);
    media.append(video);
  }
  const sheetUrl = sameOriginMediaUrl(attempt.contact_sheet_url);
  if (sheetUrl) {
    const image = makeElement("img", "attempt-contact-sheet");
    image.src = sheetUrl;
    image.alt = `${shot.id} 第 ${attemptNo} 次生成联系表`;
    image.loading = "lazy";
    media.append(image);
  }
  if (!clipUrl && !sheetUrl) {
    media.append(makeElement("p", "empty-summary", "此版本没有可显示的媒体文件。"));
  }
  card.append(media);

  const reviewSection = makeElement("section", "attempt-review");
  reviewSection.append(makeElement("h5", "", "Agent 评审与问题"));
  if (review) {
    reviewSection.append(makeElement(
      "p",
      "review-score",
      `评审结论：${review.accepted === true ? "接受" : "未接受"} · 评分：${asText(review.score, "未知")}`,
    ));
    const issues = Array.isArray(review.issues) ? review.issues : [];
    if (issues.length > 0) {
      const list = makeElement("ul", "review-issues");
      for (const issue of issues) list.append(makeElement("li", "", asText(issue, "")));
      reviewSection.append(list);
    } else {
      reviewSection.append(makeElement("p", "field-hint", "Agent 未记录问题。"));
    }
    if (review.needs_prompt_revision) {
      reviewSection.append(makeElement("p", "inline-warning", "Agent 建议修改提示词后重拍；不会自动修改或重拍。"));
    }
    if (review.prompt_feedback) {
      reviewSection.append(makeElement("p", "prompt-feedback", `提示词反馈：${review.prompt_feedback}`));
    }
  } else {
    reviewSection.append(makeElement("p", "field-hint", "暂无 Agent 评审。"));
  }
  card.append(reviewSection);

  const technical = makeElement("details", "technical-details");
  technical.append(
    makeElement("summary", "", "技术检查详情"),
    makeElement("pre", "", formatDiffValue(attempt.technical)),
  );
  card.append(technical);
  if (attempt.error) card.append(makeElement("p", "inline-warning", `生成/评审错误：${attempt.error}`));

  const gateProblem = attemptGateProblem(shot, attempt);
  if (gateProblem) card.append(makeElement("p", "field-hint", gateProblem));
  if (attemptNeedsReviewOverride(attempt) && !gateProblem) {
    card.append(makeElement(
      "p",
      "inline-warning",
      "Agent 未接受或评分偏低。接受此版本需要明确确认评审覆盖；技术检查仍必须通过。",
    ));
  }
  const accept = makeButton(selected ? "已接受" : "接受", "button button--primary", () => {
    void acceptAttempt(shot.id, attemptNo);
  });
  accept.id = `accept-attempt-${shot.id}-${attemptNo}`;
  const actions = makeElement("div", "form-actions attempt-actions");
  actions.append(accept);
  card.append(actions);
  productionForm.attemptButtons.push({ button: accept, attempt });
  return card;
}

function renderProductionCard(shot) {
  const draft = getProductionDraft(shot);
  const plan = record(shot.plan);
  const attempts = Array.isArray(shot.attempts)
    ? shot.attempts.filter((attempt) => Number.isFinite(Number(record(attempt)?.attempt)))
    : [];
  const card = makeElement("article", "production-card");
  card.id = `production-shot-${shot.id}`;
  card.setAttribute("aria-labelledby", `production-title-${shot.id}`);
  const heading = makeElement("div", "shot-card-heading");
  const title = makeElement("h3", "", shot.id);
  title.id = `production-title-${shot.id}`;
  const badges = makeElement("div", "shot-badges");
  badges.append(makeElement("span", `status-badge ${statusTone(shot.status)}`, asText(shot.status, "needs_plan")));
  if (shot.plan_stale) badges.append(makeElement("span", "status-badge is-warning", "提示词已过期"));
  if (shot.stale) badges.append(makeElement("span", "status-badge is-warning", "结果已过期"));
  heading.append(title, badges);
  card.append(heading);
  card.append(makeElement(
    "p",
    "shot-meta",
    `${asText(shot.beat, "未命名镜头")} · ${asText(shot.duration, "6")} 秒 · ${plan ? `${asText(plan.mode, "t2v")} / ${asText(plan.ratio, "16:9")} / ${asText(plan.resolution, "768P")}` : "尚未规划"}`,
  ));
  const syncWarning = productionSyncWarnings.get(shot.id);
  if (syncWarning) {
    const warning = makeElement("p", "inline-warning production-sync-warning", syncWarning);
    warning.setAttribute("role", "alert");
    card.append(warning);
  }
  card.append(renderFirstFrameDependencies(shot));

  const promptField = makeElement("div", "field production-field");
  const promptLabel = makeElement("label", "", "视频提示词（plan.prompt）");
  promptLabel.htmlFor = `production-prompt-${shot.id}`;
  const prompt = makeTextArea(7);
  prompt.id = `production-prompt-${shot.id}`;
  prompt.name = "prompt";
  prompt.value = draft.prompt;
  const auditHint = makeElement("p", "field-hint");
  const updatePromptAudit = (text) => {
    const moves = text.match(/\[(Static|Push in|Pull out|Pan left|Pan right|Tilt up|Tilt down|Tracking shot|Handheld|Orbit)\]/gi) || [];
    if (moves.length > 1) {
      auditHint.className = "inline-warning";
      auditHint.textContent = `运镜审计：检测到 ${moves.length} 个运镜指令（${moves.join("、")}），MiniMax H3 建议单镜只保留 1 个主运镜以避免画面崩坏。`;
    } else if (text.trim().length > 0 && text.trim().length < 20) {
      auditHint.className = "inline-warning";
      auditHint.textContent = "提示词审计：当前提示词偏短，建议补充主体动作、环境光线、单一运镜与声景细节。";
    } else if (moves.length === 1) {
      auditHint.className = "field-hint";
      auditHint.textContent = `运镜审计通过：已包含单一 H3 运镜指令 ${moves[0]}。`;
    } else {
      auditHint.className = "field-hint";
      auditHint.textContent = "H3 建议结构：主体动作 + 环境光线 + 单一运镜指令（如 [Push in]）+ 声景/音效。";
    }
  };
  updatePromptAudit(draft.prompt);
  prompt.addEventListener("input", () => {
    getProductionDraft(shot).prompt = prompt.value;
    updatePromptAudit(prompt.value);
    updateProductionControls();
  });

  const moveBar = makeElement("div", "form-actions");
  const moveSel = makeElement("select", "field-input");
  for (const [tag, label] of [
    ["[Push in]", "[Push in] 缓慢推近"],
    ["[Pull out]", "[Pull out] 后拉揭示环境"],
    ["[Static]", "[Static] 固定机位/对白"],
    ["[Pan left]", "[Pan left] 左摇"],
    ["[Pan right]", "[Pan right] 右摇"],
    ["[Tilt up]", "[Tilt up] 上仰"],
    ["[Tilt down]", "[Tilt down] 下俯"],
    ["[Tracking shot]", "[Tracking shot] 跟拍"],
    ["[Handheld]", "[Handheld] 手持纪实"],
    ["[Orbit]", "[Orbit] 环绕"],
  ]) {
    const opt = document.createElement("option");
    opt.value = tag;
    opt.textContent = label;
    moveSel.append(opt);
  }
  const insertMoveBtn = makeButton("插入 H3 运镜", "button button--secondary", () => {
    const tag = moveSel.value;
    const cleaned = prompt.value.replace(/\[(Static|Push in|Pull out|Pan left|Pan right|Tilt up|Tilt down|Tracking shot|Handheld|Orbit)\]\s*/gi, "").trim();
    prompt.value = cleaned ? `${tag} ${cleaned}` : `${tag} `;
    getProductionDraft(shot).prompt = prompt.value;
    updatePromptAudit(prompt.value);
    updateProductionControls();
  });
  moveBar.append(moveSel, insertMoveBtn);
  promptField.append(promptLabel, prompt, moveBar, auditHint);

  const storyboardField = makeElement("div", "field production-field");
  const storyboardLabel = makeElement("label", "", "故事板提示词（storyboard_prompt）");
  storyboardLabel.htmlFor = `production-storyboard-${shot.id}`;
  const storyboard = makeTextArea(5);
  storyboard.id = `production-storyboard-${shot.id}`;
  storyboard.name = "storyboard_prompt";
  storyboard.value = draft.storyboard_prompt;
  storyboard.addEventListener("input", () => {
    getProductionDraft(shot).storyboard_prompt = storyboard.value;
    updateProductionControls();
  });
  storyboardField.append(storyboardLabel, storyboard);
  card.append(promptField, storyboardField);

  const productionForm = {
    prompt,
    storyboard,
    save: null,
    plan: null,
    generate: null,
    attemptButtons: [],
  };
  const actions = makeElement("div", "form-actions production-actions");
  const save = makeButton("保存制作提示词", "button button--primary", () => { void saveProduction(shot.id); });
  save.id = `save-production-${shot.id}`;
  const planButton = makeButton("生成提示词", "button", () => { void startPlanShot(shot.id); });
  planButton.id = `production-plan-shot-${shot.id}`;
  const generate = makeButton(
    attempts.length > 0 ? "重拍（生成新版本）" : "生成视频",
    "button button--danger",
    () => { void startGenerate(shot.id); },
  );
  generate.id = `generate-shot-${shot.id}`;
  actions.append(save, planButton, generate);
  productionForm.save = save;
  productionForm.plan = planButton;
  productionForm.generate = generate;
  productionForms.set(shot.id, productionForm);
  card.append(
    actions,
    makeElement("p", "field-hint", "保存通过当前 base_revision 提交，旧 attempts 会保留但可能过期。生成视频和重拍只创建新任务；不会自动接受或重拍。"),
  );

  const attemptsHeading = makeElement("div", "attempts-heading");
  attemptsHeading.append(
    makeElement("h4", "", `生成记录（${attempts.length}）`),
    makeElement("p", "field-hint", "逐版查看视频、联系表、技术检查与 Agent 问题；只有当前版本且技术通过的记录可接受。"),
  );
  card.append(attemptsHeading);
  const attemptGrid = makeElement("div", "attempt-grid");
  if (attempts.length === 0) {
    attemptGrid.append(makeElement("p", "empty-summary", "暂无生成记录。保存提示词后，手动点击“生成视频”。"));
  } else {
    for (const attempt of attempts) attemptGrid.append(renderAttemptCard(shot, attempt, productionForm));
  }
  card.append(attemptGrid);
  return card;
}

function renderProductionTab(panel) {
  productionForms.clear();
  const container = makeElement("div", "production-stage");
  const heading = makeElement("div", "shots-heading production-heading");
  const headingText = makeElement("div");
  headingText.append(
    makeElement("h3", "", "视频制作"),
    makeElement("p", "panel-description", "逐镜编辑提示词、生成、评审并选择版本。每次生成、接受与重拍都由你手动触发；不会自动接受或重拍。"),
  );
  heading.append(headingText);
  container.append(heading);
  const grid = makeElement("div", "production-grid");
  grid.id = "production-grid";
  const shots = Array.isArray(currentProject.shots)
    ? currentProject.shots.filter((shot) => record(shot)?.id)
    : [];
  for (const shot of shots) grid.append(renderProductionCard(shot));
  if (shots.length === 0) {
    grid.append(makeState("暂无镜头", "请先在剧本页生成分镜，再逐镜制作视频。", "empty"));
  }
  container.append(grid);
  panel.replaceChildren(container);
  updateProductionControls();
}

function updateProductionControls() {
  const blocked = isJobActive() || isWorkspaceBusy();
  for (const [shotId, form] of productionForms) {
    const shot = shotById(shotId);
    if (!shot) continue;
    const plan = record(shot.plan);
    const productionDirty = productionShotIsDirty(shotId);
    const unsavedConflict = productionDirty || shotIsDirty(shotId) || scriptDirty;
    form.prompt.disabled = blocked || !plan;
    form.storyboard.disabled = blocked || !plan;
    form.save.disabled = blocked || !plan || !productionDirty;
    form.plan.disabled = blocked || unsavedConflict;
    form.plan.title = unsavedConflict
      ? "请先保存剧本、镜头设计和制作提示词，再重新规划。"
      : "启动 plan_shot 任务；不会生成视频。";
    form.generate.disabled = blocked || !plan || shot.plan_stale || unsavedConflict;
    form.generate.title = !plan
      ? "请先生成提示词。"
      : (shot.plan_stale
        ? "提示词已过期，请重新生成提示词。"
        : (unsavedConflict ? "请先保存未保存的修改。" : "手动启动一次生成任务；不会自动接受或重拍。"));
    for (const { button, attempt } of form.attemptButtons) {
      const selected = Number(shot.selected_attempt) === Number(attempt.attempt);
      const gateProblem = attemptGateProblem(shot, attempt);
      button.disabled = blocked || unsavedConflict || selected || Boolean(gateProblem);
      button.title = gateProblem || (unsavedConflict
        ? "请先保存未保存的修改，再接受版本。"
        : (attemptNeedsReviewOverride(attempt)
          ? "需要明确确认 override_review；技术门槛不可覆盖。"
          : "接受这个当前版本；不会自动生成或重拍。"));
    }
  }
}

async function saveProduction(shotId) {
  const shot = shotById(shotId);
  if (!currentProject || !shot || !record(shot.plan) || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (!productionShotIsDirty(shotId)) {
    setFormStatus(status, `镜头 ${shotId} 的制作提示词没有待保存修改。`);
    updateProductionControls();
    return;
  }
  const draft = getProductionDraft(shot);
  const original = productionDraftFromShot(shot);
  const shotChanges = {};
  if (draft.prompt !== original.prompt) shotChanges.plan = { prompt: draft.prompt };
  if (draft.storyboard_prompt !== original.storyboard_prompt) {
    shotChanges.storyboard_prompt = draft.storyboard_prompt;
  }
  const attemptCount = Array.isArray(shot.attempts) ? shot.attempts.length : 0;
  const confirmed = window.confirm(
    `确认保存镜头 ${shotId} 的制作提示词？保存使用当前修订版本；已有 ${attemptCount} 个生成版本会保留，但提示词变化会使旧版本过期且不可接受。`,
  );
  if (!confirmed) return;

  const projectId = currentProjectId;
  savingProductionShotId = shotId;
  setFormStatus(status, `正在保存镜头 ${shotId} 的制作提示词…`);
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
    productionDrafts.delete(shotId);
    productionSyncWarnings.delete(shotId);
    renderWorkspaceFromUrl();
    setFormStatus(
      document.getElementById("script-status"),
      `镜头 ${shotId} 的制作提示词已保存 · 修订 r${currentProject.revision}`,
      "success",
    );
    announce(`镜头 ${shotId} 的制作提示词已保存。`);
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    savingProductionShotId = "";
    updateEditorControls();
  }
}

async function startGenerate(shotId) {
  const shot = shotById(shotId);
  if (!currentProject || !shot || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (!record(shot.plan)) {
    setFormStatus(status, `镜头 ${shotId} 尚未生成提示词，不能生成视频。`, "error");
    return;
  }
  if (shot.plan_stale) {
    setFormStatus(status, `镜头 ${shotId} 的提示词已过期，请重新生成提示词。`, "error");
    return;
  }
  if (productionShotIsDirty(shotId) || shotIsDirty(shotId) || scriptDirty) {
    setFormStatus(status, "请先保存剧本、镜头设计和制作提示词，再生成视频。", "error");
    return;
  }

  const projectId = currentProjectId;
  generatingShotId = shotId;
  setFormStatus(status, `正在提交镜头 ${shotId} 的视频生成任务…`);
  updateEditorControls();
  try {
    const payload = await apiRequest(
      `/api/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}/generate`,
      { method: "POST" },
    );
    if (projectId !== currentProjectId) return;
    const body = record(payload);
    const job = body ? record(body.job) : null;
    if (!job || typeof job.id !== "string" || !job.id) {
      throw new Error("视频生成任务接口返回格式不正确。");
    }
    currentProject.active_job = job;
    updateWorkspaceHeader();
    setFormStatus(
      document.getElementById("script-status"),
      `镜头 ${shotId} 的视频生成任务已提交；生成和 Agent 评审完成后仍需你手动接受，不会自动接受或重拍。`,
      "success",
    );
    announce("视频生成任务已提交。每 2 秒刷新一次状态。");
    startJobPolling();
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    generatingShotId = "";
    updateEditorControls();
  }
}

function showAcceptError(error, shotId, attemptNo) {
  const status = document.getElementById("script-status");
  showProjectError(error, status);
  const message = error instanceof Error ? error.message : "";
  if (error?.status !== 409 || !/override_review|rejected or scored below/i.test(message)) return;
  const override = makeButton("确认评审覆盖并接受", "button review-override-accept", () => {
    void acceptAttempt(shotId, attemptNo, true);
  });
  override.setAttribute("aria-label", `确认覆盖 Agent 评审并接受 ${shotId} 第 ${attemptNo} 次生成`);
  status.append(
    document.createTextNode(" 服务器要求评审覆盖；不会自动重试。如已核对技术与评审结果，可明确确认："),
    override,
  );
}

async function acceptAttempt(shotId, attemptNo, forceReviewOverride = false) {
  const shot = shotById(shotId);
  const attempt = shot && (Array.isArray(shot.attempts) ? shot.attempts : []).find(
    (item) => Number(record(item)?.attempt) === Number(attemptNo),
  );
  if (!currentProject || !shot || !attempt || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (productionShotIsDirty(shotId) || shotIsDirty(shotId) || scriptDirty) {
    setFormStatus(status, "请先保存未保存的修改，再接受生成版本。", "error");
    return;
  }
  const gateProblem = attemptGateProblem(shot, attempt);
  if (gateProblem) {
    setFormStatus(status, gateProblem, "error");
    return;
  }

  const overrideReview = forceReviewOverride || attemptNeedsReviewOverride(attempt);
  const replacing = Number(shot.selected_attempt) !== Number(attemptNo);
  const dependents = replacing ? firstFrameDependents(shotId) : [];
  const confirmations = [];
  if (overrideReview) {
    const review = record(attempt.review) || {};
    confirmations.push(forceReviewOverride
      ? `服务器按当前项目阈值要求覆盖 Agent 评审（评分：${asText(review.score, "未知")}）。确认使用 override_review=true 接受？技术检查已通过，但评审问题仍需你承担。`
      : `Agent 未接受此版本或评分低于 ${defaultReviewScoreMinimum}（评分：${asText(review.score, "未知")}）。确认使用 override_review=true 接受？技术检查已通过，但评审问题仍需你承担。`);
  }
  if (dependents.length > 0) {
    confirmations.push(
      `下游镜头 ${dependents.join("、")} 使用此镜头的首帧。接受不同版本会使它们及其下游过期并需重新规划。确认继续？`,
    );
  }
  if (confirmations.length > 0 && !window.confirm(confirmations.join("\n\n"))) return;

  const projectId = currentProjectId;
  acceptingAttemptKey = `${shotId}:${attemptNo}`;
  setFormStatus(status, `正在接受镜头 ${shotId} 的第 ${attemptNo} 次生成…`);
  updateEditorControls();
  try {
    const payload = await apiRequest(
      `/api/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}/accept`,
      {
        method: "POST",
        body: JSON.stringify({ attempt: Number(attemptNo), override_review: overrideReview }),
      },
    );
    if (projectId !== currentProjectId) return;
    adoptProject(projectFromPayload(payload));
    renderWorkspaceFromUrl();
    setFormStatus(
      document.getElementById("script-status"),
      `镜头 ${shotId} 第 ${attemptNo} 次生成已接受 · 修订 r${currentProject.revision}`,
      "success",
    );
    announce(`镜头 ${shotId} 的生成版本已接受。`);
  } catch (error) {
    showAcceptError(error, shotId, attemptNo);
  } finally {
    acceptingAttemptKey = "";
    updateEditorControls();
  }
}

function currentAcceptedAttempt(shot) {
  if (!shot || shot.selected_attempt === null || shot.selected_attempt === undefined) return null;
  const attempts = Array.isArray(shot.attempts) ? shot.attempts : [];
  return attempts.find((attempt) => (
    Number(record(attempt)?.attempt) === Number(shot.selected_attempt)
    && record(attempt)?.accepted === true
    && Number(attempt.state_revision) === Number(shot.state_revision)
  )) || null;
}

function masterShotProblem(shot) {
  if (!record(shot.plan)) return "需要当前提示词";
  if (shot.plan_stale) return "提示词已过期，请重新规划";
  if (shot.stale) return "结果已过期，请接受当前版本";
  if (!currentAcceptedAttempt(shot)) return "尚未接受当前生成版本";
  return "";
}

function getMasterReadiness() {
  const shots = currentProject && Array.isArray(currentProject.shots)
    ? currentProject.shots.filter((shot) => record(shot)?.id)
    : [];
  const acceptedCount = shots.filter((shot) => currentAcceptedAttempt(shot)).length;
  const pending = shots.filter((shot) => masterShotProblem(shot));
  return {
    shots,
    acceptedCount,
    ready: shots.length > 0 && pending.length === 0,
    pending,
  };
}

function hasUnsavedProjectEdits() {
  return scriptDirty || hasDirtyShots() || hasDirtyProduction();
}

function makeMasterOutput(master) {
  const output = makeElement("section", "master-output");
  output.setAttribute("aria-labelledby", "master-output-title");
  const outputTitle = makeElement("h3", "", "当前成片");
  outputTitle.id = "master-output-title";
  output.append(outputTitle);
  const clipUrl = sameOriginMediaUrl(master.url);
  const posterUrl = sameOriginMediaUrl(master.poster_url);
  if (clipUrl) {
    const player = makeElement("video", "master-player");
    player.id = "master-player";
    player.controls = true;
    player.playsInline = true;
    player.setAttribute("playsinline", "");
    player.preload = "auto";
    player.src = clipUrl;
    if (posterUrl) player.poster = posterUrl;
    player.setAttribute("aria-label", `${asText(currentProject.title, currentProject.id)} 成片`);
    const bufferRow = makeElement("div", "form-actions");
    const bufferHint = makeElement("span", "field-hint", "自动缓冲中…");
    const updateBuffer = () => {
      try {
        if (player.duration > 0 && player.buffered && player.buffered.length > 0) {
          const end = player.buffered.end(player.buffered.length - 1);
          const pct = Math.min(100, Math.round((end / player.duration) * 100));
          bufferHint.textContent = pct >= 99 ? "已缓冲 100%（流畅可拖放）" : `已缓冲 ${pct}%`;
        }
      } catch (_err) {
        // Ignore environments without MediaTimeRanges.
      }
    };
    player.addEventListener("progress", updateBuffer);
    player.addEventListener("canplaythrough", () => {
      updateBuffer();
      if (!bufferHint.textContent.includes("100%")) bufferHint.textContent = "已就绪，可流畅播放";
    });
    player.addEventListener("waiting", () => {
      bufferHint.textContent = "正在缓冲更多画面…";
    });
    const prebufferBtn = makeButton("预缓冲完整视频", "button button--secondary", async () => {
      prebufferBtn.disabled = true;
      bufferHint.textContent = "正在高速预缓冲完整视频 0%…";
      try {
        const resp = await fetch(clipUrl);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const total = Number(resp.headers.get("Content-Length") || 0);
        let blob;
        if (resp.body && typeof resp.body.getReader === "function") {
          const reader = resp.body.getReader();
          const chunks = [];
          let loaded = 0;
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            loaded += value.byteLength;
            if (total > 0) {
              bufferHint.textContent = `正在预缓冲完整视频 ${Math.min(100, Math.round((loaded / total) * 100))}% (${(loaded / 1048576).toFixed(1)} MB)…`;
            } else {
              bufferHint.textContent = `已预缓冲 ${(loaded / 1048576).toFixed(1)} MB…`;
            }
          }
          blob = new Blob(chunks, { type: "video/mp4" });
        } else {
          blob = await resp.blob();
        }
        const wasPlaying = !player.paused;
        const pos = player.currentTime || 0;
        player.src = URL.createObjectURL(blob);
        player.currentTime = pos;
        if (wasPlaying) void player.play().catch(() => {});
        bufferHint.textContent = `已完整缓冲到内存（${(blob.size / 1048576).toFixed(1)} MB）`;
      } catch (error) {
        bufferHint.textContent = `预缓冲失败：${error instanceof Error ? error.message : "未知错误"}`;
        prebufferBtn.disabled = false;
      }
    });
    bufferRow.append(prebufferBtn, bufferHint);
    output.append(player, bufferRow);
  } else if (posterUrl) {
    const poster = makeElement("img", "master-poster");
    poster.src = posterUrl;
    poster.alt = `${asText(currentProject.title, currentProject.id)} 成片海报`;
    poster.loading = "lazy";
    output.append(poster, makeElement("p", "inline-warning", "成片视频地址不可用；请检查媒体文件或重新合成。"));
  } else {
    output.append(makeElement("p", "inline-warning", "成片媒体地址不可用；请检查媒体文件或重新合成。"));
  }
  if (currentProject.showcase) {
    output.append(makeElement("p", "field-hint", asText(currentProject.script, "")));
  } else {
    output.append(makeElement("p", "field-hint", `成片生成时间：${formatDate(master.created_at)}`));
  }
  const technical = makeElement("details", "technical-details");
  technical.append(
    makeElement("summary", "", "成片技术检查"),
    makeElement("pre", "", formatDiffValue(master.technical)),
  );
  output.append(technical);
  return output;
}

function renderMasterTab(panel) {
  const readiness = getMasterReadiness();
  const container = makeElement("div", "master-stage");
  const master = record(currentProject.master);
  const playback = document.getElementById("workspace-playback");
  playback.replaceChildren();
  if (master) {
    playback.append(makeMasterOutput(master));
  } else {
    const heading = makeElement("div", "shots-heading master-heading");
    heading.append(makeElement("h3", "", "成片"));
    container.append(heading);
  }

  const summary = makeElement("section", "master-summary");
  summary.id = "master-shot-summary";
  summary.setAttribute("aria-labelledby", "master-summary-title");
  const summaryHeading = makeElement("div", "summary-header");
  const summaryTitle = makeElement("h3", "", "已接受镜头");
  summaryTitle.id = "master-summary-title";
  summaryHeading.append(
    summaryTitle,
    makeElement("span", "summary-count", `${readiness.acceptedCount} / ${readiness.shots.length} 已接受`),
  );
  summary.append(
    summaryHeading,
    makeElement(
      "p",
      "panel-description",
      "合成只使用每个镜头当前已接受的版本。请逐镜检查并手动接受；系统不会自动接受或重拍。",
    ),
  );
  const list = makeElement("ul", "master-shot-summary");
  if (readiness.shots.length === 0) {
    list.append(makeElement("li", "empty-summary", "暂无镜头。请先在剧本页生成分镜。"));
  }
  for (const shot of readiness.shots) {
    const accepted = currentAcceptedAttempt(shot);
    const problem = masterShotProblem(shot);
    const item = makeElement("li", "master-shot-item");
    item.id = `master-shot-${shot.id}`;
    const itemHeading = makeElement("div", "master-shot-heading");
    itemHeading.append(
      makeElement("strong", "master-shot-title", `${shot.id} · ${asText(shot.beat, "未命名镜头")}`),
      makeElement(
        "span",
        `status-badge ${problem ? "is-warning" : "is-success"}`,
        accepted && !problem ? `已接受 · 第 ${asText(accepted.attempt)} 次` : "待完成",
      ),
    );
    item.append(itemHeading);
    item.append(makeElement(
      "p",
      problem ? "inline-warning" : "field-hint",
      problem || `当前版本已接受，时长 ${asText(record(shot.plan)?.duration, shot.duration)} 秒，可用于合成。`,
    ));
    list.append(item);
  }
  summary.append(list);
  const readinessText = readiness.ready
    ? "所有镜头均已就绪，可以手动合成或重新合成成片。"
    : (readiness.shots.length === 0
      ? "至少需要一个镜头才能合成。"
      : `还有 ${readiness.pending.length} 个镜头未满足合成条件。`);
  summary.append(makeElement("p", readiness.ready ? "field-hint" : "inline-warning", readinessText));
  container.append(summary);

  const actions = makeElement("div", "form-actions master-actions");
  const mixButton = makeButton(
    record(currentProject.master) ? "重新合成成片" : "合成成片",
    "button button--primary",
    () => { void startMix(); },
  );
  mixButton.id = "mix-project";
  actions.append(mixButton);
  container.append(
    actions,
    makeElement("p", "field-hint", "点击后只提交一个 mix 任务，并每 2 秒刷新状态；不会触发生成、接受或自动重试。"),
  );

  if (!master) {
    container.append(makeState("尚未合成", "接受全部镜头后，点击“合成成片”生成视频、海报与任务中心报告。", "empty"));
  }

  const gradeSection = makeElement("section", "master-summary unified-section");
  gradeSection.id = "master-color-grade";
  gradeSection.append(
    makeElement("h3", "", "调色参数（下次合成成片生效）"),
    makeElement("p", "panel-description", "配置对比度、饱和度、伽马和分离色调；保存后在下次点击“合成成片”时自动应用。"),
  );
  const currentGrade = record(currentProject.color_grade) || {
    contrast: 1.0,
    saturation: 1.0,
    gamma: 1.0,
    split_tone: 0.0,
  };
  const gradeGrid = makeElement("div", "unified-grid");
  const gradeInputs = {};
  for (const [key, label, min, max, step] of [
    ["contrast", "对比度 (0.5–1.5)", 0.5, 1.5, 0.01],
    ["saturation", "饱和度 (0–2)", 0, 2, 0.05],
    ["gamma", "伽马 (0.5–2)", 0.5, 2, 0.02],
    ["split_tone", "分离色调 (-0.3–0.3)", -0.3, 0.3, 0.01],
  ]) {
    const wrap = makeElement("label", "unified-field");
    wrap.append(makeElement("span", "", label));
    const input = makeElement("input", "field-input");
    input.type = "number";
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(currentGrade[key] ?? 0);
    gradeInputs[key] = input;
    wrap.append(input);
    gradeGrid.append(wrap);
  }
  const gradeStatus = makeElement("p", "form-status");
  const gradeActions = makeElement("div", "form-actions");
  const saveGradeBtn = makeButton("保存调色", "button button--secondary", async () => {
    setFormStatus(gradeStatus, "正在保存调色…");
    try {
      const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}`, {
        method: "PATCH",
        body: JSON.stringify({
          base_revision: currentProject.revision,
          changes: {
            color_grade: {
              contrast: Number(gradeInputs.contrast.value),
              saturation: Number(gradeInputs.saturation.value),
              gamma: Number(gradeInputs.gamma.value),
              split_tone: Number(gradeInputs.split_tone.value),
            },
          },
        }),
      });
      adoptProject(projectFromPayload(payload));
      setFormStatus(gradeStatus, "调色参数已保存。", "success");
    } catch (error) {
      setFormStatus(gradeStatus, `保存失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
    }
  });
  const resetGradeBtn = makeButton("清除调色", "button button--secondary", async () => {
    setFormStatus(gradeStatus, "正在清除调色…");
    try {
      const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}`, {
        method: "PATCH",
        body: JSON.stringify({
          base_revision: currentProject.revision,
          changes: { color_grade: null },
        }),
      });
      adoptProject(projectFromPayload(payload));
      renderActivePanel();
    } catch (error) {
      setFormStatus(gradeStatus, `清除失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
    }
  });
  gradeActions.append(saveGradeBtn, resetGradeBtn);
  gradeSection.append(gradeGrid, gradeActions, gradeStatus);
  container.append(gradeSection);

  if (master) {
    const editSection = makeElement("section", "master-summary unified-section");
    editSection.id = "master-post-edit";
    editSection.append(
      makeElement("h3", "", "后期剪辑导出"),
      makeElement("p", "panel-description", "基于当前成片无损导出带节奏调整、转场、电影色调与片头片尾字幕的剪辑版。"),
    );
    const editGrid = makeElement("div", "unified-grid");
    const makeSelect = (label, options, initial) => {
      const wrap = makeElement("label", "unified-field");
      wrap.append(makeElement("span", "", label));
      const sel = makeElement("select", "field-input");
      for (const [val, text] of options) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = text;
        if (val === initial) opt.selected = true;
        sel.append(opt);
      }
      wrap.append(sel);
      editGrid.append(wrap);
      return sel;
    };
    const paceSel = makeSelect("节奏", [["original", "原速"], ["calm", "舒缓 (0.94x)"], ["brisk", "明快 (1.12x)"]], "original");
    const transSel = makeSelect("转场", [["black", "黑场淡入淡出"], ["white", "白场淡入淡出"], ["cut", "硬切"]], "black");
    const gradeSel = makeSelect("色调预设", [["amber", "暖琥珀"], ["cool", "冷蓝"], ["mono", "黑白"], ["original", "保持原色"]], "amber");
    const framingSel = makeSelect("景别微调", [["auto", "自动景别推进"], ["original", "保持原构图"]], "auto");
    const creditsWrap = makeElement("label", "unified-field");
    creditsWrap.append(makeElement("span", "", "片尾署名"));
    const creditsInput = makeElement("input", "field-input");
    creditsInput.value = "REALIZER";
    creditsInput.maxLength = 80;
    creditsWrap.append(creditsInput);
    editGrid.append(creditsWrap);
    const editStatus = makeElement("p", "form-status");
    const exportBtn = makeButton("导出剪辑版", "button button--primary", async () => {
      exportBtn.disabled = true;
      setFormStatus(editStatus, "正在渲染后期剪辑版…");
      try {
        const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}/edits`, {
          method: "POST",
          body: JSON.stringify({
            pace: paceSel.value,
            transition: transSel.value,
            grade: gradeSel.value,
            framing: framingSel.value,
            titles: true,
            subtitles: true,
            credits: creditsInput.value.trim() || "REALIZER",
          }),
        });
        adoptProject(projectFromPayload(payload));
        renderActivePanel();
      } catch (error) {
        setFormStatus(editStatus, `导出失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
        exportBtn.disabled = false;
      }
    });
    const editActions = makeElement("div", "form-actions");
    const nleLink = makeElement("a", "button button--secondary", "导出 NLE 工程包 (ZIP: 片段 + EDL + SRT) ↓");
    nleLink.href = `/api/projects/${encodeURIComponent(currentProjectId)}/export-nle`;
    nleLink.download = `${currentProjectId}-nle.zip`;
    editActions.append(exportBtn, nleLink);
    editSection.append(editGrid, editActions, editStatus);

    const edits = Array.isArray(currentProject.edits) ? currentProject.edits : [];
    if (edits.length > 0) {
      const editList = makeElement("div", "unified-edit-list");
      for (const item of edits.slice().reverse()) {
        const card = makeElement("div", "unified-card");
        const url = sameOriginMediaUrl(item.url);
        card.append(
          makeElement("strong", "", `${item.id} · ${asText(item.settings?.grade, "original")} / ${asText(item.settings?.pace, "original")}`),
          makeElement("p", "field-hint", `导出时间：${formatDate(item.created_at)}`),
        );
        if (url) {
          const vid = makeElement("video", "master-player");
          vid.controls = true;
          vid.playsInline = true;
          vid.preload = "metadata";
          vid.src = url;
          const dl = makeElement("a", "button button--secondary", "下载剪辑版 ↓");
          dl.href = url;
          dl.download = `${item.id}.mp4`;
          card.append(vid, dl);
        }
        editList.append(card);
      }
      editSection.append(editList);
    }
    container.append(editSection);
  }

  if (currentProject.status === "complete") {
    const report = makeElement("section", "master-report");
    report.id = "master-report";
    const reportLink = makeElement("a", "button button--secondary", "在任务中心查看报告 →");
    reportLink.id = "master-report-link";
    reportLink.href = `/tasks/${encodeURIComponent(currentProjectId)}`;
    report.append(
      makeElement("h3", "", "完成记录"),
      makeElement("p", "panel-description", "合成已写入兼容 report.json。任务中心是只读历史视图；继续编辑请留在 Studio。"),
      reportLink,
    );
    container.append(report);
  }

  panel.replaceChildren(container);
  updateMasterControls();
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });
}

function renderCastTab(panel) {
  const container = makeElement("div", "master-stage");
  container.append(
    makeElement("h3", "", "演员、服装与场景参考图"),
    makeElement(
      "p",
      "panel-description",
      "上传角色固定演员图、服装参考图和场景环境图（PNG/JPEG，最大 8 MiB），并可指定为独立镜头的首帧。",
    ),
  );
  const status = makeElement("p", "form-status");
  container.append(status);

  const refs = record(currentProject.references) || { actors: {}, costumes: {}, scenes: {} };
  const refUrls = record(currentProject.references_urls) || { actors: {}, costumes: {}, scenes: {} };
  const scenePlan = record(currentProject.scene_plan);
  const characters = Array.isArray(scenePlan?.characters) ? scenePlan.characters : [];
  const scenes = Array.isArray(scenePlan?.scenes) ? scenePlan.scenes : [];

  const uploadRef = async (kind, target, file) => {
    setFormStatus(status, `正在上传 ${target} 的参考图…`);
    try {
      const dataUrl = await readFileAsDataUrl(file);
      const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}/references`, {
        method: "POST",
        body: JSON.stringify({ kind, target, data_url: dataUrl }),
      });
      adoptProject(projectFromPayload(payload));
      renderActivePanel();
    } catch (error) {
      setFormStatus(status, `上传失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
    }
  };

  const removeRef = async (kind, target) => {
    setFormStatus(status, `正在移除 ${target} 的参考图…`);
    try {
      const payload = await apiRequest(
        `/api/projects/${encodeURIComponent(currentProjectId)}/references/${encodeURIComponent(kind)}/${encodeURIComponent(target)}`,
        { method: "DELETE" },
      );
      adoptProject(projectFromPayload(payload));
      renderActivePanel();
    } catch (error) {
      setFormStatus(status, `移除失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
    }
  };

  const makeRefSlot = (title, kind, target, url) => {
    const slot = makeElement("div", "unified-ref-slot");
    slot.append(makeElement("span", "field-hint", title));
    const safeUrl = sameOriginMediaUrl(url);
    if (safeUrl) {
      const img = makeElement("img", "unified-ref-thumb");
      img.src = safeUrl;
      img.alt = `${target} ${title}`;
      slot.append(img);
    }
    const row = makeElement("div", "form-actions");
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/png,image/jpeg";
    fileInput.hidden = true;
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        void uploadRef(kind, target, fileInput.files[0]);
      }
    });
    const upBtn = makeButton(safeUrl ? "替换图片" : "上传图片", "button button--secondary", () => fileInput.click());
    row.append(fileInput, upBtn);
    if (safeUrl) {
      row.append(makeButton("移除", "button button--secondary", () => { void removeRef(kind, target); }));
    }
    slot.append(row);
    return slot;
  };

  const charSec = makeElement("section", "master-summary unified-section");
  charSec.append(makeElement("h3", "", "角色参考"));
  if (characters.length === 0) {
    charSec.append(makeElement("p", "field-hint", "尚未生成分场角色。请先在“剧本”页生成分镜，或在此上传通用参考图。"));
  } else {
    const grid = makeElement("div", "unified-grid");
    for (const ch of characters) {
      const card = makeElement("div", "unified-card");
      card.append(
        makeElement("strong", "", `${asText(ch.name, ch.id)} (${ch.id})`),
        makeElement("p", "field-hint", asText(ch.description, "")),
        makeRefSlot("固定演员图", "actor", ch.id, refUrls.actors?.[ch.id]),
        makeRefSlot("服装参考图", "costume", ch.id, refUrls.costumes?.[ch.id]),
      );
      grid.append(card);
    }
    charSec.append(grid);
  }
  container.append(charSec);

  const sceneSec = makeElement("section", "master-summary unified-section");
  sceneSec.append(makeElement("h3", "", "场景环境参考"));
  if (scenes.length === 0) {
    sceneSec.append(makeElement("p", "field-hint", "暂无场景。请先在“剧本”页生成分镜。"));
  } else {
    const grid = makeElement("div", "unified-grid");
    scenes.forEach((sc, idx) => {
      const key = String(idx);
      const card = makeElement("div", "unified-card");
      card.append(
        makeElement("strong", "", `场景 ${idx + 1} · ${asText(sc.location || sc.title, "未命名场景")}`),
        makeRefSlot("场景环境图", "scene", key, refUrls.scenes?.[key]),
      );
      grid.append(card);
    });
    sceneSec.append(grid);
  }
  container.append(sceneSec);

  const allRefs = [
    ...Object.entries(refs.actors || {}).map(([k, v]) => [`演员: ${k}`, v]),
    ...Object.entries(refs.costumes || {}).map(([k, v]) => [`服装: ${k}`, v]),
    ...Object.entries(refs.scenes || {}).map(([k, v]) => [`场景 ${Number(k) + 1}`, v]),
  ];
  const hardCutShots = (currentProject.shots || []).filter((s) => s.continuity === "hard_cut");
  const allShots = Array.isArray(currentProject.shots) ? currentProject.shots : [];
  if (allRefs.length > 0 && allShots.length > 0) {
    const bindSec = makeElement("section", "master-summary unified-section");
    bindSec.append(
      makeElement("h3", "", "首尾帧双重锚定（Start + End Frame）"),
      makeElement("p", "panel-description", "为镜头指定首帧和/或尾帧参考图，锁定 MiniMax H3 运动起止状态，降低中后段漂移。"),
    );
    const makeFrameSelect = (shot, field, placeholderText) => {
      const sel = makeElement("select", "field-input");
      const noneOpt = document.createElement("option");
      noneOpt.value = "";
      noneOpt.textContent = placeholderText;
      sel.append(noneOpt);
      for (const [label, rel] of allRefs) {
        const opt = document.createElement("option");
        opt.value = rel;
        opt.textContent = label;
        if (shot[field] === rel) opt.selected = true;
        sel.append(opt);
      }
      if (shot.previs_frames?.start) {
        const opt = document.createElement("option");
        opt.value = shot.previs_frames.start;
        opt.textContent = "Bob 3D 预演首帧";
        if (shot[field] === shot.previs_frames.start) opt.selected = true;
        sel.append(opt);
      }
      if (shot.previs_frames?.end) {
        const opt = document.createElement("option");
        opt.value = shot.previs_frames.end;
        opt.textContent = "Bob 3D 预演尾帧";
        if (shot[field] === shot.previs_frames.end) opt.selected = true;
        sel.append(opt);
      }
      sel.addEventListener("change", async () => {
        setFormStatus(status, `正在更新 ${shot.id} ${field === "reference_first_frame" ? "首帧" : "尾帧"}绑定…`);
        try {
          const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}`, {
            method: "PATCH",
            body: JSON.stringify({
              base_revision: currentProject.revision,
              changes: { shots: { [shot.id]: { [field]: sel.value || null } } },
            }),
          });
          adoptProject(projectFromPayload(payload));
          setFormStatus(status, `${shot.id} 参考帧绑定已更新。`, "success");
        } catch (error) {
          setFormStatus(status, `更新失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
        }
      });
      return sel;
    };
    for (const shot of allShots) {
      const row = makeElement("div", "unified-bind-row");
      row.append(makeElement("strong", "", `${shot.id} · ${asText(shot.beat, "未命名镜头")}`));
      if (hardCutShots.includes(shot)) {
        row.append(makeFrameSelect(shot, "reference_first_frame", "首帧：不绑定（t2v）"));
      }
      row.append(makeFrameSelect(shot, "reference_last_frame", "尾帧：不绑定"));
      bindSec.append(row);
    }
    container.append(bindSec);
  }

  if (allShots.length > 0) {
    const previsSec = makeElement("section", "master-summary unified-section");
    previsSec.append(
      makeElement("h3", "", "Bob 3D 预演（毫秒级首/中/尾帧走位检查）"),
      makeElement("p", "panel-description", "使用本地 Bob 3D 路径追踪引擎快速渲染镜头走位与机位首/中/尾三帧，并可一键锁定为首尾帧参考。"),
    );
    const grid = makeElement("div", "unified-grid");
    for (const shot of allShots) {
      const card = makeElement("div", "unified-card");
      card.append(makeElement("strong", "", `${shot.id} · ${asText(shot.beat, "未命名镜头")}`));
      const pUrls = record(shot.previs_urls) || {};
      for (const [k, label] of [["start", "首帧"], ["middle", "中帧"], ["end", "尾帧"]]) {
        const u = sameOriginMediaUrl(pUrls[k]);
        if (u) {
          const img = makeElement("img", "unified-ref-thumb");
          img.src = u;
          img.alt = `${shot.id} 3D 预演 ${label}`;
          card.append(makeElement("span", "field-hint", `3D ${label}`), img);
        }
      }
      const btnRow = makeElement("div", "form-actions");
      const runPrevis = async (bindFrames) => {
        setFormStatus(status, `正在用 Bob 渲染 ${shot.id} 的 3D 预演…`);
        try {
          const payload = await apiRequest(
            `/api/projects/${encodeURIComponent(currentProjectId)}/shots/${encodeURIComponent(shot.id)}/previs`,
            { method: "POST", body: JSON.stringify({ bind_frames: bindFrames }) },
          );
          adoptProject(projectFromPayload(payload));
          renderActivePanel();
        } catch (error) {
          setFormStatus(status, `3D 预演失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
        }
      };
      btnRow.append(
        makeButton("生成 3D 预演", "button button--secondary", () => { void runPrevis(false); }),
        makeButton("预演并锁定首尾帧", "button button--primary", () => { void runPrevis(true); }),
      );
      card.append(btnRow);
      grid.append(card);
    }
    previsSec.append(grid);
    container.append(previsSec);
  }

  panel.replaceChildren(container);
}

function renderSoundTab(panel) {
  const container = makeElement("div", "master-stage");
  container.append(
    makeElement("h3", "", "声音、中文配音与配乐"),
    makeElement("p", "panel-description", "配置原片音量、角色中文声线、环境音效与原声配乐；保存后在“剪辑与成片”合成时自动混音。"),
  );
  const status = makeElement("p", "form-status");
  container.append(status);

  const sound = record(currentProject.sound) || {
    original_db: 0,
    voices: {},
    music: "off",
    music_db: -16,
    effects: false,
    enable_dubbing: false,
  };
  const scenePlan = record(currentProject.scene_plan);
  const characters = Array.isArray(scenePlan?.characters) ? scenePlan.characters : [];

  const settingsSec = makeElement("section", "master-summary unified-section");
  settingsSec.append(makeElement("h3", "", "全局混音与配乐"));
  const grid = makeElement("div", "unified-grid");

  const origWrap = makeElement("label", "unified-field");
  origWrap.append(makeElement("span", "", "原片音轨"));
  const origSel = makeElement("select", "field-input");
  for (const [val, label] of [["0", "保留原声 (0 dB)"], ["-6", "压低原声 (-6 dB)"], ["-12", "轻声背景 (-12 dB)"], ["mute", "静音原声"]]) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = label;
    if ((sound.original_db === null && val === "mute") || String(sound.original_db) === val) opt.selected = true;
    origSel.append(opt);
  }
  origWrap.append(origSel);
  grid.append(origWrap);

  const musicWrap = makeElement("label", "unified-field");
  musicWrap.append(makeElement("span", "", "背景配乐风格"));
  const musicSel = makeElement("select", "field-input");
  for (const [val, label] of [["off", "无配乐"], ["warm", "温暖 (warm)"], ["mystery", "悬疑 (mystery)"], ["bright", "明快 (bright)"]]) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = label;
    if (sound.music === val) opt.selected = true;
    musicSel.append(opt);
  }
  musicWrap.append(musicSel);
  grid.append(musicWrap);

  const musicDbWrap = makeElement("label", "unified-field");
  musicDbWrap.append(makeElement("span", "", "配乐音量 (dB)"));
  const musicDbInput = makeElement("input", "field-input");
  musicDbInput.type = "number";
  musicDbInput.min = "-40";
  musicDbInput.max = "6";
  musicDbInput.step = "1";
  musicDbInput.value = String(sound.music_db ?? -16);
  musicDbWrap.append(musicDbInput);
  grid.append(musicDbWrap);

  const effectsWrap = makeElement("label", "unified-check");
  const effectsCheck = document.createElement("input");
  effectsCheck.type = "checkbox";
  effectsCheck.checked = Boolean(sound.effects);
  effectsWrap.append(effectsCheck, makeElement("span", "", "合成时自动生成场景环境音效"));
  grid.append(effectsWrap);

  const dubWrap = makeElement("label", "unified-check");
  const dubCheck = document.createElement("input");
  dubCheck.type = "checkbox";
  dubCheck.checked = Boolean(sound.enable_dubbing);
  dubWrap.append(dubCheck, makeElement("span", "", "启用本地 AISHELL-3 中文对白配音"));
  grid.append(dubWrap);

  settingsSec.append(grid);
  container.append(settingsSec);

  const voiceSec = makeElement("section", "master-summary unified-section");
  voiceSec.append(makeElement("h3", "", "角色声线与试听"));
  const voiceInputs = {};
  const audioPreview = document.createElement("audio");
  audioPreview.controls = true;
  audioPreview.hidden = true;
  if (characters.length === 0) {
    voiceSec.append(makeElement("p", "field-hint", "暂无角色。生成分镜后可为每个角色分配本地声线 ID（0–173）。"));
  } else {
    for (const ch of characters) {
      const row = makeElement("div", "unified-bind-row");
      row.append(makeElement("strong", "", `${asText(ch.name, ch.id)} (${ch.id})`));
      const sidInput = makeElement("input", "field-input");
      sidInput.type = "number";
      sidInput.min = "0";
      sidInput.max = "173";
      sidInput.value = String(sound.voices?.[ch.id] ?? 1);
      voiceInputs[ch.id] = sidInput;
      const previewBtn = makeButton("试听声线", "button button--secondary", async () => {
        setFormStatus(status, `正在合成 ${asText(ch.name, ch.id)} 试听语音…`);
        try {
          const resp = await fetch("/api/studio/voice", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text: `你好，我是${asText(ch.name, ch.id)}。`,
              voice: Number(sidInput.value) || 1,
              emotion: "calm",
            }),
          });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${resp.status}`);
          }
          const blob = await resp.blob();
          audioPreview.src = URL.createObjectURL(blob);
          audioPreview.hidden = false;
          void audioPreview.play().catch(() => {});
          setFormStatus(status, "试听语音已生成。", "success");
        } catch (error) {
          setFormStatus(status, `试听失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
        }
      });
      row.append(sidInput, previewBtn);
      voiceSec.append(row);
    }
  }
  voiceSec.append(audioPreview);
  container.append(voiceSec);

  const actions = makeElement("div", "form-actions");
  const saveSoundBtn = makeButton("保存声音配置", "button button--primary", async () => {
    setFormStatus(status, "正在保存声音配置…");
    const voices = {};
    for (const [id, input] of Object.entries(voiceInputs)) {
      voices[id] = Math.max(0, Math.min(173, Number(input.value) || 1));
    }
    try {
      const payload = await apiRequest(`/api/projects/${encodeURIComponent(currentProjectId)}`, {
        method: "PATCH",
        body: JSON.stringify({
          base_revision: currentProject.revision,
          changes: {
            sound: {
              original_db: origSel.value === "mute" ? null : Number(origSel.value),
              voices,
              music: musicSel.value,
              music_db: Number(musicDbInput.value),
              effects: effectsCheck.checked,
              enable_dubbing: dubCheck.checked,
            },
          },
        }),
      });
      adoptProject(projectFromPayload(payload));
      setFormStatus(status, "声音配置已保存。", "success");
    } catch (error) {
      setFormStatus(status, `保存失败：${error instanceof Error ? error.message : "未知错误"}`, "error");
    }
  });
  actions.append(saveSoundBtn);
  container.append(actions);
  panel.replaceChildren(container);
}

function updateMasterControls() {
  const button = document.getElementById("mix-project");
  if (!button || !currentProject) return;
  const readiness = getMasterReadiness();
  const active = isJobActive();
  const busy = isWorkspaceBusy();
  const unsaved = hasUnsavedProjectEdits();
  button.disabled = active || busy || unsaved || !readiness.ready;
  button.title = active
    ? "项目任务运行中，请等待完成。"
    : (busy
      ? "正在提交操作，请稍候。"
      : (unsaved
        ? "请先保存剧本、镜头设计和制作提示词。"
        : (!readiness.ready
          ? "每个镜头都需要当前提示词和当前已接受版本，且结果不能过期。"
          : "手动启动一次成片合成任务；不会自动生成、接受或重拍。")));
}

async function startMix() {
  if (!currentProject || isWorkspaceBusy() || isJobActive()) return;
  const status = document.getElementById("script-status");
  if (hasUnsavedProjectEdits()) {
    setFormStatus(status, "请先保存剧本、镜头设计和制作提示词，再合成成片。", "error");
    return;
  }
  const readiness = getMasterReadiness();
  if (!readiness.ready) {
    setFormStatus(status, "合成需要至少一个镜头，并且每个镜头都有当前提示词和当前已接受版本，结果未过期。", "error");
    updateMasterControls();
    return;
  }

  const projectId = currentProjectId;
  mixing = true;
  setFormStatus(status, "正在提交成片合成任务…");
  updateEditorControls();
  try {
    const payload = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}/mix`, {
      method: "POST",
    });
    if (projectId !== currentProjectId) return;
    const body = record(payload);
    const job = body ? record(body.job) : null;
    if (!job || typeof job.id !== "string" || !job.id) {
      throw new Error("成片合成任务接口返回格式不正确。");
    }
    currentProject.active_job = job;
    updateWorkspaceHeader();
    setFormStatus(
      document.getElementById("script-status"),
      "成片合成任务已提交；请等待任务完成，不要重复提交。不会自动生成、接受或重拍镜头。",
      "success",
    );
    announce("成片合成任务已提交。每 2 秒刷新一次状态。");
    startJobPolling();
  } catch (error) {
    showProjectError(error, document.getElementById("script-status"));
  } finally {
    mixing = false;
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
      productionDrafts.clear();
      productionSyncWarnings.clear();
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
      if (activeTab === "production") renderProductionTab(tabPanels.get("production"));
      if (activeTab === "master") renderMasterTab(tabPanels.get("master"));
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
  if (!force && (scriptDirty || hasDirtyShots() || hasDirtyProduction())
      && !window.confirm("放弃未保存的剧本、镜头和制作提示词修改并重新加载项目？")) return;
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
  savingProductionShotId = "";
  generatingShotId = "";
  acceptingAttemptKey = "";
  mixing = false;
  chatSending = false;
  chatApplying = false;
  pendingChat = null;
  shotDrafts.clear();
  shotSyncWarnings.clear();
  shotForms.clear();
  productionDrafts.clear();
  productionSyncWarnings.clear();
  productionForms.clear();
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
