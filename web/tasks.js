"use strict";

document.title = "Realizer · 任务中心";

const taskList = document.getElementById("task-list");
const taskState = document.getElementById("task-state");
const taskErrors = document.getElementById("task-errors");
const taskErrorList = document.getElementById("task-error-list");
const refreshButton = document.getElementById("refresh");
const app = document.getElementById("app");
const detailTabs = [
  { id: "overview", label: "总览" },
  { id: "shots", label: "镜头设计" },
  { id: "prompts", label: "视频提示词" },
  { id: "results", label: "生成结果" },
  { id: "calls", label: "Agent 调用" },
];
const detailTabButtons = new Map();
const detailPanels = new Map();
let currentDetail = null;
let currentDetailId = "";
let pageSize = 3;
let loading = false;
let callsRequestGeneration = 0;

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function asText(value, fallback = "—") {
  if (typeof value === "string" && value.trim()) return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function finiteNumber(value) {
  if (value === null || value === undefined || value === "" || typeof value === "boolean") {
    return null;
  }
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function countValue(value) {
  const number = finiteNumber(value);
  return number === null ? 0 : Math.max(0, number);
}

function formatCreatedAt(value) {
  const seconds = finiteNumber(value);
  if (seconds === null || seconds <= 0) return "未知";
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

function formatAverageScore(value) {
  const score = finiteNumber(value);
  return score === null ? "—" : score.toFixed(1);
}

function statusTone(status) {
  if (["complete", "completed", "accepted", "ready"].includes(status)) {
    return "is-success";
  }
  if (["failed", "rejected", "error"].includes(status)) return "is-danger";
  if (["needs_retake", "stopped", "unknown"].includes(status)) return "is-warning";
  return "is-progress";
}

function sameOriginMediaUrl(value) {
  if (typeof value !== "string" || !value.startsWith("/api/film-tasks/")) return null;
  try {
    const url = new URL(value, window.location.origin);
    return url.origin === window.location.origin ? url.href : null;
  } catch (_error) {
    return null;
  }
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
  const item = makeElement("div", "task-stat");
  item.append(
    makeElement("dt", "", label),
    makeElement("dd", "", value),
  );
  return item;
}

function createTaskCard(task) {
  if (!task || typeof task !== "object" || Array.isArray(task)) return null;
  const id = asText(task.id, "").trim();
  if (!id) return null;

  const title = asText(task.title, id);
  const status = asText(task.status, "unknown");
  const card = makeElement("a", "task-card");
  card.href = `/tasks/${encodeURIComponent(id)}`;

  const media = makeElement("div", "task-card-media");
  const coverUrl = sameOriginMediaUrl(task.cover_url);
  if (coverUrl) {
    const image = makeElement("img", "task-card-cover");
    image.src = coverUrl;
    image.alt = `${title} 封面`;
    image.loading = "lazy";
    image.addEventListener("error", () => image.replaceWith(coverPlaceholder()), { once: true });
    media.append(image);
  } else {
    media.append(coverPlaceholder());
  }

  const body = makeElement("div", "task-card-body");
  const heading = makeElement("div", "task-card-heading");
  const badge = makeElement("span", `status-badge ${statusTone(status)}`, status);
  heading.append(makeElement("h3", "", title), badge);

  const accepted = countValue(task.accepted_count);
  const rejected = countValue(task.rejected_count);
  const total = countValue(task.shot_count);
  let shots = `${accepted} / ${total} 已接受`;
  if (rejected > 0) shots += ` · ${rejected} 个未通过/失败`;

  const stats = makeElement("dl", "task-stats");
  stats.append(
    makeStat("创建时间", formatCreatedAt(task.created_at)),
    makeStat("镜头", shots),
    makeStat("平均分", formatAverageScore(task.average_score)),
  );

  const provider = asText(task.provider, "未知");
  const reviewMethod = asText(task.review_method, "legacy");
  const providerLine = makeElement(
    "p",
    "task-provider",
    `provider: ${provider} · review: ${reviewMethod}`,
  );
  const excerpt = makeElement(
    "p",
    "task-excerpt",
    asText(task.script_excerpt, "暂无剧本摘要。"),
  );
  const callToAction = makeElement("span", "task-card-cta", "查看任务 →");

  body.append(heading, stats, providerLine, excerpt, callToAction);
  card.append(media, body);
  return card;
}

function renderTasks(tasks) {
  const fragment = document.createDocumentFragment();
  let count = 0;
  for (const task of tasks) {
    const card = createTaskCard(task);
    if (card) {
      fragment.append(card);
      count += 1;
    }
  }
  taskList.replaceChildren(fragment);
  return count;
}

function renderLoadErrors(errors) {
  const fragment = document.createDocumentFragment();
  let count = 0;
  for (const entry of errors) {
    const isRecord = entry && typeof entry === "object" && !Array.isArray(entry);
    const id = isRecord ? asText(entry.id, "未知任务") : "任务读取错误";
    const message = isRecord ? asText(entry.error, "无法读取 report.json") : asText(entry, "无法读取任务");
    const item = makeElement("li");
    item.append(makeElement("strong", "", `${id}：`), makeElement("span", "", message));
    fragment.append(item);
    count += 1;
  }
  taskErrorList.replaceChildren(fragment);
  taskErrors.hidden = count === 0;
  return count;
}

function showState(title, detail, tone) {
  taskState.className = `state state--${tone}`;
  taskState.replaceChildren(
    makeElement("p", "state-title", title),
    makeElement("p", "state-detail", detail),
  );
  taskState.hidden = false;
}

function setBusy(busy) {
  refreshButton.disabled = busy;
  refreshButton.textContent = busy ? "刷新中…" : "刷新";
  taskList.setAttribute("aria-busy", String(busy));
}

async function fetchTasks() {
  const response = await fetch("/api/film-tasks", {
    headers: { Accept: "application/json" },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload && typeof payload === "object" ? payload.detail : null;
    throw new Error(asText(detail, `HTTP ${response.status}`));
  }
  if (!payload || typeof payload !== "object" || !Array.isArray(payload.tasks)) {
    throw new Error("任务接口返回格式不正确。");
  }
  return {
    tasks: payload.tasks,
    errors: Array.isArray(payload.errors) ? payload.errors : [],
  };
}

async function loadTasks() {
  if (loading) return;
  loading = true;
  setBusy(true);
  taskList.replaceChildren();
  taskErrors.hidden = true;
  taskErrorList.replaceChildren();
  showState("正在加载任务…", "正在读取 Agent Film 任务。", "loading");

  try {
    const payload = await fetchTasks();
    const errorCount = renderLoadErrors(payload.errors);
    const taskCount = renderTasks(payload.tasks);
    if (taskCount === 0) {
      showState(
        errorCount ? "暂无可用任务" : "暂无任务",
        errorCount ? "请查看上方读取错误，修复后点击刷新。" : "Agent Film 运行完成后会出现在这里。",
        "empty",
      );
    } else {
      taskState.hidden = true;
      taskState.replaceChildren();
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : asText(error, "未知错误");
    taskList.replaceChildren();
    showState("任务加载失败", `${message} 请点击“刷新”重试。`, "error");
  } finally {
    loading = false;
    setBusy(false);
  }
}

function detailTaskIdFromPath(pathname) {
  const match = /^\/tasks\/([^/]+)\/?$/.exec(pathname);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch (_error) {
    return match[1];
  }
}

function makeBackLink() {
  const link = makeElement("a", "back-link", "← 返回任务列表");
  link.href = "/tasks";
  return link;
}

function renderDetailMessage(title, detail, tone) {
  const section = makeElement("section", "task-center detail-state-page");
  const state = makeElement("div", `state state--${tone}`);
  state.setAttribute("role", tone === "error" ? "alert" : "status");
  state.setAttribute("aria-live", "polite");
  state.append(
    makeElement("p", "state-title", title),
    makeElement("p", "state-detail", detail),
  );
  section.append(makeBackLink(), state);
  app.replaceChildren(section);
}

async function fetchTaskDetail(taskId) {
  const response = await fetch(`/api/film-tasks/${encodeURIComponent(taskId)}`, {
    headers: { Accept: "application/json" },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const message = payload && typeof payload === "object" ? payload.detail : null;
    const error = new Error(asText(message, `HTTP ${response.status}`));
    error.status = response.status;
    throw error;
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("任务详情接口返回格式不正确。");
  }
  return payload;
}

function makeDetailMetaItem(label, value, className = "") {
  const item = makeElement("div", `detail-meta-item ${className}`.trim());
  item.append(makeElement("dt", "", label), makeElement("dd", "", value));
  return item;
}

function renderDetailHeader(detail) {
  const header = makeElement("header", "task-detail-header");
  const title = asText(detail.title, currentDetailId);
  const status = asText(detail.status, "unknown");
  const titleRow = makeElement("div", "task-detail-title-row");
  titleRow.append(
    makeElement("h2", "", title),
    makeElement("span", `status-badge ${statusTone(status)}`, status),
  );

  const heading = makeElement("div", "task-detail-heading");
  heading.setAttribute("id", "task-detail-title");
  heading.append(makeElement("p", "eyebrow", "AGENT FILM TASK"), titleRow);

  const metadata = makeElement("dl", "detail-meta");
  metadata.append(
    makeDetailMetaItem("任务 ID", currentDetailId, "is-monospace"),
    makeDetailMetaItem("创建时间", formatCreatedAt(detail.created_at)),
    makeDetailMetaItem("Provider", asText(detail.provider, "未知"), "is-monospace"),
    makeDetailMetaItem("Review 方法", asText(detail.review_method, "legacy"), "is-monospace"),
  );
  header.append(makeBackLink(), heading, metadata);
  return header;
}

function renderDetailTabs() {
  detailTabButtons.clear();
  detailPanels.clear();
  const fragment = document.createDocumentFragment();
  const tabs = makeElement("div", "tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "任务详情标签");

  detailTabs.forEach((tab, index) => {
    const button = makeElement("button", "tab", tab.label);
    button.type = "button";
    button.id = `tab-${tab.id}`;
    button.setAttribute("role", "tab");
    button.setAttribute("aria-controls", `panel-${tab.id}`);
    button.addEventListener("click", () => navigateDetail(tab.id, 1));
    button.addEventListener("keydown", (event) => handleDetailTabKeydown(event, index));
    detailTabButtons.set(tab.id, button);
    tabs.append(button);

    const panel = makeElement("section", "detail-panel");
    panel.id = `panel-${tab.id}`;
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", button.id);
    panel.tabIndex = 0;
    panel.hidden = true;
    detailPanels.set(tab.id, panel);
    fragment.append(panel);
  });

  return { tabs, panels: fragment };
}

function handleDetailTabKeydown(event, index) {
  let nextIndex = null;
  if (event.key === "ArrowRight") nextIndex = (index + 1) % detailTabs.length;
  if (event.key === "ArrowLeft") nextIndex = (index - 1 + detailTabs.length) % detailTabs.length;
  if (event.key === "Home") nextIndex = 0;
  if (event.key === "End") nextIndex = detailTabs.length - 1;
  if (nextIndex === null) return;

  event.preventDefault();
  const nextTab = detailTabs[nextIndex];
  navigateDetail(nextTab.id, 1);
  detailTabButtons.get(nextTab.id).focus();
}

function clampShotPage(value, totalPages) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 1;
  return Math.min(totalPages, Math.max(1, Math.trunc(number)));
}

function navigateDetail(tab, page) {
  const params = new URLSearchParams(window.location.search);
  const url = new URL(window.location.href);
  params.set("tab", tab);
  if (tab === "shots") {
    params.set("page", String(page));
    params.set("page_size", String(pageSize));
  } else {
    params.delete("page");
    params.delete("page_size");
  }
  url.search = params.toString();
  history.pushState({ tab, page, pageSize }, "", url);
  renderDetailFromUrl();
}

function validShots(detail) {
  if (!Array.isArray(detail.shots)) return [];
  return detail.shots.filter(
    (shot) => shot && typeof shot === "object" && !Array.isArray(shot),
  );
}

function renderDetailFromUrl() {
  if (!currentDetail) return;

  const params = new URLSearchParams(window.location.search);
  const requestedTab = params.get("tab");
  const tab = detailTabs.some((entry) => entry.id === requestedTab) ? requestedTab : "overview";
  const shots = validShots(currentDetail);
  let totalPages = 1;
  let page = 1;
  let shouldCanonicalize = requestedTab !== null && requestedTab !== tab;

  if (requestedTab !== null && requestedTab !== tab) params.set("tab", tab);
  if (tab === "shots") {
    const requestedPageSize = params.get("page_size");
    pageSize = requestedPageSize === "6" ? 6 : 3;
    if (requestedPageSize !== String(pageSize)) {
      params.set("page_size", String(pageSize));
      shouldCanonicalize = true;
    }
    totalPages = Math.max(1, Math.ceil(shots.length / pageSize));
    const requestedPage = params.get("page");
    page = clampShotPage(requestedPage, totalPages);
    if (requestedPage !== String(page)) {
      params.set("page", String(page));
      shouldCanonicalize = true;
    }
  } else if (params.has("page") || params.has("page_size")) {
    params.delete("page");
    params.delete("page_size");
    shouldCanonicalize = true;
  }

  if (shouldCanonicalize) {
    const url = new URL(window.location.href);
    url.search = params.toString();
    history.replaceState({ tab, page, pageSize }, "", url);
  }

  for (const entry of detailTabs) {
    const selected = entry.id === tab;
    const button = detailTabButtons.get(entry.id);
    const panel = detailPanels.get(entry.id);
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  }

  const activePanel = detailPanels.get(tab);
  if (tab !== "calls") callsRequestGeneration += 1;
  if (tab === "overview") {
    renderOverview(currentDetail, activePanel);
  } else if (tab === "shots") {
    renderShots(currentDetail, activePanel, page, totalPages);
  } else if (tab === "prompts") {
    renderPrompts(currentDetail, activePanel);
  } else if (tab === "results") {
    renderResults(currentDetail, activePanel);
  } else if (tab === "calls") {
    void renderCalls(currentDetail, activePanel);
  }
}

function makeOverviewSection(title) {
  const section = makeElement("section", "overview-section");
  section.append(makeElement("h3", "detail-section-title", title));
  return section;
}

function listText(value) {
  const entries = Array.isArray(value) ? value : [value];
  return entries
    .map((entry) => {
      if (entry && typeof entry === "object" && !Array.isArray(entry)) {
        return asText(entry.name ?? entry.text ?? entry.id, "");
      }
      return asText(entry, "");
    })
    .filter(Boolean)
    .join("\n");
}

function formatDuration(value) {
  const duration = finiteNumber(value);
  return duration === null ? asText(value) : `${duration} 秒`;
}

function metadataEntries(value) {
  if (!Array.isArray(value)) return [];
  return value.filter((entry) => typeof entry === "string"
    || (entry && typeof entry === "object" && !Array.isArray(entry)));
}

function renderCharacterCards(container, characters) {
  characters = metadataEntries(characters);
  if (characters.length === 0) {
    container.append(makeElement("p", "detail-empty", "暂无角色信息。"));
    return;
  }
  const grid = makeElement("div", "character-grid");
  characters.forEach((character, index) => {
    const card = makeElement("article", "character-card");
    if (typeof character === "string") {
      card.append(makeElement("h4", "", character));
    } else {
      const name = asText(character.name ?? character.id, `角色 ${index + 1}`);
      card.append(makeElement("h4", "", name));
      const fields = [
        ["ID", character.id],
        ["性别", character.gender],
        ["外貌", character.appearance],
        ["描述", character.description],
      ];
      for (const [label, value] of fields) {
        const text = asText(value, "");
        if (text) card.append(makeElement("p", "character-detail", `${label}：${text}`));
      }
    }
    grid.append(card);
  });
  container.append(grid);
}

function renderSceneCards(container, scenes) {
  scenes = metadataEntries(scenes);
  if (scenes.length === 0) {
    container.append(makeElement("p", "detail-empty", "暂无场景信息。"));
    return;
  }
  const grid = makeElement("div", "scene-grid");
  scenes.forEach((scene, index) => {
    const card = makeElement("article", "scene-card");
    if (typeof scene === "string") {
      card.append(makeElement("h4", "", scene));
    } else {
      const heading = asText(scene.heading ?? scene.title, `场景 ${index + 1}`);
      card.append(makeElement("h4", "", heading));
      const location = asText(scene.location, "");
      if (location) card.append(makeElement("p", "scene-location", location));
      if (Array.isArray(scene.shots)) {
        card.append(makeElement("p", "scene-shot-count", `${scene.shots.length} 个镜头`));
      }
    }
    grid.append(card);
  });
  container.append(grid);
}

function playbackSources(sourceList, primaryValue) {
  const sources = [];
  const seen = new Set();
  const primaryUrl = sameOriginMediaUrl(primaryValue);
  if (primaryUrl) {
    sources.push({ label: "原版", url: primaryUrl });
    seen.add(primaryUrl);
  }
  if (!Array.isArray(sourceList)) return sources;

  for (const source of sourceList) {
    if (!source || typeof source !== "object" || Array.isArray(source)) continue;
    const url = sameOriginMediaUrl(source.url);
    if (!url || seen.has(url)) continue;
    sources.push({
      label: asText(source.label, sources.length === 0 ? "原版" : "兼容版"),
      url,
    });
    seen.add(url);
  }
  return sources;
}

function createVideoPlayer(sources, label, posterValue, videoClass) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  const player = makeElement("div", "media-player");
  const video = makeElement("video", videoClass);
  video.controls = true;
  video.preload = "metadata";
  video.playsInline = true;
  video.setAttribute("aria-label", label);
  const posterUrl = sameOriginMediaUrl(posterValue);
  if (posterUrl) video.poster = posterUrl;

  const controls = makeElement("div", "media-source-controls");
  const sourceLabel = makeElement("label", "media-source-label");
  const select = makeElement("select", "media-source-select");
  select.setAttribute("aria-label", `${label} 播放来源`);
  sources.forEach((source, index) => {
    const option = makeElement("option", "", source.label);
    option.value = String(index);
    select.append(option);
  });
  sourceLabel.append(makeElement("span", "", "播放来源"), select);
  const status = makeElement("p", "media-playback-status", `当前来源：${sources[0].label}`);
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.setAttribute("aria-atomic", "true");
  controls.append(sourceLabel);
  player.append(video, controls, status);

  let currentIndex = 0;
  function selectSource(index, message) {
    currentIndex = index;
    select.value = String(index);
    video.src = sources[index].url;
    video.load();
    status.textContent = message || `当前来源：${sources[index].label}`;
  }

  select.addEventListener("change", () => {
    const index = Number(select.value);
    if (Number.isInteger(index) && index >= 0 && index < sources.length) {
      selectSource(index, `已切换至${sources[index].label}。`);
    }
  });
  video.addEventListener("error", () => {
    const failedLabel = sources[currentIndex].label;
    if (currentIndex + 1 < sources.length) {
      const nextIndex = currentIndex + 1;
      selectSource(nextIndex, `${failedLabel} 播放失败，已切换至${sources[nextIndex].label}。`);
      const playAttempt = video.play();
      if (playAttempt && typeof playAttempt.catch === "function") {
        playAttempt.catch(() => {});
      }
    } else {
      status.textContent = `${failedLabel} 播放失败；没有更多可用来源。`;
    }
  });
  video.src = sources[0].url;
  return player;
}

function renderMaster(container, master, title) {
  const record = master && typeof master === "object" && !Array.isArray(master) ? master : null;
  if (!record) {
    container.append(makeElement("p", "detail-empty", "暂无成片。"));
    return;
  }

  const card = makeElement("div", "master-card");
  const posterUrl = sameOriginMediaUrl(record.poster_url);
  const sources = playbackSources(master.sources, master.url);
  const player = createVideoPlayer(sources, `${title} 成片`, record.poster_url, "master-video");
  if (player) {
    card.append(player);
  } else if (posterUrl) {
    const image = makeElement("img", "master-poster");
    image.src = posterUrl;
    image.alt = `${title} 成片封面`;
    card.append(image);
  } else {
    card.append(makeElement("p", "detail-empty", "暂无可播放的成片媒体。"));
  }

  const facts = [];
  if (finiteNumber(record.duration_s) !== null) {
    facts.push(`时长：${formatDuration(record.duration_s)}`);
  }
  if (typeof record.passed === "boolean") facts.push(record.passed ? "检查通过" : "检查未通过");
  if (facts.length > 0) card.append(makeElement("p", "master-facts", facts.join(" · ")));
  const statusNote = asText(record.status_note, "");
  if (statusNote) card.append(makeElement("p", "master-note", statusNote));
  container.append(card);
}

function renderOverview(detail, panel) {
  const fragment = document.createDocumentFragment();
  const status = asText(detail.status, "unknown");
  if (status !== "complete") {
    fragment.append(
      makeElement(
        "div",
        "detail-warning",
        `任务状态为 ${status}，剧本、镜头与成片可能尚未完成。`,
      ),
    );
  }

  const shots = validShots(detail);
  const scenePlan = detail.scene_plan && typeof detail.scene_plan === "object" && !Array.isArray(detail.scene_plan)
    ? detail.scene_plan
    : {};
  const characters = Array.isArray(scenePlan.characters) ? scenePlan.characters : [];
  const scenes = Array.isArray(scenePlan.scenes) ? scenePlan.scenes : [];
  const accepted = shots.filter(
    (shot) => shot.accepted === true || shot.status === "accepted",
  ).length;

  const runStats = makeOverviewSection("运行概况");
  const stats = makeElement("dl", "overview-stats");
  stats.append(
    makeStat("镜头总数", String(shots.length)),
    makeStat("已接受镜头", String(accepted)),
    makeStat("场景数", String(scenes.length)),
    makeStat("成片时长", detail.master ? formatDuration(detail.master.duration_s) : "—"),
  );
  runStats.append(stats);
  fragment.append(runStats);

  const scriptSection = makeOverviewSection("完整剧本");
  scriptSection.append(makeElement("pre", "script-panel", asText(detail.script, "暂无剧本。")));
  fragment.append(scriptSection);

  const characterSection = makeOverviewSection("角色");
  renderCharacterCards(characterSection, characters);
  fragment.append(characterSection);

  const sceneSection = makeOverviewSection("场景");
  const logline = asText(scenePlan.logline, "");
  if (logline) sceneSection.append(makeElement("p", "scene-plan-logline", logline));
  renderSceneCards(sceneSection, scenes);
  fragment.append(sceneSection);

  const masterSection = makeOverviewSection("成片预览");
  renderMaster(masterSection, detail.master, asText(detail.title, currentDetailId));
  fragment.append(masterSection);
  panel.replaceChildren(fragment);
}

function makeShotFact(label, value) {
  const item = makeElement("div", "shot-fact");
  item.append(makeElement("dt", "", label), makeElement("dd", "", value));
  return item;
}

function makeShotTextSection(label, value) {
  const section = makeElement("section", "shot-text-section");
  section.append(
    makeElement("h4", "", label),
    makeElement("p", "shot-text", asText(value, "—")),
  );
  return section;
}

function createShotCard(shot, absoluteIndex) {
  const card = makeElement("article", "shot-card");
  const headingId = `shot-heading-${absoluteIndex + 1}`;
  card.setAttribute("aria-labelledby", headingId);
  const shotId = asText(shot.shot_id, `镜头 ${asText(shot.index, String(absoluteIndex + 1))}`);
  const status = asText(shot.status, "unknown");
  const heading = makeElement("h3", "", shotId);
  heading.id = headingId;
  const header = makeElement("header", "shot-card-header");
  header.append(
    heading,
    makeElement("span", `status-badge ${statusTone(status)}`, status),
  );
  card.append(header);

  const sceneHeading = asText(shot.scene_heading, "未命名场景");
  const sceneIndex = asText(shot.scene_index, "");
  card.append(
    makeElement(
      "p",
      "shot-scene",
      sceneIndex ? `场景 ${sceneIndex} · ${sceneHeading}` : sceneHeading,
    ),
  );

  const facts = makeElement("dl", "shot-facts");
  facts.append(
    makeShotFact("时长", formatDuration(shot.duration ?? shot.plan?.duration)),
    makeShotFact("连续性", asText(shot.continuity)),
    makeShotFact("承接镜头", asText(shot.from_shot)),
    makeShotFact("角色", listText(shot.characters) || "—"),
  );
  card.append(facts);

  const designGrid = makeElement("div", "shot-detail-grid");
  designGrid.append(
    makeShotTextSection("节拍", shot.beat),
    makeShotTextSection("镜头设计", shot.shot_design),
    makeShotTextSection("提示词摘要", shot.prompt_brief),
    makeShotTextSection("对白", listText(shot.dialogue)),
    makeShotTextSection("屏幕文字", listText(shot.screen_text)),
  );
  card.append(designGrid);

  const storyboard = makeElement("details", "shot-storyboard");
  storyboard.append(
    makeElement("summary", "", "分镜提示词"),
    makeElement("pre", "", asText(shot.storyboard_prompt, "暂无分镜提示词。")),
  );
  card.append(storyboard);
  return card;
}

function makePageButton(label, targetPage, disabled) {
  const button = makeElement("button", "page-button", label);
  button.type = "button";
  button.disabled = disabled;
  button.addEventListener("click", () => navigateDetail("shots", targetPage));
  return button;
}

function renderShots(detail, panel, page, totalPages) {
  const shots = validShots(detail);
  const fragment = document.createDocumentFragment();
  const toolbar = makeElement("div", "shots-toolbar");
  const count = makeElement("p", "shot-count", `共 ${shots.length} 个镜头`);
  const pageSizeControl = makeElement("div", "page-size-control");
  const label = makeElement("label", "", "每页");
  label.htmlFor = "shot-page-size";
  const select = makeElement("select");
  select.id = "shot-page-size";
  select.setAttribute("aria-label", "每页镜头数");
  for (const size of [3, 6]) {
    const option = makeElement("option", "", String(size));
    option.value = String(size);
    select.append(option);
  }
  select.value = String(pageSize);
  select.addEventListener("change", () => {
    pageSize = Number(select.value) === 6 ? 6 : 3;
    navigateDetail("shots", 1);
  });
  pageSizeControl.append(label, select, makeElement("span", "", "个镜头"));
  toolbar.append(count, pageSizeControl);
  fragment.append(toolbar);

  const pageShots = shots.slice((page - 1) * pageSize, page * pageSize);
  if (pageShots.length === 0) {
    fragment.append(makeElement("p", "detail-empty", "暂无镜头设计。"));
  } else {
    const list = makeElement("div", "shot-list");
    pageShots.forEach((shot, index) => {
      list.append(createShotCard(shot, (page - 1) * pageSize + index));
    });
    fragment.append(list);
  }

  const pagination = makeElement("nav", "pagination");
  pagination.setAttribute("aria-label", "镜头设计分页");
  const empty = shots.length === 0;
  pagination.append(
    makePageButton("首页", 1, empty || page <= 1),
    makePageButton("上一页", page - 1, empty || page <= 1),
    makeElement("p", "page-label", `第 ${page} / ${totalPages} 页`),
    makePageButton("下一页", page + 1, empty || page >= totalPages),
    makePageButton("末页", totalPages, empty || page >= totalPages),
  );
  const pageLabel = pagination.querySelector(".page-label");
  pageLabel.setAttribute("aria-live", "polite");
  pageLabel.setAttribute("aria-atomic", "true");
  fragment.append(pagination);
  panel.replaceChildren(fragment);
}

function makePromptTextSection(label, value, className = "") {
  const section = makeElement("section", `prompt-text-section ${className}`.trim());
  section.append(
    makeElement("h4", "", label),
    makeElement("pre", "prompt-text", asText(value, "暂无内容。")),
  );
  return section;
}

function createPromptCard(shot, index) {
  const card = makeElement("details", "prompt-shot");
  card.open = index === 0;
  const shotId = asText(shot.shot_id, `镜头 ${index + 1}`);
  const status = asText(shot.status, "unknown");
  const summary = makeElement("summary", "prompt-shot-summary");
  const heading = makeElement("span", "prompt-shot-heading");
  heading.append(
    makeElement("strong", "", shotId),
    makeElement("span", "prompt-shot-scene", asText(shot.scene_heading, "未命名场景")),
  );
  summary.append(
    heading,
    makeElement("span", `status-badge ${statusTone(status)}`, status),
  );
  card.append(summary);

  const body = makeElement("div", "prompt-shot-body");
  const prompt = asText(shot.plan?.prompt, "");
  const primary = makeElement("section", "prompt-primary");
  const primaryHeading = makeElement("div", "prompt-primary-heading");
  const copyButton = makeElement("button", "copy-prompt-button", "复制英文提示词");
  copyButton.type = "button";
  copyButton.disabled = !prompt;
  primaryHeading.append(
    makeElement("h4", "", "最终英文提示词（已发送）"),
    copyButton,
  );
  const feedback = makeElement("p", "copy-feedback");
  feedback.setAttribute("role", "status");
  feedback.setAttribute("aria-live", "polite");
  primary.append(
    primaryHeading,
    makeElement("pre", "prompt-text prompt-text--primary", prompt || "暂无最终英文提示词。"),
    feedback,
  );
  if (prompt) {
    copyButton.addEventListener("click", async () => {
      copyButton.disabled = true;
      feedback.className = "copy-feedback";
      try {
        await navigator.clipboard.writeText(shot.plan.prompt);
        feedback.textContent = "已复制英文提示词。";
        feedback.classList.add("is-success");
      } catch (_error) {
        feedback.textContent = "复制失败，请手动选择英文提示词。";
        feedback.classList.add("is-error");
      } finally {
        copyButton.disabled = false;
      }
    });
  }
  body.append(primary);

  const facts = makeElement("dl", "shot-facts prompt-facts");
  facts.append(
    makeShotFact("模式", asText(shot.plan?.mode)),
    makeShotFact("时长", formatDuration(shot.plan?.duration ?? shot.duration)),
    makeShotFact("Seed", asText(shot.plan?.seed)),
  );
  body.append(facts);

  const promptZh = asText(shot.prompt_zh, "");
  if (promptZh) {
    body.append(makePromptTextSection("参考译文（未发送）", promptZh, "prompt-translation"));
  }
  body.append(
    makePromptTextSection("分镜提示词", shot.storyboard_prompt),
    makePromptTextSection("提示词依据（rationale）", shot.plan?.rationale),
  );
  card.append(body);
  return card;
}

function renderPrompts(detail, panel) {
  const shots = validShots(detail);
  if (shots.length === 0) {
    panel.replaceChildren(makeElement("p", "detail-empty", "暂无视频提示词。"));
    return;
  }
  const list = makeElement("div", "prompt-list");
  shots.forEach((shot, index) => list.append(createPromptCard(shot, index)));
  panel.replaceChildren(list);
}

function reviewRecord(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : null;
}

function reviewIssues(review) {
  const record = reviewRecord(review);
  if (!record) return [];
  const values = Array.isArray(record.issues) ? record.issues : [record.issues];
  return values.map((issue) => {
    if (issue && typeof issue === "object" && !Array.isArray(issue)) {
      const text = asText(
        issue.message ?? issue.description ?? issue.text ?? issue.issue ?? issue.name,
        "",
      );
      return text || JSON.stringify(issue);
    }
    return asText(issue, "");
  }).filter(Boolean);
}

function createIssuesBlock(title, review, emptyMessage, badgeText = "") {
  const block = makeElement("section", "review-block");
  const heading = makeElement("h4", "", title);
  if (badgeText) {
    const headingRow = makeElement("div", "review-block-heading");
    headingRow.append(
      heading,
      makeElement("span", "status-badge legacy-review-badge", badgeText),
    );
    block.append(headingRow);
  } else {
    block.append(heading);
  }
  const issues = reviewIssues(review);
  if (issues.length === 0) {
    block.append(makeElement("p", "review-empty", emptyMessage));
  } else {
    const list = makeElement("ul", "review-issues");
    issues.forEach((issue) => list.append(makeElement("li", "", issue)));
    block.append(list);
  }
  return block;
}

function createResultAsset(label, value, alt) {
  const figure = makeElement("figure", "result-asset");
  const url = sameOriginMediaUrl(value);
  if (url) {
    const image = makeElement("img", "result-asset-image");
    image.src = url;
    image.alt = alt;
    image.loading = "lazy";
    image.addEventListener("error", () => {
      image.replaceWith(makeElement("div", "result-asset-unavailable", "图片加载失败。"));
    }, { once: true });
    figure.append(image);
  } else {
    figure.append(makeElement("div", "result-asset-unavailable", "暂无图片。"));
  }
  figure.append(makeElement("figcaption", "", label));
  return figure;
}

function createAttemptRow(attempt, index, selectedAttempt) {
  const row = makeElement("article", "attempt-row");
  const attemptNumber = asText(attempt.attempt, String(index + 1));
  const header = makeElement("header", "attempt-row-header");
  const badges = makeElement("div", "attempt-badges");
  const isSelected = selectedAttempt !== null && selectedAttempt !== undefined
    && String(attempt.attempt) === String(selectedAttempt);
  if (isSelected) {
    row.classList.add("is-selected");
    badges.append(makeElement("span", "status-badge is-progress", "当前选中"));
  }
  if (typeof attempt.accepted === "boolean") {
    badges.append(makeElement(
      "span",
      `status-badge ${attempt.accepted ? "is-success" : "is-danger"}`,
      attempt.accepted ? "已接受" : "未接受",
    ));
  }
  header.append(makeElement("h5", "", `尝试 ${attemptNumber}`), badges);
  row.append(header);

  const review = reviewRecord(attempt.review);
  const technicalPass = typeof attempt.technical_pass === "boolean"
    ? (attempt.technical_pass ? "通过" : "未通过")
    : "—";
  const facts = makeElement("dl", "attempt-facts");
  facts.append(
    makeShotFact("Seed", asText(attempt.seed)),
    makeShotFact("评分", formatAverageScore(review?.score)),
    makeShotFact("技术检查", technicalPass),
  );
  row.append(facts);
  const task = asText(attempt.task, "");
  if (task) row.append(makeElement("p", "attempt-task", `任务：${task}`));
  const error = asText(attempt.error, "");
  if (error) row.append(makeElement("p", "attempt-error", error));
  return row;
}

function createShotResultCard(shot, index, reviewMethod = "") {
  const shotId = asText(shot.shot_id, `镜头 ${index + 1}`);
  const status = asText(shot.status, "unknown");
  const failed = status === "failed";
  const rejected = !failed && (status === "rejected" || shot.accepted === false);
  const hasAttempts = Array.isArray(shot.attempts) && shot.attempts.some(
    (attempt) => reviewRecord(attempt),
  );
  const pending = !failed && !rejected && shot.accepted !== true
    && (["planning", "running"].includes(status) || !hasAttempts);
  const stateClass = rejected ? " is-rejected" : (failed ? " is-failed" : "");
  const card = makeElement("article", `shot-result-card${stateClass}`);
  const headingId = `result-shot-heading-${index + 1}`;
  card.setAttribute("aria-labelledby", headingId);
  const heading = makeElement("h3", "", shotId);
  heading.id = headingId;
  let badgeText = status;
  if (rejected && !status.includes("未通过")) badgeText = `${status} · 未通过`;
  if (failed && !status.includes("失败")) badgeText = `${status} · 生成失败`;
  if (pending) badgeText = `${status} · 待评审`;
  const header = makeElement("header", "shot-card-header");
  header.append(
    heading,
    makeElement(
      "span",
      `status-badge ${rejected || failed ? "is-danger" : statusTone(status)}`,
      badgeText,
    ),
  );
  card.append(
    header,
    makeElement("p", "shot-scene", asText(shot.scene_heading, "未命名场景")),
  );
  if (rejected) {
    card.append(makeElement(
      "div",
      "shot-rejected-warning",
      "该镜头未通过当前评审，所选结果可能需要重新生成。",
    ));
  } else if (failed) {
    card.append(makeElement(
      "div",
      "shot-failed-warning",
      "该镜头生成或技术检查失败；这不代表当前评审未通过。",
    ));
  } else if (pending) {
    card.append(makeElement(
      "div",
      "shot-pending-warning",
      "该镜头仍在规划、生成或尚无生成尝试，尚无当前评审结论。",
    ));
  }

  const selected = reviewRecord(shot.selected);
  const mediaSection = makeElement("section", "result-media-section");
  mediaSection.append(makeElement("h4", "result-subheading", "所选镜头视频"));
  const sources = selected ? playbackSources(selected.sources, selected.clip_url) : [];
  const player = createVideoPlayer(sources, `${shotId} 所选视频`, null, "shot-result-video");
  if (player) {
    mediaSection.append(player);
  } else {
    mediaSection.append(makeElement(
      "p",
      "result-unavailable",
      "所选镜头视频不可用。",
    ));
  }
  card.append(mediaSection);

  const assets = makeElement("div", "result-asset-grid");
  assets.append(
    createResultAsset(
      "Contact sheet（接触表）",
      selected?.contact_sheet_url,
      `${shotId} 接触表`,
    ),
    createResultAsset(
      "最后一帧",
      selected?.last_frame_url || shot.last_frame_url,
      `${shotId} 最后一帧`,
    ),
  );
  card.append(assets);

  const currentReview = reviewRecord(shot.review) || reviewRecord(selected?.review);
  const selectedAttempt = shot.selected_attempt ?? selected?.attempt;
  const technicalPass = typeof selected?.technical_pass === "boolean"
    ? (selected.technical_pass ? "通过" : "未通过")
    : "—";
  const facts = makeElement("dl", "shot-facts result-facts");
  facts.append(
    makeShotFact("当前评分", formatAverageScore(currentReview?.score)),
    makeShotFact("当前状态", status),
    makeShotFact("所选尝试", asText(selectedAttempt)),
    makeShotFact("技术检查", technicalPass),
  );
  card.append(facts);
  card.append(createIssuesBlock(
    "当前评审问题",
    currentReview,
    currentReview ? "当前评审未记录问题。" : "暂无当前评审。",
    currentReview && reviewMethod === "legacy" ? "legacy · 未标记评审方法" : "",
  ));

  const oldReview = reviewRecord(shot.review_6frame);
  if (oldReview) {
    const oldReviewDetails = makeElement("details", "old-review");
    const verdict = typeof oldReview.accepted === "boolean"
      ? (oldReview.accepted ? "已接受" : "未通过")
      : "未标记结论";
    oldReviewDetails.append(
      makeElement(
        "summary",
        "",
        `旧版 6-frame 评审 · 评分 ${formatAverageScore(oldReview.score)} · ${verdict}`,
      ),
      createIssuesBlock("旧版 6-frame 评审问题", oldReview, "旧版评审未记录问题。"),
    );
    card.append(oldReviewDetails);
  }

  const attemptsSection = makeElement("section", "attempts-section");
  attemptsSection.append(makeElement("h4", "result-subheading", "生成尝试"));
  const attempts = Array.isArray(shot.attempts)
    ? shot.attempts.filter((attempt) => reviewRecord(attempt))
    : [];
  if (attempts.length === 0) {
    attemptsSection.append(makeElement("p", "attempt-empty", "暂无生成尝试记录。"));
  } else {
    const list = makeElement("div", "attempt-list");
    attempts.forEach((attempt, attemptIndex) => {
      list.append(createAttemptRow(attempt, attemptIndex, selectedAttempt));
    });
    attemptsSection.append(list);
  }
  card.append(attemptsSection);
  return card;
}

function renderResults(detail, panel) {
  const fragment = document.createDocumentFragment();
  const status = asText(detail.status, "unknown");
  if (status !== "complete") {
    fragment.append(makeElement(
      "div",
      "detail-warning master-result-warning",
      `任务状态为 ${status}，成片与镜头结果可能尚未完成。`,
    ));
  }

  const master = reviewRecord(detail.master);
  if (master?.passed === false) {
    fragment.append(makeElement(
      "div",
      "detail-warning master-result-warning master-check-warning",
      "成片检查未通过；请结合成片状态说明与镜头结果检查交付内容。",
    ));
  }

  const masterSection = makeElement("section", "results-master-section");
  masterSection.append(makeElement("h3", "detail-section-title", "成片结果"));
  renderMaster(masterSection, detail.master, asText(detail.title, currentDetailId));
  fragment.append(masterSection);

  const shots = validShots(detail);
  if (shots.length === 0) {
    fragment.append(makeElement("p", "detail-empty", "暂无镜头生成结果。"));
  } else {
    const list = makeElement("div", "shot-result-list");
    const reviewMethod = asText(detail.review_method, "legacy");
    shots.forEach((shot, index) => list.append(
      createShotResultCard(shot, index, reviewMethod),
    ));
    fragment.append(list);
  }
  panel.replaceChildren(fragment);
}

async function fetchCallJson(path) {
  const response = await fetch(path, {
    headers: { Accept: "application/json" },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const message = payload && typeof payload === "object" ? payload.detail : null;
    throw new Error(asText(message, `HTTP ${response.status}`));
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("调用记录接口返回格式不正确。");
  }
  return payload;
}

function formatCallTime(value) {
  const number = finiteNumber(value);
  if (number !== null) {
    const seconds = Math.abs(number) >= 100000000000 ? number / 1000 : number;
    return formatCreatedAt(seconds);
  }
  return asText(value, "未知");
}

function formatToolInput(value) {
  if (typeof value === "string") return value || "暂无输入。";
  if (value === undefined) return "暂无输入。";
  try {
    const formatted = JSON.stringify(value, null, 2);
    return formatted === undefined ? "输入不可显示。" : formatted;
  } catch (_error) {
    return "输入不可显示。";
  }
}

function makeCallTextSection(label, value, emptyMessage) {
  const section = makeElement("section", "prompt-text-section call-text-section");
  section.append(
    makeElement("h4", "", label),
    makeElement("pre", "prompt-text", asText(value, emptyMessage)),
  );
  return section;
}

function renderCallDetail(body, call) {
  if (!call || typeof call !== "object" || Array.isArray(call) || !Array.isArray(call.tool_calls)) {
    throw new Error("调用详情接口返回格式不正确。");
  }
  const fragment = document.createDocumentFragment();
  fragment.append(
    makeCallTextSection("用户消息", call.user_text, "暂无用户消息。"),
    makeCallTextSection("Agent 最终回复", call.final_text, "暂无最终回复。"),
  );

  const tools = makeElement("section", "prompt-text-section call-tools");
  tools.append(makeElement("h4", "", "工具调用"));
  if (call.tool_calls.length === 0) {
    tools.append(makeElement("p", "detail-empty", "无工具调用。"));
  } else {
    call.tool_calls.forEach((toolCall, index) => {
      const record = toolCall && typeof toolCall === "object" && !Array.isArray(toolCall)
        ? toolCall
        : null;
      const block = makeElement("section", "prompt-text-section call-tool");
      block.append(
        makeElement("h4", "", `${index + 1}. ${asText(record?.name, "未命名工具")}`),
        makeElement("pre", "prompt-text", formatToolInput(record ? record.input : toolCall)),
      );
      tools.append(block);
    });
  }
  fragment.append(tools);
  body.replaceChildren(fragment);
}

function createCallRow(summary, taskId) {
  if (!summary || typeof summary !== "object" || Array.isArray(summary)
      || !Number.isInteger(summary.index) || summary.index <= 0) {
    return null;
  }
  const index = summary.index;
  const row = makeElement("details", "prompt-shot call-row");
  const toggle = makeElement("summary", "prompt-shot-summary");
  const heading = makeElement("span", "prompt-shot-heading");
  heading.append(
    makeElement("strong", "", `#${index} · ${asText(summary.kind, "unknown")}`),
    makeElement("span", "prompt-shot-scene", asText(summary.title, "未命名调用")),
  );
  const toolNames = Array.isArray(summary.tool_names)
    ? summary.tool_names.map((name) => asText(name, "")).filter(Boolean).join("、")
    : "";
  const metadata = makeElement(
    "span",
    "prompt-shot-scene",
    `镜头：${asText(summary.shot_id)} · 时间：${formatCallTime(summary.time_created)} · 模型：${asText(summary.model, "未知")} · 工具：${toolNames || "无"}`,
  );
  toggle.append(heading, metadata);
  row.append(toggle);

  const body = makeElement("div", "prompt-shot-body call-detail");
  body.setAttribute("aria-live", "polite");
  row.append(body);
  let state = "idle";

  async function loadDetail() {
    if (state === "loading" || state === "loaded") return;
    state = "loading";
    body.setAttribute("aria-busy", "true");
    body.replaceChildren(makeElement("p", "detail-empty", "正在加载调用详情…"));
    try {
      const call = await fetchCallJson(
        `/api/film-tasks/${encodeURIComponent(taskId)}/calls/${index}`,
      );
      renderCallDetail(body, call);
      state = "loaded";
    } catch (error) {
      state = "error";
      const message = error instanceof Error ? error.message : asText(error, "未知错误");
      const alert = makeElement("div", "state state--error");
      alert.setAttribute("role", "alert");
      alert.append(
        makeElement("p", "state-title", "调用详情加载失败"),
        makeElement("p", "state-detail", message),
      );
      const retry = makeElement("button", "page-button call-retry", "重试");
      retry.type = "button";
      retry.addEventListener("click", () => { void loadDetail(); });
      body.replaceChildren(alert, retry);
    } finally {
      body.setAttribute("aria-busy", "false");
    }
  }

  row.addEventListener("toggle", () => {
    if (row.open) void loadDetail();
  });
  return row;
}

async function renderCalls(detail, panel) {
  const taskId = currentDetailId;
  const requestGeneration = ++callsRequestGeneration;
  panel.setAttribute("aria-busy", "true");
  const loadingState = makeElement("div", "state state--loading");
  loadingState.setAttribute("role", "status");
  loadingState.append(
    makeElement("p", "state-title", "正在加载 Agent 调用…"),
    makeElement("p", "state-detail", "正在读取调用摘要。"),
  );
  panel.replaceChildren(loadingState);

  try {
    const payload = await fetchCallJson(`/api/film-tasks/${encodeURIComponent(taskId)}/calls`);
    if (requestGeneration !== callsRequestGeneration
        || currentDetail !== detail || currentDetailId !== taskId) return;
    if (typeof payload.available !== "boolean"
        || (payload.available && !Array.isArray(payload.calls))) {
      throw new Error("调用记录接口返回格式不正确。");
    }

    const compact = detail.calls && typeof detail.calls === "object" && !Array.isArray(detail.calls)
      ? detail.calls
      : {};
    const source = asText(payload.source ?? compact.source, "");
    const note = asText(payload.note ?? compact.note, "");
    const fragment = document.createDocumentFragment();
    if (source) fragment.append(makeElement("p", "master-note", `记录来源：${source}`));
    if (note) fragment.append(makeElement("div", "detail-warning", note));

    if (!payload.available) {
      fragment.append(makeElement("p", "detail-empty", "调用记录不可用。"));
      panel.replaceChildren(fragment);
      return;
    }

    const calls = payload.calls;
    const rows = calls.map((summary) => createCallRow(summary, taskId)).filter(Boolean);
    if (rows.length < calls.length) {
      fragment.append(makeElement(
        "div",
        "detail-warning",
        `${calls.length - rows.length} 条格式不正确的调用记录已跳过。`,
      ));
    }
    fragment.append(makeElement("p", "shot-count", `共 ${rows.length} 次原始 Agent 调用`));
    if (rows.length === 0) {
      fragment.append(makeElement("p", "detail-empty", "暂无有效 Agent 调用记录。"));
    } else {
      const list = makeElement("div", "prompt-list call-list");
      rows.forEach((row) => list.append(row));
      fragment.append(list);
    }
    panel.replaceChildren(fragment);
  } catch (error) {
    if (requestGeneration !== callsRequestGeneration
        || currentDetail !== detail || currentDetailId !== taskId) return;
    const message = error instanceof Error ? error.message : asText(error, "未知错误");
    const alert = makeElement("div", "state state--error");
    alert.setAttribute("role", "alert");
    alert.append(
      makeElement("p", "state-title", "调用记录加载失败"),
      makeElement("p", "state-detail", `${message} 请点击“重试”。`),
    );
    const retry = makeElement("button", "page-button", "重试");
    retry.type = "button";
    retry.addEventListener("click", () => { void renderCalls(detail, panel); });
    panel.replaceChildren(alert, retry);
  } finally {
    if (requestGeneration === callsRequestGeneration) {
      panel.setAttribute("aria-busy", "false");
    }
  }
}

function renderTaskDetail(detail) {
  currentDetail = detail;
  currentDetailId = asText(detail.id, currentDetailId);
  const title = asText(detail.title, currentDetailId);
  document.title = `${title} · Realizer`;

  const section = makeElement("section", "task-center task-detail");
  section.setAttribute("aria-labelledby", "task-detail-title");
  const { tabs, panels } = renderDetailTabs();
  section.append(renderDetailHeader(detail), tabs, panels);
  app.replaceChildren(section);
  renderDetailFromUrl();
}

async function initializeTaskDetail(taskId) {
  currentDetail = null;
  currentDetailId = taskId;
  pageSize = 3;
  document.title = "Realizer · 任务详情";
  renderDetailMessage("正在加载任务详情…", `正在读取任务 ${taskId}。`, "loading");
  window.addEventListener("popstate", renderDetailFromUrl);

  try {
    const detail = await fetchTaskDetail(taskId);
    renderTaskDetail(detail);
  } catch (error) {
    const notFound = error instanceof Error && error.status === 404;
    const message = error instanceof Error ? error.message : asText(error, "未知错误");
    renderDetailMessage(
      notFound ? "任务不存在" : "任务加载失败",
      notFound ? `没有找到任务 ${taskId}。` : `${message} 请返回任务列表后重试。`,
      "error",
    );
  }
}

const routeTaskId = detailTaskIdFromPath(window.location.pathname);
if (routeTaskId === null) {
  refreshButton.addEventListener("click", loadTasks);
  void loadTasks();
} else {
  void initializeTaskDetail(routeTaskId);
}
