"use strict";

document.title = "Realizer · 任务中心";

const taskList = document.getElementById("task-list");
const taskState = document.getElementById("task-state");
const taskErrors = document.getElementById("task-errors");
const taskErrorList = document.getElementById("task-error-list");
const refreshButton = document.getElementById("refresh");
let loading = false;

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
  if (rejected > 0) shots += ` · ${rejected} 个未通过`;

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

refreshButton.addEventListener("click", loadTasks);
void loadTasks();
