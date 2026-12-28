"use strict";
const $ = selector => document.querySelector(selector);
const panel = $("#panel");
const player = $("#player");
const video = $("#player video");
const submit = $("#submit");
const key = $("#key");
let token = "";
let featured = 0;
let films = [];
let health = { mode: "byok", llm: "MiniMax-M3.1-Flash", access_key_required: false };
const isHosted = () => health.mode === "p2" && !health.access_key_required;

async function loadHealth() {
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      if (data && typeof data === "object") health = data;
    }
  } catch {}
  if (health.mode === "p2") {
    for (const opt of [...$("#duration").options]) {
      if (Number(opt.value) < 5 || Number(opt.value) > 14) opt.remove();
    }
  }
  if (isHosted()) {
    $("#provider").hidden = true;
    $("#cost").textContent = "";
    $("#cost").hidden = true;
    const plannerHint = $("#planner > p");
    if (plannerHint) {
      plannerHint.textContent = "以画面描述为故事，自动编写分镜。选择一镜可编辑和单独生成。";
    }
    const shotHint = $("#shot > p:last-of-type");
    if (shotHint) {
      shotHint.textContent = "可选 JPG 或 PNG，每张不超过 8 MB。图片在本页保留供下次复用，运镜和焦距通过提示词引导。";
    }
    jobs.forEach(track);
  }
}
const healthReady = loadHealth();

for (const dialog of [panel, player, $("#library"), $("#guide"), $("#collectDialog")]) {
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclick = e => {
    if (e.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right ||
        e.clientY < box.top || e.clientY > box.bottom) dialog.close();
  };
}

// A VPN can make the edge country a poor proxy for actual throughput.
// Race two bounded ranges once per visit, without delaying the catalog or playback.
let preferredOrigin = "";
let probing;
function measurePlayback(film) {
  if (!film?.alternate || !film.playback || navigator.connection?.saveData || probing) return;
  const cancel = new AbortController();
  const timer = setTimeout(() => cancel.abort(), 3500);
  probing = Promise.any([film.playback, film.alternate].map(async url => {
    const response = await fetch(url, {
      signal:cancel.signal, credentials:"omit", headers:{Range:"bytes=0-65535"}
    });
    if (response.status !== 206) {
      await response.body?.cancel();
      throw Error("No byte range");
    }
    if ((await response.arrayBuffer()).byteLength !== 65536) throw Error("Incomplete range");
    return new URL(url,location.href).origin;
  })).then(origin => { preferredOrigin = origin; }).catch(() => {}).finally(() => {
    clearTimeout(timer);
    cancel.abort();
  });
}
function playbackSources(film) {
  const paths = [film.playback,film.alternate].filter(Boolean);
  if (preferredOrigin && paths.length === 2 && new URL(paths[1],location.href).origin === preferredOrigin)
    paths.reverse();
  return [...new Set([...paths,film.url])];
}

const PINS_KEY = "realizer-gallery-pins-v1";
const DELETED_KEY = "realizer-gallery-deleted-v1";
const COLLECTIONS_KEY = "realizer-gallery-collections-v1";
function loadKeyList(storageKey) {
  try {
    const raw = JSON.parse(localStorage.getItem(storageKey) || "[]");
    return Array.isArray(raw) ? raw.filter(x => typeof x === "string" && x) : [];
  } catch {
    return [];
  }
}
function saveKeyList(storageKey, list) {
  try { localStorage.setItem(storageKey, JSON.stringify(list)); } catch {}
}
function loadCollections() {
  try {
    const raw = JSON.parse(localStorage.getItem(COLLECTIONS_KEY) || "[]");
    if (!Array.isArray(raw)) return [];
    return raw
      .filter(c => c && typeof c.id === "string" && typeof c.name === "string" && c.name.trim())
      .map(c => ({
        id: c.id,
        name: c.name.trim().slice(0, 40),
        items: Array.isArray(c.items) ? [...new Set(c.items.filter(x => typeof x === "string" && x))] : [],
      }));
  } catch {
    return [];
  }
}
function saveCollections() {
  try { localStorage.setItem(COLLECTIONS_KEY, JSON.stringify(collections)); } catch {}
}
let pinnedKeys = loadKeyList(PINS_KEY);
let deletedKeys = loadKeyList(DELETED_KEY);
let collections = loadCollections();
let filmFilter = "all";
let currentFilm = null;
let collectTargetFilm = null;
let batchMode = false;
let batchAddOnlyColId = "";
let batchTargetColId = "";
const selectedKeys = new Set();
let toastTimer = null;

function targetCollectionForBatch() {
  if (!batchMode || activeCollection() || filmFilter === "trash") return null;
  const id = batchAddOnlyColId || batchTargetColId;
  return id ? (collections.find(c => c.id === id) || null) : null;
}

function isAlreadyInBatchTarget(key) {
  const col = targetCollectionForBatch();
  return Boolean(col && key && col.items.includes(key));
}

function showToast(msg) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2400);
}

function addKeysToCollection(colId, keys) {
  const col = collections.find(c => c.id === colId);
  if (!col) return 0;
  let added = 0;
  for (const k of keys) {
    if (k && !col.items.includes(k)) {
      col.items.unshift(k);
      added += 1;
    }
  }
  if (added) saveCollections();
  return added;
}

function updateBatchBar() {
  document.body.classList.toggle("batch-mode", batchMode);
  const toggle = $("#batchToggle");
  if (toggle) {
    toggle.setAttribute("aria-pressed", String(batchMode));
    toggle.textContent = batchMode ? "✓ 退出批量" : "☑ 批量整理";
  }
  const bar = $("#batchBar");
  if (!bar) return;
  bar.hidden = !batchMode;
  if (!batchMode) return;
  const count = selectedKeys.size;
  $("#batchCount").textContent = `已选 ${count} 个`;
  const sel = $("#batchColSelect");
  const prevVal = batchTargetColId || sel.value;
  sel.replaceChildren();
  for (const col of collections) {
    sel.add(new Option(`📁 ${col.name}`, col.id));
  }
  sel.add(new Option("＋ 新建合集…", "__new__"));
  if (prevVal && collections.some(c => c.id === prevVal)) {
    sel.value = prevVal;
    batchTargetColId = prevVal;
  } else if (collections.length) {
    sel.value = collections[0].id;
    batchTargetColId = collections[0].id;
  } else {
    sel.value = "__new__";
    batchTargetColId = "";
  }
  const curCol = activeCollection();
  const targetCol = targetCollectionForBatch();
  if (targetCol) {
    for (const k of [...selectedKeys]) {
      if (targetCol.items.includes(k)) selectedKeys.delete(k);
    }
  }
  const effCount = selectedKeys.size;
  $("#batchCount").textContent = batchAddOnlyColId && targetCol
    ? `加入「${targetCol.name}」· 已选 ${effCount} 个`
    : `已选 ${effCount} 个`;
  const remBtn = $("#batchRemoveCol");
  if (remBtn) {
    remBtn.hidden = !curCol;
    remBtn.disabled = effCount === 0;
  }
  const addBtn = $("#batchAddCol");
  addBtn.hidden = Boolean(curCol && !batchAddOnlyColId);
  addBtn.disabled = effCount === 0;
  addBtn.textContent = targetCol ? `加入「${targetCol.name}」` : "加入合集";
  $("#batchPin").hidden = Boolean(batchAddOnlyColId);
  $("#batchDelete").hidden = Boolean(batchAddOnlyColId);
  $("#batchPin").disabled = effCount === 0;
  $("#batchDelete").disabled = effCount === 0;
  $("#batchClear").disabled = effCount === 0;
}

function setBatchMode(enabled, targetColId = "", addOnly = false) {
  batchMode = Boolean(enabled);
  if (!batchMode) {
    selectedKeys.clear();
    batchTargetColId = "";
    batchAddOnlyColId = "";
  } else {
    batchAddOnlyColId = addOnly && targetColId ? targetColId : "";
    if (targetColId) batchTargetColId = targetColId;
  }
  updateBatchBar();
  renderFilms(false);
  renderJobs();
}

$("#batchToggle")?.addEventListener("click", () => setBatchMode(!batchMode));
$("#batchDone")?.addEventListener("click", () => {
  const returnColId = batchAddOnlyColId;
  setBatchMode(false);
  if (returnColId && collections.some(c => c.id === returnColId)) {
    filmFilter = `col:${returnColId}`;
    currentPage = 1;
    renderFilms(false);
  }
});
$("#batchClear")?.addEventListener("click", () => {
  selectedKeys.clear();
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});
$("#batchSelectPage")?.addEventListener("click", () => {
  const list = filteredFilms();
  const start = (currentPage - 1) * pageSize;
  for (const film of list.slice(start, start + pageSize)) {
    const k = filmKey(film);
    if (k && !isAlreadyInBatchTarget(k)) selectedKeys.add(k);
  }
  updateBatchBar();
  renderFilms(false);
});
$("#batchColSelect")?.addEventListener("change", (e) => {
  batchTargetColId = e.target.value === "__new__" ? "" : e.target.value;
  if (batchAddOnlyColId && batchTargetColId) batchAddOnlyColId = batchTargetColId;
  else if (e.target.value === "__new__") batchAddOnlyColId = "";
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});
$("#batchAddCol")?.addEventListener("click", () => {
  if (!selectedKeys.size) return;
  const sel = $("#batchColSelect");
  let colId = sel.value;
  if (colId === "__new__" || !collections.some(c => c.id === colId)) {
    const name = prompt("输入新合集名称：", "");
    if (!name || !name.trim()) return;
    const clean = name.trim().slice(0, 40);
    const existing = collections.find(c => c.name === clean);
    const col = existing || { id: "col_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 5), name: clean, items: [] };
    if (!existing) collections.push(col);
    saveCollections();
    colId = col.id;
    batchTargetColId = col.id;
  }
  const col = collections.find(c => c.id === colId);
  const keys = [...selectedKeys];
  const added = addKeysToCollection(colId, keys);
  showToast(added ? `已将 ${added} 个视频加入「${col.name}」` : `所选视频已在「${col.name}」中`);
  selectedKeys.clear();
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});
$("#batchRemoveCol")?.addEventListener("click", () => {
  const curCol = activeCollection();
  if (!curCol || !selectedKeys.size) return;
  const before = curCol.items.length;
  curCol.items = curCol.items.filter(k => !selectedKeys.has(k));
  saveCollections();
  showToast(`已从「${curCol.name}」移出 ${before - curCol.items.length} 个视频`);
  selectedKeys.clear();
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});
$("#batchPin")?.addEventListener("click", () => {
  if (!selectedKeys.size) return;
  let count = 0;
  for (const k of [...selectedKeys].reverse()) {
    if (!pinnedKeys.includes(k)) {
      pinnedKeys.unshift(k);
      count += 1;
    }
  }
  saveKeyList(PINS_KEY, pinnedKeys);
  showToast(count ? `已置顶 ${count} 个视频` : "所选视频均已置顶");
  selectedKeys.clear();
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});
$("#batchDelete")?.addEventListener("click", () => {
  if (!selectedKeys.size) return;
  if (!confirm(`确定删除选中的 ${selectedKeys.size} 个视频吗？展示视频可在「已删除」中恢复。`)) return;
  const jobSet = new Set(jobs.map(filmKey));
  let jobsChanged = false;
  for (const k of selectedKeys) {
    if (jobSet.has(k)) {
      jobs = jobs.filter(j => filmKey(j) !== k);
      jobsChanged = true;
    } else if (!deletedKeys.includes(k)) {
      deletedKeys.unshift(k);
    }
    pinnedKeys = pinnedKeys.filter(x => x !== k);
    for (const col of collections) col.items = col.items.filter(x => x !== k);
  }
  if (jobsChanged) saveJobs();
  saveKeyList(DELETED_KEY, deletedKeys);
  saveKeyList(PINS_KEY, pinnedKeys);
  saveCollections();
  showToast(`已删除 ${selectedKeys.size} 个视频`);
  selectedKeys.clear();
  updateBatchBar();
  renderFilms(false);
  renderJobs();
});

function filmKey(film) {
  return String(film?.id || film?.url || "");
}
const isPinned = film => pinnedKeys.includes(filmKey(film));
const isDeleted = film => deletedKeys.includes(filmKey(film));
function filmCollections(film) {
  const k = filmKey(film);
  return k ? collections.filter(c => c.items.includes(k)) : [];
}
function allKnownVideos() {
  const seen = new Set();
  const out = [];
  for (const list of [jobs.filter(j => j.status === "succeeded" && j.url), films]) {
    for (const item of list) {
      const k = filmKey(item);
      if (!k || seen.has(k)) continue;
      seen.add(k);
      out.push(item);
    }
  }
  return out;
}

function syncPlayerMarks() {
  const pinBtn = $("#pinFilm");
  const colBtn = $("#collectFilm");
  if (!pinBtn || !currentFilm) return;
  const pinned = isPinned(currentFilm);
  pinBtn.textContent = pinned ? "📌 已置顶" : "📌 置顶";
  pinBtn.classList.toggle("pin-on", pinned);
  pinBtn.setAttribute("aria-pressed", String(pinned));
  if (colBtn) {
    const cols = filmCollections(currentFilm);
    colBtn.textContent = cols.length ? `📁 合集 (${cols.length})` : "📁 合集";
    colBtn.classList.toggle("col-on", cols.length > 0);
  }
}

function togglePin(film) {
  const k = filmKey(film);
  if (!k) return;
  if (pinnedKeys.includes(k)) pinnedKeys = pinnedKeys.filter(x => x !== k);
  else pinnedKeys = [k, ...pinnedKeys];
  saveKeyList(PINS_KEY, pinnedKeys);
  syncPlayerMarks();
  renderFilms(false);
  renderJobs();
}

function deleteVideo(film) {
  const k = filmKey(film);
  if (!k) return;
  const isJob = jobs.some(j => filmKey(j) === k);
  const label = (film.title || "此视频").slice(0, 32);
  const msg = isJob
    ? `确定删除「${label}」吗？删除后将从「我的创作」中移除。`
    : `确定隐藏/删除「${label}」吗？之后可在「已删除」中随时恢复。`;
  if (!confirm(msg)) return;
  if (isJob) {
    jobs = jobs.filter(j => filmKey(j) !== k);
    saveJobs();
  } else if (!deletedKeys.includes(k)) {
    deletedKeys = [k, ...deletedKeys];
    saveKeyList(DELETED_KEY, deletedKeys);
  }
  if (pinnedKeys.includes(k)) {
    pinnedKeys = pinnedKeys.filter(x => x !== k);
    saveKeyList(PINS_KEY, pinnedKeys);
  }
  for (const col of collections) {
    col.items = col.items.filter(x => x !== k);
  }
  saveCollections();
  if (currentFilm && filmKey(currentFilm) === k && player.open) player.close();
  renderFilms(false);
  renderJobs();
}

function restoreVideo(film) {
  const k = filmKey(film);
  if (!k) return;
  deletedKeys = deletedKeys.filter(x => x !== k);
  saveKeyList(DELETED_KEY, deletedKeys);
  if (filmFilter === "trash" && !deletedKeys.length) filmFilter = "all";
  renderFilms(false);
}

function toggleFilmInCollection(colId, film) {
  const k = filmKey(film);
  const col = collections.find(c => c.id === colId);
  if (!k || !col) return;
  if (col.items.includes(k)) {
    col.items = col.items.filter(x => x !== k);
    showToast(`已从「${col.name}」移出`);
  } else {
    col.items.unshift(k);
    showToast(`已加入「${col.name}」`);
  }
  saveCollections();
  syncPlayerMarks();
  renderFilms(false);
  renderJobs();
}

function renderCollectDialog() {
  const listEl = $("#collectList");
  const film = collectTargetFilm;
  $("#collectTitle").textContent = film ? "加入合集" : "管理合集";
  $("#collectSub").textContent = film ? (film.title || "") : "创建文件夹分类管理喜欢的视频";
  $("#newCollectionForm button").textContent = film ? "新建并加入" : "新建合集";
  if (!collections.length) {
    const empty = document.createElement("p");
    empty.className = "collect-empty";
    empty.textContent = "还没有合集，请在下方输入名称新建一个文件夹。";
    listEl.replaceChildren(empty);
    return;
  }
  const k = film ? filmKey(film) : "";
  listEl.replaceChildren(...collections.map(col => {
    const label = document.createElement("label");
    label.className = "collect-row";
    if (film) {
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = col.items.includes(k);
      cb.onchange = () => {
        toggleFilmInCollection(col.id, film);
        renderCollectDialog();
      };
      label.append(cb);
    }
    const name = document.createElement("span");
    name.textContent = `📁 ${col.name}`;
    const count = document.createElement("small");
    const validCount = col.items.filter(id => !deletedKeys.includes(id)).length;
    count.textContent = `${validCount} 条`;
    label.append(name, count);
    if (!film) {
      label.onclick = () => {
        filmFilter = `col:${col.id}`;
        currentPage = 1;
        $("#collectDialog").close();
        renderFilms(false);
      };
    }
    return label;
  }));
}

function openCollectDialog(film = null) {
  collectTargetFilm = film;
  $("#newCollectionName").value = "";
  renderCollectDialog();
  $("#collectDialog").showModal();
  if (!collections.length) $("#newCollectionName").focus();
}

$("#newCollectionForm").onsubmit = (e) => {
  e.preventDefault();
  const name = $("#newCollectionName").value.trim().slice(0, 40);
  if (!name) return $("#newCollectionName").focus();
  const existing = collections.find(c => c.name === name);
  const col = existing || { id: "col_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 5), name, items: [] };
  if (!existing) collections.push(col);
  if (collectTargetFilm) {
    const k = filmKey(collectTargetFilm);
    if (k && !col.items.includes(k)) col.items.unshift(k);
  }
  saveCollections();
  $("#newCollectionName").value = "";
  syncPlayerMarks();
  renderCollectDialog();
  renderFilms(false);
  renderJobs();
};

function sortByPinned(list) {
  if (!pinnedKeys.length) return list;
  const rank = new Map(pinnedKeys.map((k, i) => [k, i]));
  return list
    .map((item, idx) => ({ item, idx, r: rank.has(filmKey(item)) ? rank.get(filmKey(item)) : Infinity }))
    .sort((a, b) => (a.r - b.r) || (a.idx - b.idx))
    .map(x => x.item);
}

function play(film) {
  currentFilm = film;
  prepareContinuation(film);
  syncPlayerMarks();
  $("#pinFilm").onclick = () => togglePin(film);
  $("#collectFilm").onclick = () => openCollectDialog(film);
  $("#deleteFilm").onclick = () => deleteVideo(film);
  $("#title").textContent = film.title;
  $("#description").textContent = film.description || "";
  $("#source").href = film.url;
  video.poster = film.poster || "";
  const quality = $("#quality");
  const sources = playbackSources(film);
  quality.hidden = sources.length < 2 || sources[0] === film.url;
  function load(index, time, autoplay) {
    const original = sources[index] === film.url;
    quality.textContent = original ? "切换流畅" : "切换原画";
    quality.onclick = () => load(original ? 0 : sources.length - 1, video.currentTime, !video.paused);
    video.onerror = () => {
      if (!player.open) return;
      if (index+1 < sources.length) load(index+1, video.currentTime || time, autoplay);
      else $("#description").textContent = "无法播放，请检查网络或视频链接是否已过期。";
    };
    video.onloadedmetadata = () => {
      if (time > 0 && time < video.duration) video.currentTime = time;
    };
    video.src = sources[index];
    if (autoplay) video.play().catch(() => {});
  }
  player.showModal();
  load(0,0,true);
  // A click can precede the probe. Only switch before the first frame arrives.
  if (probing && sources.length > 1) probing.then(() => {
    if (!player.open || video.readyState >= 2 || video.currentTime > 0 ||
        video.src !== new URL(sources[0], location.href).href) return;
    if (playbackSources(film)[0] !== sources[0]) {
      sources.splice(0,sources.length,...playbackSources(film));
      quality.hidden = sources[0] === film.url;
      load(0,0,true);
    }
  });
}
player.onclose = () => {
  currentFilm = null;
  capture?.abort();
  $("#samples img").removeAttribute("src");
  $("#review").onclick = null;
  $("#pinFilm").onclick = $("#collectFilm").onclick = $("#deleteFilm").onclick = null;
  video.onerror = video.onloadedmetadata = $("#quality").onclick = null;
  video.pause();
  video.removeAttribute("src");
  video.load();
};

function time(seconds) {
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}
function feature(index) {
  featured = (index + films.length) % films.length;
  const film = films[featured];
  $("#cover").src = film.poster;
  const [,title,version] = film.title.match(/^(.*)（([^）]+)）$/) || [null, film.title];
  $("h1").textContent = title;
  $("#meta").textContent = [version || "精选视频", film.duration_s && time(film.duration_s)].filter(Boolean).join("   ·   ");
  $("#count").textContent = (featured + 1) + " / " + films.length;
  $("#hero").hidden = false;
}
$("#prev").onclick = () => feature(featured - 1);
$("#next").onclick = () => feature(featured + 1);
$("#play").onclick = () => play(films[featured]);

let openCardMenuWrap = null;
function closeCardMenu() {
  if (!openCardMenuWrap) return;
  openCardMenuWrap.classList.remove("menu-open");
  openCardMenuWrap.querySelector(".card-menu")?.remove();
  openCardMenuWrap.querySelector(".card-more")?.setAttribute("aria-expanded", "false");
  openCardMenuWrap = null;
}
document.addEventListener("click", (e) => {
  if (openCardMenuWrap && !openCardMenuWrap.contains(e.target)) closeCardMenu();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeCardMenu();
});

function openCardMenu(wrap, film, trigger) {
  const wasSame = openCardMenuWrap === wrap;
  closeCardMenu();
  if (wasSame) return;
  const pinned = isPinned(film);
  const cols = filmCollections(film);
  const menu = document.createElement("div");
  menu.className = "card-menu";
  menu.setAttribute("role", "menu");

  const pinItem = document.createElement("button");
  pinItem.type = "button";
  pinItem.setAttribute("role", "menuitem");
  pinItem.textContent = pinned ? "📌 取消置顶" : "📌 置顶";
  pinItem.onclick = (e) => { e.stopPropagation(); closeCardMenu(); togglePin(film); };

  const colItem = document.createElement("button");
  colItem.type = "button";
  colItem.setAttribute("role", "menuitem");
  colItem.textContent = cols.length ? `📁 合集 (${cols.length})` : "📁 加入合集";
  colItem.onclick = (e) => { e.stopPropagation(); closeCardMenu(); openCollectDialog(film); };

  const delItem = document.createElement("button");
  delItem.type = "button";
  delItem.className = "danger";
  delItem.setAttribute("role", "menuitem");
  delItem.textContent = "🗑 删除";
  delItem.onclick = (e) => { e.stopPropagation(); closeCardMenu(); deleteVideo(film); };

  menu.append(pinItem, colItem, delItem);
  wrap.append(menu);
  wrap.classList.add("menu-open");
  trigger.setAttribute("aria-expanded", "true");
  openCardMenuWrap = wrap;
}

function card(film, status) {
  const button = document.createElement("button");
  button.className = "card";
  button.title = film.title;
  const thumb = document.createElement("span");
  thumb.className = "thumb";
  const title = document.createElement("span");
  title.className = "caption";
  title.textContent = film.title;
  button.append(thumb, title);
  if (status) {
    thumb.textContent = status;
    return button;
  }
  function preview() {
    const clip = document.createElement("video");
    clip.muted = true;
    clip.preload = "metadata";
    clip.playsInline = true;
    clip.src = film.url + "#t=0.1";
    thumb.prepend(clip);
  }
  if (film.poster) {
    const img = new Image();
    img.alt = "";
    img.loading = "lazy";
    img.onerror = () => {
      if (film.thumbnail && img.getAttribute("src") === film.thumbnail) img.src = film.poster;
      else img.remove();
    };
    img.src = film.thumbnail || film.poster;
    thumb.append(img);
  } else preview();
  thumb.append(document.createElement("i"));
  if (film.duration_s) {
    const badge = document.createElement("small");
    badge.textContent = time(film.duration_s);
    thumb.append(badge);
  }
  const k = filmKey(film);
  const wrap = document.createElement("div");
  const pinned = isPinned(film);
  const cols = filmCollections(film);
  const inTrash = filmFilter === "trash" && isDeleted(film);
  const selected = batchMode && !inTrash && selectedKeys.has(k);
  const alreadyInTarget = batchMode && !inTrash && isAlreadyInBatchTarget(k);
  wrap.className = "card-wrap" + (pinned || cols.length || inTrash ? " has-mark" : "") + (selected ? " selected" : "") + (alreadyInTarget ? " in-target" : "");
  if (batchMode && !inTrash) {
    if (alreadyInTarget) {
      button.disabled = true;
      button.title = "已在目标合集中";
      const badge = document.createElement("span");
      badge.className = "in-col-badge";
      badge.textContent = "已在合集";
      wrap.append(button, badge);
      return wrap;
    }
    button.onclick = () => {
      if (selectedKeys.has(k)) selectedKeys.delete(k);
      else selectedKeys.add(k);
      updateBatchBar();
      renderFilms(false);
      renderJobs();
    };
    const check = document.createElement("span");
    check.className = "select-check";
    check.textContent = "✓";
    wrap.append(button, check);
    return wrap;
  }
  button.onclick = () => play(film);
  if (!inTrash && k) {
    wrap.draggable = true;
    wrap.ondragstart = (e) => {
      wrap.classList.add("dragging");
      e.dataTransfer.effectAllowed = "copy";
      e.dataTransfer.setData("text/plain", k);
    };
    wrap.ondragend = () => wrap.classList.remove("dragging");
  }
  if (inTrash) {
    const restoreBtn = document.createElement("button");
    restoreBtn.type = "button";
    restoreBtn.className = "card-restore";
    restoreBtn.textContent = "↩ 恢复";
    restoreBtn.title = "恢复视频";
    restoreBtn.onclick = (e) => { e.stopPropagation(); restoreVideo(film); };
    wrap.append(button, restoreBtn);
    return wrap;
  }
  if (pinned) {
    const mark = document.createElement("span");
    mark.className = "card-pin-mark";
    mark.textContent = "📌 置顶";
    wrap.append(mark);
  }
  const more = document.createElement("button");
  more.type = "button";
  more.className = "card-more";
  more.textContent = "⋯";
  more.title = "更多操作";
  more.setAttribute("aria-label", "更多操作");
  more.setAttribute("aria-haspopup", "menu");
  more.setAttribute("aria-expanded", "false");
  more.onclick = (e) => { e.stopPropagation(); openCardMenu(wrap, film, more); };
  wrap.append(button, more);
  return wrap;
}

const PAGE_SIZE_KEY = "realizer-gallery-page-size";
let currentPage = Math.max(1, parseInt(new URLSearchParams(location.search).get("page") || "1", 10) || 1);
let pageSize = 24;
try {
  const savedSize = Number(localStorage.getItem(PAGE_SIZE_KEY));
  if ([16, 24, 48].includes(savedSize)) pageSize = savedSize;
} catch {}
if ($("#pageSize")) $("#pageSize").value = String(pageSize);
let searchQuery = "";
let minePage = 1;
const MINE_PAGE_SIZE = 8;

function pageItems(current, total) {
  if (total <= 7) return Array.from({ length: total }, (_, i) => i + 1);
  const out = [1];
  const start = Math.max(2, current - 1);
  const end = Math.min(total - 1, current + 1);
  if (start > 2) out.push("…");
  for (let p = start; p <= end; p += 1) out.push(p);
  if (end < total - 1) out.push("…");
  out.push(total);
  return out;
}

function renderPager(nav, page, totalPages, onChange) {
  if (!nav) return;
  if (totalPages <= 1) {
    nav.hidden = true;
    nav.replaceChildren();
    return;
  }
  nav.hidden = false;
  const nodes = [];
  const prev = document.createElement("button");
  prev.type = "button";
  prev.textContent = "‹ 上一页";
  prev.disabled = page <= 1;
  prev.onclick = () => onChange(page - 1);
  nodes.push(prev);

  for (const item of pageItems(page, totalPages)) {
    if (item === "…") {
      const gap = document.createElement("span");
      gap.className = "pager-gap";
      gap.textContent = "…";
      nodes.push(gap);
      continue;
    }
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = String(item);
    if (item === page) btn.setAttribute("aria-current", "page");
    btn.onclick = () => { if (item !== page) onChange(item); };
    nodes.push(btn);
  }

  const next = document.createElement("button");
  next.type = "button";
  next.textContent = "下一页 ›";
  next.disabled = page >= totalPages;
  next.onclick = () => onChange(page + 1);
  nodes.push(next);

  const info = document.createElement("span");
  info.className = "pager-info";
  info.textContent = `第 ${page} / ${totalPages} 页`;
  nodes.push(info);

  nav.replaceChildren(...nodes);
}

function syncPageUrl(page) {
  try {
    const url = new URL(location.href);
    if (page <= 1) url.searchParams.delete("page");
    else url.searchParams.set("page", String(page));
    history.replaceState(null, "", url.pathname + url.search + url.hash);
  } catch {}
}

function activeCollection() {
  if (!filmFilter.startsWith("col:")) return null;
  const id = filmFilter.slice(4);
  return collections.find(c => c.id === id) || null;
}

function updateFilterBar() {
  const nav = $("#filmFilter");
  const actionsEl = $("#collectionActions");
  if (!nav) return;
  const visibleFilms = films.filter(f => !isDeleted(f));
  const pinCount = visibleFilms.filter(isPinned).length;
  const trashCount = films.filter(isDeleted).length;
  const knownKeys = new Set(allKnownVideos().filter(v => !isDeleted(v)).map(filmKey));

  if (filmFilter.startsWith("col:") && !activeCollection()) filmFilter = "all";
  if (filmFilter === "trash" && !trashCount) filmFilter = "all";

  const makeTab = (key, label, extraClass = "") => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.filter = key;
    if (extraClass) btn.className = extraClass;
    btn.textContent = label;
    btn.setAttribute("aria-pressed", String(filmFilter === key));
    btn.onclick = () => {
      filmFilter = key;
      currentPage = 1;
      renderFilms(false);
    };
    return btn;
  };

  const tabs = [
    makeTab("all", "全部"),
    makeTab("pins", pinCount ? `📌 置顶 (${pinCount})` : "📌 置顶"),
  ];
  for (const col of collections) {
    const cnt = col.items.filter(k => knownKeys.has(k)).length;
    const tab = makeTab(`col:${col.id}`, cnt ? `📁 ${col.name} (${cnt})` : `📁 ${col.name}`);
    tab.ondragover = (e) => { e.preventDefault(); tab.classList.add("drop-over"); };
    tab.ondragleave = () => tab.classList.remove("drop-over");
    tab.ondrop = (e) => {
      e.preventDefault();
      tab.classList.remove("drop-over");
      const droppedKey = e.dataTransfer?.getData("text/plain");
      if (!droppedKey) return;
      const added = addKeysToCollection(col.id, [droppedKey]);
      showToast(added ? `已拖入合集「${col.name}」` : `该视频已在「${col.name}」中`);
      renderFilms(false);
      renderJobs();
    };
    tabs.push(tab);
  }
  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.className = "new-col";
  addBtn.id = "newCollectionBtn";
  addBtn.textContent = "＋ 新建合集";
  addBtn.onclick = () => openCollectDialog(null);
  addBtn.ondragover = (e) => { e.preventDefault(); addBtn.classList.add("drop-over"); };
  addBtn.ondragleave = () => addBtn.classList.remove("drop-over");
  addBtn.ondrop = (e) => {
    e.preventDefault();
    addBtn.classList.remove("drop-over");
    const droppedKey = e.dataTransfer?.getData("text/plain");
    const target = allKnownVideos().find(v => filmKey(v) === droppedKey);
    if (target) openCollectDialog(target);
  };
  tabs.push(addBtn);

  if (trashCount) {
    tabs.push(makeTab("trash", `🗑 已删除 (${trashCount})`, "trash-tab"));
  }
  nav.replaceChildren(...tabs);

  const curCol = activeCollection();
  if (curCol) {
    actionsEl.hidden = false;
    const batchAddBtn = document.createElement("button");
    batchAddBtn.type = "button";
    batchAddBtn.textContent = "＋ 批量添加视频";
    batchAddBtn.onclick = () => {
      filmFilter = "all";
      currentPage = 1;
      setBatchMode(true, curCol.id, true);
      showToast(`已自动隐藏已在「${curCol.name}」中的视频，点选剩余视频即可加入`);
    };
    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.textContent = "重命名合集";
    renameBtn.onclick = () => {
      const next = prompt("输入新的合集名称：", curCol.name);
      if (!next || !next.trim()) return;
      curCol.name = next.trim().slice(0, 40);
      saveCollections();
      renderFilms(false);
    };
    const delColBtn = document.createElement("button");
    delColBtn.type = "button";
    delColBtn.className = "danger";
    delColBtn.textContent = "删除合集";
    delColBtn.onclick = () => {
      if (!confirm(`确定删除合集「${curCol.name}」吗？（不会删除里面的视频）`)) return;
      collections = collections.filter(c => c.id !== curCol.id);
      saveCollections();
      filmFilter = "all";
      currentPage = 1;
      renderFilms(false);
      renderJobs();
    };
    actionsEl.replaceChildren(batchAddBtn, renameBtn, delColBtn);
  } else if (filmFilter === "trash" && trashCount) {
    actionsEl.hidden = false;
    const restoreAllBtn = document.createElement("button");
    restoreAllBtn.type = "button";
    restoreAllBtn.textContent = "全部恢复";
    restoreAllBtn.onclick = () => {
      deletedKeys = [];
      saveKeyList(DELETED_KEY, deletedKeys);
      filmFilter = "all";
      currentPage = 1;
      renderFilms(false);
    };
    actionsEl.replaceChildren(restoreAllBtn);
  } else {
    actionsEl.hidden = true;
    actionsEl.replaceChildren();
  }
  if (batchMode) updateBatchBar();
}

function filteredFilms() {
  const curCol = activeCollection();
  let list;
  if (filmFilter === "trash") {
    list = films.filter(isDeleted);
  } else if (curCol) {
    const byKey = new Map(allKnownVideos().filter(v => !isDeleted(v)).map(v => [filmKey(v), v]));
    list = curCol.items.map(k => byKey.get(k)).filter(Boolean);
  } else {
    list = films.filter(f => !isDeleted(f));
    if (filmFilter === "pins") list = list.filter(isPinned);
  }
  if (batchAddOnlyColId) {
    const targetCol = collections.find(c => c.id === batchAddOnlyColId);
    if (targetCol) {
      list = list.filter(f => !targetCol.items.includes(filmKey(f)));
    }
  }
  const q = searchQuery.trim().toLowerCase();
  if (q) {
    list = list.filter(f =>
      String(f.title || "").toLowerCase().includes(q) ||
      String(f.description || "").toLowerCase().includes(q)
    );
  }
  return filmFilter === "trash" ? list : sortByPinned(list);
}

function renderFilms(scrollTop = false) {
  updateFilterBar();
  const visibleTotal = films.filter(f => !isDeleted(f)).length;
  const list = filteredFilms();
  const totalPages = Math.max(1, Math.ceil(list.length / pageSize));
  if (currentPage > totalPages) currentPage = totalPages;
  if (currentPage < 1) currentPage = 1;
  const start = (currentPage - 1) * pageSize;
  const slice = list.slice(start, start + pageSize);
  $("#films").replaceChildren(...slice.map(film => card(film)));
  $("#total").textContent = (searchQuery.trim() || filmFilter !== "all" || batchAddOnlyColId)
    ? `${list.length} / ${visibleTotal}`
    : String(visibleTotal);
  const curCol = activeCollection();
  if (!films.length) {
    $("#loading").textContent = "暂无视频";
  } else if (!list.length) {
    if (searchQuery.trim()) $("#loading").textContent = `未找到包含「${searchQuery.trim()}」的视频`;
    else if (batchAddOnlyColId) $("#loading").textContent = "全部视频都已在该合集中了。";
    else if (filmFilter === "pins") $("#loading").textContent = "还没有置顶视频，点击视频卡片或播放器中的 📌 即可置顶到最前。";
    else if (curCol) $("#loading").textContent = `合集「${curCol.name}」里还没有视频，点任意视频卡片上的 📁 即可加入。`;
    else if (filmFilter === "trash") $("#loading").textContent = "回收站为空。";
    else $("#loading").textContent = "暂无视频";
  } else {
    $("#loading").textContent = "";
  }
  syncPageUrl(currentPage);
  renderPager($("#pager"), currentPage, totalPages, (nextPage) => {
    currentPage = nextPage;
    renderFilms(true);
  });
  if (scrollTop) {
    $("#allVideosHead")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

$("#filmSearch")?.addEventListener("input", (e) => {
  searchQuery = e.target.value;
  currentPage = 1;
  renderFilms(false);
});
$("#pageSize")?.addEventListener("change", (e) => {
  const next = Number(e.target.value);
  if (![16, 24, 48].includes(next)) return;
  pageSize = next;
  try { localStorage.setItem(PAGE_SIZE_KEY, String(pageSize)); } catch {}
  currentPage = 1;
  renderFilms(false);
});

// Seed each published membership once. Later removals and renames stay local.
function importPublishedCollections() {
  const key = "realizer-gallery-imported-v1";
  const seen = new Set(loadKeyList(key));
  const initial = seen.size;
  for (const film of films) {
    const name = typeof film.collection === "string" ? film.collection.trim().slice(0, 40) : "";
    const id = filmKey(film);
    if (!name || !id) continue;
    const pair = JSON.stringify([name, id]);
    if (seen.has(pair)) continue;
    seen.add(pair);
    if (isDeleted(film)) continue;
    let group = collections.find(c => c.name === name);
    if (!group) {
      group = {id: "col_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8), name, items: []};
      collections.push(group);
    }
    if (!group.items.includes(id)) group.items.push(id);
  }
  if (seen.size !== initial) {
    saveCollections();
    saveKeyList(key, [...seen]);
  }
  const requested = new URLSearchParams(location.search).get("collection");
  const group = collections.find(c => c.name === requested);
  if (group) filmFilter = "col:" + group.id;
}

async function loadFilms() {
  try {
    const response = await fetch("/api/showcase");
    if (!response.ok) throw Error();
    films = (await response.json()).videos;
    importPublishedCollections();
    if (films.length) feature(0);
    measurePlayback(films[0]);
    renderFilms(false);
  } catch {
    const retry = document.createElement("button");
    retry.textContent = "加载失败，点击重试";
    retry.onclick = loadFilms;
    $("#loading").replaceChildren(retry);
  }
}
loadFilms();

// Keep single-clip creations separate from Studio's shot queue.
const storage = "realizer-gallery-tasks-v1";
const states = { queued:"排队中", running:"生成中", failed:"生成失败", cancelled:"已取消", expired:"已过期" };
let jobs = [];
try {
  const saved = JSON.parse(localStorage.getItem(storage));
  if (Array.isArray(saved)) jobs = saved.filter(job => job && (Object.hasOwn(states, job.status) ||
    (job.status === "succeeded" && /^https:\/\//.test(job.url))));
} catch {}
const pending = job => ["queued","running"].includes(job.status);
const polling = new Set();

function renderJobs() {
  $("#mine").hidden = !jobs.length;
  if ($("#mineTotal")) $("#mineTotal").textContent = jobs.length ? String(jobs.length) : "";
  const totalPages = Math.max(1, Math.ceil(jobs.length / MINE_PAGE_SIZE));
  if (minePage > totalPages) minePage = totalPages;
  if (minePage < 1) minePage = 1;
  const ordered = sortByPinned(jobs);
  const start = (minePage - 1) * MINE_PAGE_SIZE;
  const slice = ordered.slice(start, start + MINE_PAGE_SIZE);
  $("#tasks").replaceChildren(...slice.map(job => {
    const waiting = pending(job);
    const label = waiting && !polling.has(job.id) ? "继续查询" : states[job.status];
    const item = card(job, label);
    if (waiting) {
      item.disabled = polling.has(job.id);
      item.onclick = () => (isHosted() || token) ? track(job) : openPanel(false);
    } else if (label) {
      item.title = "点击清除此记录";
      item.onclick = () => {
        jobs = jobs.filter(j => j.id !== job.id);
        saveJobs();
        renderJobs();
      };
    }
    return item;
  }));
  renderPager($("#minePager"), minePage, totalPages, (nextPage) => {
    minePage = nextPage;
    renderJobs();
    $("#mine")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}
function saveJobs() {
  try { localStorage.setItem(storage, JSON.stringify(jobs)); }
  catch { $("#notice").textContent = "本机无法保存记录，请保持页面打开。"; }
}
async function request(action, data) {
  await healthReady;
  const headers = { "Content-Type": "application/json" };
  if (!isHosted()) headers.Authorization = "Bearer " + token;
  const res = await fetch("/api/h3/" + action, {
    method:"POST", headers,
    body:JSON.stringify(data), signal:AbortSignal.timeout(60000)
  });
  const result = await res.json();
  if (!res.ok) throw Error(result.detail || "请求失败");
  return result;
}
async function track(job) {
  if (polling.has(job.id) || !pending(job) || (!isHosted() && !token)) return;
  polling.add(job.id);
  renderJobs();
  try {
    while (pending(job) && (isHosted() || token)) {
      const result = await request("query", {id:job.id, region:job.region});
      const changed = result.status !== job.status;
      Object.assign(job, result);
      saveJobs();
      if (!pending(job)) break;
      if (changed) renderJobs();
      await new Promise(resolve => setTimeout(resolve, 4000));
    }
  } catch (error) {
    $("#notice").textContent = error.message + (isHosted() ? " 点击卡片可重试查询。" : " 可在设置中更新密钥，再继续查询。");
  } finally {
    polling.delete(job.id);
    renderJobs();
  }
}
renderJobs();

for (let n = 4; n <= 15; n++) $("#duration").add(new Option(n + " 秒", n, n === 5, n === 5));
function resetCreateForm() {
  $("#prompt").value = "";
  $("#duration").value = "5";
  $("#resolution").value = "768P";
  for (const slot of slots) slot.remove.click();
  mode.value = "references";
  $("#movement").value = "";
  $("#lens").value = "";
  ratio.disabled = false;
  ratio.value = "16:9";
  manualRatio = "16:9";
  storyboard = [];
  activePlan = -1;
  $("#story").replaceChildren();
  $("#storyTitle").textContent = "";
  $("#planner").open = false;
  $("#shot").open = false;
  $("#saved").textContent = "";
  $("#error").textContent = "";
  sampleIndex = -1;
  Array.from($("#presetList").children).forEach(btn => btn.setAttribute("aria-pressed", "false"));
  $("#sampleTip").textContent = "不知道怎么写？点上方任意示例一键体验：单镜直出、AI 导演分镜、人像对白或广角运镜。";
  updateShot();
}

function openPanel(create, keepState = false) {
  if (create && !keepState) resetCreateForm();
  const hosted = isHosted();
  $("#heading").textContent = create ? "创建视频" : "设置";
  $("#options").hidden = $("#options").disabled = !create;
  $("#cost").hidden = !create || hosted;
  $("#advanced").hidden = create;
  $("#provider").hidden = hosted;
  refreshRoute();
  $("#provider").open = !hosted && (!create || !token);
  key.value = token;
  submit.textContent = create ? "生成视频" : (hosted ? "关闭" : "保存设置");
  $("#error").textContent = "";
  panel.showModal();
  panel.scrollTop = 0;
}
$("#create").onclick = () => openPanel(true, false);
$("#settings").onclick = () => openPanel(false, true);
$("form").onsubmit = async event => {
  event.preventDefault();
  if (submit.disabled) return;
  await healthReady;
  const hosted = isHosted();
  const create = !$("#options").disabled;
  const prompt = $("#prompt").value.trim();
  if (create && !prompt) return $("#prompt").focus();
  if (!hosted) {
    const input = key.value.trim();
    if ((create || input) && !/^[!-~]{8,4096}$/.test(input)) {
      $("#provider").open = true;
      $("#error").textContent = "请输入有效的 MiniMax API Key";
      return key.focus();
    }
    token = input;
  }
  $("#notice").textContent = $("#error").textContent = "";
  if (!create) {
    panel.close();
    jobs.forEach(track);
    return;
  }
  const region = $("#region").value;
  $("form").inert = true;
  submit.disabled = $("#create").disabled = $("#settings").disabled = true;
  submit.textContent = "正在提交…";
  try {
    const shot = await shotSettings();
    const {id} = await request("create", {
      ...shot,
      prompt, region, model:chosenModel(), resolution:$("#resolution").value,
      duration:Number($("#duration").value), ratio:manualRatio
    });
    if (activePlan >= 0) {
      Object.assign(storyboard[activePlan], currentPlan());
      activePlan = -1;
      for (const item of $("#story").children) item.setAttribute("aria-pressed","false");
    }
    minePage = 1;
    jobs.unshift({id, region, title:prompt.slice(0, 60), status:"queued"});
    saveJobs();
    panel.close();
    $("#prompt").value = "";
    jobs.forEach(track);
    $("#mine").scrollIntoView({block:"nearest"});
  } catch (error) {
    if (!hosted) $("#provider").open = true;
    $("#error").textContent = error.message;
    if (!panel.open) panel.showModal();
  } finally {
    $("form").inert = false;
    submit.disabled = $("#create").disabled = $("#settings").disabled = false;
    submit.textContent = "生成视频";
  }
};

const mode = $("#mode");
const slots = [];
const ratio = $("#ratio");
ratio.add(new Option("随图", "adaptive"));
ratio.lastElementChild.hidden = ratio.lastElementChild.disabled = true;
let manualRatio = ratio.value;
function updateShot() {
  const frames = mode.value === "frames";
  const selected = [$("#movement"), $("#lens")].filter(el => el.value)
    .map(el => el.selectedOptions[0].text.split(" ")[0]);
  slots.forEach(({name, file}, index) => {
    name.textContent = (frames ? ["首帧", "尾帧"] : ["人物", "场景"])[index];
    if (file.files.length) selected.push(name.textContent);
  });
  $("#selection").textContent = selected.join(" · ") || "可选";
  if (!ratio.disabled) manualRatio = ratio.value;
  ratio.disabled = frames && slots.some(slot => slot.file.files.length);
  ratio.value = ratio.disabled ? "adaptive" : manualRatio;
  // Changing modes must never silently repurpose a portrait as a frame.
  mode.disabled = slots.some(slot => slot.file.files.length);
  $("#identity").hidden = frames || !slots[0].file.files.length;
  $("#exportActor").hidden = $("#identity").hidden;
  $("#collection").hidden = frames;
  refreshRoute();
  $("#saveAssets").hidden = !mode.disabled;
  $("#saved").textContent = "";
  if (mode.disabled) mode.title = "清除图片后可切换用途";
  else mode.removeAttribute("title");
}

for (let i = 0; i < 2; i++) {
  const box = document.createElement("div");
  const label = document.createElement("label");
  const name = document.createElement("span");
  const file = document.createElement("input");
  file.type = "file";
  file.accept = "image/jpeg,image/png";
  const img = new Image();
  const remove = document.createElement("button");
  remove.textContent = "×";
  remove.type = "button";
  remove.onclick = () => { file.value = ""; file.onchange(); };
  remove.hidden = img.hidden = true;
  file.onchange = () => {
    if (i === 0) {
      $("#actorName").value = $("#appearance").value = $("#angles").value = "";
      $("#views").textContent = "";
    }
    if (img.src) URL.revokeObjectURL(img.src);
    img.removeAttribute("src");
    const asset = file.files[0];
    if (asset && (asset.size > 8000000 || !["image/jpeg","image/png"].includes(asset.type))) {
      $("#error").textContent = "请选择 8 MB 以内的 JPG 或 PNG。";
      file.value = "";
    } else if (asset) {
      img.src = URL.createObjectURL(asset);
      remove.setAttribute("aria-label", "移除" + name.textContent);
      $("#error").textContent = "";
    }
    remove.hidden = img.hidden = !file.files.length;
    updateShot();
  };
  label.append("＋ ", name, file, img);
  box.append(label, remove);
  $("#pictures").append(box);
  slots.push({file, name, img, remove});
}
mode.onchange = $("#movement").onchange = $("#lens").onchange = updateShot;
$("#resetShot").onclick = () => {
  for (const slot of slots) slot.remove.click();
  $("#movement").value = $("#lens").value = "";
  mode.value = "references";
  updateShot();
};
updateShot();

const SAMPLE_MODES = [
  { kind: "single", label: "电影单镜" },
  { kind: "director", label: "AI 导演短片" },
  { kind: "portrait", label: "竖屏人像对白" },
  { kind: "scenic", label: "广角大场景" },
];

const FALLBACK_SAMPLES = [
  {
    kind: "single",
    title: "雨夜复古电车",
    prompt: "深夜下着细雨的老城街道，青石板路面映出暖黄路灯与红蓝霓虹倒影。穿浅米色长款风衣的短发女孩撑着透明长柄雨伞，提着牛皮纸点心盒小跑穿过雨幕赶向墨绿色复古电车，水花在鞋边溅起，细密雨声与清脆电车摇铃声清晰自然。",
    duration: 5, ratio: "16:9", resolution: "768P", movement: "push", lens: "35",
  },
  {
    kind: "director",
    title: "深夜面包房的猫",
    prompt: "凌晨三点的海边小镇面包房，年轻烘焙师阿禾刚烤出第一炉黄油可颂，推开木门通风时一只戴红铃铛的流浪三花猫溜了进来。阿禾掰下一小块温热面包放在窗台，三花猫衔起面包却没有立刻吃，而是回头示意他跟上。阿禾走出店门，看见巷口灯下还蜷着两只刚睁眼的小奶猫。",
    duration: 5, ratio: "16:9", resolution: "768P", movement: "", lens: "",
  },
  {
    kind: "portrait",
    title: "灯塔下的来信",
    prompt: "海边黄昏的礁石木屋窗前，穿深蓝针织毛衣的女孩迎着柔和橘红落日拆开一封泛黄信纸，海风吹起她的碎发。她抬眼看向窗外旋转的灯塔光束，嘴角浮现温柔笑意，轻声说：“原来你一直都在。”海浪拍岸与信纸翻动声轻柔清晰。",
    duration: 5, ratio: "9:16", resolution: "768P", movement: "locked", lens: "85",
  },
  {
    kind: "scenic",
    title: "云海石桥破晓",
    prompt: "清晨破晓的群山云海之间，一座青苔石拱古桥横跨雾气缭绕的深谷，金色朝阳穿透云层洒在桥面与松林上。背着竹篓的旅人缓步走过石桥，几只白鹭振翅掠过桥下云雾，镜头从溪谷低机位缓缓升起越过桥栏展现壮阔山峦，伴随山谷风声与清脆鸟鸣。",
    duration: 6, ratio: "16:9", resolution: "768P", movement: "crane", lens: "24",
  },
  {
    kind: "single",
    title: "霓虹修表工坊",
    prompt: "赛博朋克雨夜的二楼玻璃工坊，戴黄铜放大镜的老钟表匠用镊子将一枚发光蓝色微型齿轮放入悬浮怀表核心。齿轮咬合瞬间，表盘投射出细碎金色星轨全息光影，窗外全息广告牌流光划过桌面，精密滴答声与轻柔电流嗡鸣交织。",
    duration: 5, ratio: "16:9", resolution: "768P", movement: "orbit", lens: "50",
  },
  {
    kind: "director",
    title: "大漠邮差",
    prompt: "金色落日下的敦煌戈壁驿道，背着帆布邮包的少年骑着骆驼穿过扬尘。他在废弃烽燧旁发现一只迷路的小沙狐，掏出水囊倒了半盖清水。沙狐喝完水后领他绕过突发沙暴找到一处背风石窟，夕阳彻底沉落前，少年点亮马灯与沙狐并肩避风。",
    duration: 5, ratio: "16:9", resolution: "768P", movement: "", lens: "",
  },
];

let sampleIndex = -1;
let sampleBusy = false;
const samplePool = [];
let prefetchPromise = null;

function sampleTipFor(item) {
  const name = item.title ? `《${item.title}》` : "";
  if (item.kind === "director") {
    return `已随机生成短片创意${name}并展开「AI 导演」：点「生成分镜」拆出多镜，再逐镜生成。`;
  }
  if (item.kind === "portrait") {
    return `已随机生成竖屏人像示例${name}（9:16 · ${item.lens || "85"}mm）：可直接生成，或在下方上传人物/场景参考图。`;
  }
  if (item.kind === "scenic") {
    return `已随机生成广角场景示例${name}（${item.duration}秒 · ${item.lens || "24"}mm）：直接点「生成视频」体验大场景运镜。`;
  }
  return `已随机生成单镜示例${name}：直接点「生成视频」；成片后可「接拍下一镜」或「AI 评审」。`;
}

function fillSample(item) {
  $("#prompt").value = item.prompt;
  $("#duration").value = String(health.mode === "p2" ? Math.max(5,Math.min(14,item.duration || 5)) : item.duration || 5);
  $("#resolution").value = item.resolution || "768P";
  if (!ratio.disabled && item.ratio) {
    ratio.value = item.ratio;
    manualRatio = item.ratio;
  }
  $("#movement").value = item.movement ?? "";
  $("#lens").value = item.lens ?? "";
  if (item.kind === "director") $("#shotCount").value = "4";
  $("#planner").open = item.kind === "director";
  $("#shot").open = item.kind === "portrait";
  $("#sampleTip").textContent = sampleTipFor(item);
  $("#error").textContent = "";
  const idx = SAMPLE_MODES.findIndex(m => m.kind === item.kind);
  Array.from($("#presetList").children).forEach((btn, i) => {
    btn.setAttribute("aria-pressed", String(i === idx));
  });
  updateShot();
}

function randomFallback(kind) {
  const pool = kind && kind !== "random"
    ? FALLBACK_SAMPLES.filter(s => s.kind === kind)
    : FALLBACK_SAMPLES;
  const list = pool.length ? pool : FALLBACK_SAMPLES;
  let pick = Math.floor(Math.random() * list.length);
  if (list.length > 1 && pick === sampleIndex) pick = (pick + 1) % list.length;
  sampleIndex = pick;
  return list[pick];
}

function takeFromPool(kind) {
  if (!samplePool.length) return null;
  if (!kind || kind === "random") {
    const idx = Math.floor(Math.random() * samplePool.length);
    return samplePool.splice(idx, 1)[0];
  }
  const idx = samplePool.findIndex(s => s.kind === kind);
  if (idx >= 0) return samplePool.splice(idx, 1)[0];
  return null;
}

function prefetchSamples() {
  if (prefetchPromise || samplePool.length >= 4) return prefetchPromise;
  prefetchPromise = (async () => {
    try {
      await healthReady;
      if (!isHosted() && !token) return;
      const { samples } = await request("sample", { batch: true });
      if (Array.isArray(samples)) {
        for (const s of samples) {
          if (s && s.prompt) samplePool.push(s);
        }
      }
    } catch {
      // Silent background prefetch failure; fallback handles clicks.
    } finally {
      prefetchPromise = null;
    }
  })();
  return prefetchPromise;
}

// Keep movie browsing independent of the paid inspiration endpoint.
$("#create").addEventListener("click", () => void prefetchSamples());

async function generateRandomSample(kind = "random") {
  if (sampleBusy) return;
  const cached = takeFromPool(kind);
  if (cached) {
    fillSample(cached);
    if (samplePool.length <= 2) void prefetchSamples();
    return;
  }
  sampleBusy = true;
  const chips = Array.from($("#presetList").children);
  const randBtn = $("#randomSample");
  chips.forEach(b => { b.disabled = true; });
  randBtn.disabled = true;
  randBtn.textContent = "生成灵感中…";
  $("#sampleTip").textContent = "正在用 Gemini 4 Neon 实时创作随机示例…";
  try {
    await healthReady;
    if (isHosted() || token) {
      if (prefetchPromise) {
        await prefetchPromise;
        const ready = takeFromPool(kind);
        if (ready) {
          fillSample(ready);
          if (samplePool.length <= 2) void prefetchSamples();
          return;
        }
      }
      const { samples } = await request("sample", { batch: true });
      if (Array.isArray(samples) && samples.length) {
        for (const s of samples) {
          if (s && s.prompt) samplePool.push(s);
        }
        const picked = takeFromPool(kind) || takeFromPool("random");
        if (picked) {
          fillSample(picked);
          return;
        }
      }
    }
    fillSample(randomFallback(kind));
  } catch {
    fillSample(randomFallback(kind));
  } finally {
    sampleBusy = false;
    chips.forEach(b => { b.disabled = false; });
    randBtn.disabled = false;
    randBtn.textContent = "随机来一个 🎲";
  }
}

$("#presetList").replaceChildren(...SAMPLE_MODES.map(m => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "preset-chip";
  btn.textContent = m.label;
  btn.setAttribute("aria-pressed", "false");
  btn.onclick = () => { void generateRandomSample(m.kind); };
  return btn;
}));
$("#randomSample").onclick = () => { void generateRandomSample("random"); };

const guide = $("#guide");
const GUIDE_PRESETS = {
  "1": {
    kind: "director",
    title: "雨夜末班电车（AI 导演 4 镜）",
    prompt: $("#gp1").textContent.trim(),
    duration: 5,
    ratio: "16:9",
    resolution: "768P",
    movement: "",
    lens: "",
    openPlanner: true,
    openShot: false,
    tip: "已载入方式 1 示例：展开下方「AI 导演」选择 4 镜，点击「生成分镜」后逐镜生成视频。",
  },
  "2": {
    kind: "single",
    title: "雨夜末班电车（单镜 35mm）",
    prompt: $("#gp2").textContent.trim(),
    duration: 5,
    ratio: "16:9",
    resolution: "768P",
    movement: "push",
    lens: "35",
    openPlanner: false,
    openShot: true,
    tip: "已载入方式 2 示例（5 秒 · 16:9 · 35mm 缓慢推进）：直接点底部「生成视频」即可。",
  },
  "3": {
    kind: "single",
    title: "雨夜末班电车（尾帧接拍 50mm）",
    prompt: $("#gp3").textContent.trim(),
    duration: 5,
    ratio: "16:9",
    resolution: "768P",
    movement: "track",
    lens: "50",
    openPlanner: false,
    openShot: true,
    tip: "已载入方式 3 接拍提示词（50mm 侧向跟拍）：可在方式 2 成片播放时点「接拍下一镜」配合使用。",
  },
  "4": {
    kind: "portrait",
    title: "雨夜末班电车（参考图一致性 85mm）",
    prompt: $("#gp4").textContent.trim(),
    duration: 5,
    ratio: "16:9",
    resolution: "768P",
    movement: "locked",
    lens: "85",
    openPlanner: false,
    openShot: true,
    tip: "已载入方式 4 示例（85mm 固定机位）：请在下方「镜头与参考」上传人物/场景图后点击「生成视频」。",
  },
};

$("#openGuide").onclick = () => {
  guide.showModal();
  guide.scrollTop = 0;
};
for (const btn of guide.querySelectorAll(".guide-fill")) {
  btn.onclick = () => {
    const preset = GUIDE_PRESETS[btn.dataset.guide];
    if (!preset) return;
    $("#prompt").value = preset.prompt;
    $("#duration").value = String(preset.duration);
    $("#resolution").value = preset.resolution;
    if (!ratio.disabled) {
      ratio.value = preset.ratio;
      manualRatio = preset.ratio;
    }
    $("#movement").value = preset.movement;
    $("#lens").value = preset.lens;
    if (preset.kind === "director") $("#shotCount").value = "4";
    $("#planner").open = Boolean(preset.openPlanner);
    $("#shot").open = Boolean(preset.openShot);
    $("#sampleTip").textContent = preset.tip;
    $("#error").textContent = "";
    updateShot();
    guide.close();
    if (!panel.open) openPanel(true, true);
    panel.scrollTop = 0;
  };
}
for (const btn of guide.querySelectorAll(".guide-copy")) {
  btn.onclick = async () => {
    const target = document.getElementById(btn.dataset.copy);
    if (!target) return;
    try {
      await navigator.clipboard.writeText(target.textContent.trim());
      const prev = btn.textContent;
      btn.textContent = "已复制 ✓";
      setTimeout(() => { btn.textContent = prev; }, 1500);
    } catch {
      btn.textContent = "请手动选择复制";
    }
  };
}

async function shotSettings() {
  if (!ratio.disabled) manualRatio = ratio.value;
  const settings = {};
  if ($("#movement").value) settings.movement = $("#movement").value;
  if ($("#lens").value) settings.lens_mm = Number($("#lens").value);
  const fields = mode.value === "frames" ? ["image","last_image"] : ["actor","location"];
  for (const [i, {file, img}] of slots.entries()) {
    if (!file.files.length) continue;
    await img.decode().catch(() => { throw Error("图片无法读取，请更换。"); });
    const w = img.naturalWidth, h = img.naturalHeight;
    if (Math.min(w,h) < 256 || Math.max(w,h) > 5760 || w/h < .4 || w/h > 2.5)
      throw Error("图片边长需为 256–5760 像素，宽高比需在 0.4–2.5 之间。");
    settings[fields[i]] = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(Error("读取图片失败"));
      reader.readAsDataURL(file.files[0]);
    });
  }
  if (settings.actor) {
    const profile = currentProfile();
    settings.identity = [profile.name,profile.appearance].filter(Boolean).join("，");
    settings.angles = await Promise.all(profile.views.map(viewData));
  }
  return settings;
}

function insertPicture(index, picture) {
  const transfer = new DataTransfer();
  transfer.items.add(picture);
  slots[index].file.files = transfer.files;
  slots[index].file.onchange();
}

const library = $("#library");
const previews = new Set();
library.onclose = () => {
  for (const url of previews) URL.revokeObjectURL(url);
  previews.clear();
  $("#entries").replaceChildren();
};

$("#saveAssets").onclick = async () => {
  const assets = slots.flatMap(({file}, index) => file.files.length ? [{index, file:file.files[0]}] : []);
  $("#saveAssets").disabled = true;
  try {
    const portrait = assets.find(asset => asset.index === 0);
    if (portrait) {
      portrait.profile = currentProfile();
      await Promise.all(portrait.profile.views.map(viewData));
    }
    await localReferences(store => {
      for (const asset of assets) store.add(asset);
    });
    $("#saved").textContent = "已保存到本机素材库，可在下一次创作时选用。";
  } catch {
    $("#saved").textContent = "保存失败，请检查图片、存储权限与可用空间。";
  } finally {
    $("#saveAssets").disabled = false;
  }
};

$("#browse").onclick = async () => {
  library.showModal();
  const status = $("#libraryStatus");
  status.textContent = "读取中…";
  try {
    const entries = await localReferences();
    if (!library.open) return;
    status.textContent = entries.length ? "" : "上传人物或场景图后，点击「保存参考图」。";
    for (const {id, index, file, profile} of entries.reverse()) {
      const row = document.createElement("article");
      const img = new Image();
      img.src = URL.createObjectURL(file);
      previews.add(img.src);
      const title = document.createElement("span");
      title.textContent = (index ? "场景" : "人物") + " · " + (profile?.name || file.name);
      const use = document.createElement("button");
      use.textContent = "使用";
      use.onclick = () => {
        insertPicture(index, file);
        if (profile && index === 0) {
          $("#actorName").value = profile.name;
          $("#appearance").value = profile.appearance;
          const transfer = new DataTransfer();
          for (const view of profile.views) transfer.items.add(view);
          $("#angles").files = transfer.files;
          $("#angles").onchange();
        }
        library.close();
      };
      const remove = document.createElement("button");
      remove.textContent = "删除";
      remove.onclick = async () => {
        if (!confirm("从本机素材库删除这张图片？当前已选图片仍可继续使用。")) return;
        try {
          await localReferences(store => store.delete(id));
          row.remove();
          if (!$("#entries").children.length) status.textContent = "素材库为空";
        } catch {
          status.textContent = "删除失败，请重试。";
        }
      };
      row.append(img, title, use, remove);
      $("#entries").append(row);
    }
  } catch {
    status.textContent = "无法打开本机素材库，请检查浏览器存储权限。";
  }
};

function appendInlineMarkdown(parent, text) {
  const re = /(\*\*([^*\n]+)\*\*|`([^`\n]+)`|\*([^*\n]+)\*)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parent.append(document.createTextNode(text.slice(last, m.index)));
    const el = document.createElement(m[2] !== undefined ? "strong" : m[3] !== undefined ? "code" : "em");
    el.textContent = m[2] ?? m[3] ?? m[4];
    parent.append(el);
    last = re.lastIndex;
  }
  if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
}

function renderReviewMarkdown(container, markdown) {
  container.replaceChildren();
  const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");
  let list = null;
  let listTag = "";
  const flushList = () => {
    if (list) container.append(list);
    list = null;
    listTag = "";
  };
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      flushList();
      continue;
    }
    const ol = /^\d+[.)、]\s*(.+)$/.exec(line);
    const ul = /^[-*•]\s+(.+)$/.exec(line);
    const hd = /^#{1,4}\s+(.+)$/.exec(line);
    if (ol || ul) {
      const tag = ol ? "ol" : "ul";
      if (!list || listTag !== tag) {
        flushList();
        list = document.createElement(tag);
        listTag = tag;
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, (ol || ul)[1]);
      list.append(li);
    } else if (hd) {
      flushList();
      const h = document.createElement("h4");
      appendInlineMarkdown(h, hd[1]);
      container.append(h);
    } else {
      flushList();
      const p = document.createElement("p");
      appendInlineMarkdown(p, line);
      container.append(p);
    }
  }
  flushList();
}

let capture;
function prepareContinuation(film) {
  const button = $("#continue");
  const progress = $("#progress");
  $("#inspect").disabled = false;
  $("#samples").hidden = true;
  $("#reviewResult").textContent = "";
  $("#review").disabled = false;
  const here = $("#fromHere");
  button.disabled = here.disabled = submit.disabled;
  $("#inspect").onclick = () => start(null, true);
  progress.textContent = "";
  button.onclick = () => start();
  here.onclick = () => start(video.currentTime);
  async function start(position, inspect = false) {
    if (!inspect && slots.some(slot => slot.file.files.length) &&
        !confirm("接拍将替换当前选择的参考图。已保存的素材不受影响。继续吗？")) return;
    video.pause();
    button.disabled = here.disabled = $("#inspect").disabled = true;
    progress.textContent = inspect ? "正在抽样检查…" : "正在提取画面…";
    capture = new AbortController();
    const session = capture.signal;
    const signal = AbortSignal.any([session, AbortSignal.timeout(60000)]);
    let local;
    try {
      const read = url => captureFrame(url, signal, position, inspect);
      let frame;
      const isP2Local = typeof film.url === "string" && film.url.includes("/api/p2/media/");
      if (isP2Local) {
        progress.textContent = inspect ? "正在加载视频并抽样 7 帧…" : "正在加载视频并提取画面…";
        const res = await fetch(film.url, { signal });
        if (!res.ok) throw Error("无法读取视频文件 (HTTP " + res.status + ")");
        local = URL.createObjectURL(await res.blob());
        frame = await read(local);
      } else {
        try {
          frame = await read(film.url);
        } catch (error) {
          if (signal.aborted || !jobs.includes(film) || (!isHosted() && !token)) throw error;
          const headers = { "Content-Type": "application/json" };
          if (!isHosted()) headers.Authorization = "Bearer " + token;
          const res = await fetch("/api/h3/asset", {
            method:"POST", signal, headers,
            body:JSON.stringify({id:film.id, region:film.region})
          });
          if (!res.ok) throw error;
          local = URL.createObjectURL(await res.blob());
          frame = await read(local);
        }
      }
      signal.throwIfAborted();
      if (inspect) {
        progress.textContent = frame.report;
        $("#samples").hidden = false;
        $("#samples img").src = frame.sheet;
        $("#review").onclick = async () => {
          await healthReady;
          if (!isHosted() && !token) {
            $("#reviewResult").textContent = "请先在首页设置中填写 MiniMax API Key。";
            return;
          }
          if (!isHosted() && !confirm("将这 7 张抽样画面发送至 MiniMax 评审一次，按账户计费。继续吗？")) return;
          const result = $("#reviewResult");
          $("#review").disabled = true;
          result.textContent = "正在评审…";
          try {
            const response = await request("review", {region:$("#region").value, sheet:frame.sheet});
            if (!session.aborted) renderReviewMarkdown(result, response.review);
          } catch (error) {
            if (!session.aborted) result.textContent = error.message;
          } finally {
            if (!session.aborted) $("#review").disabled = false;
          }
        };
        return;
      }
      for (const slot of slots) slot.remove.click();
      mode.value = "frames";
      insertPicture(0, frame.file);
      $("#shot").open = true;
      player.close();
      openPanel(true, true);
      $("#saved").textContent = "已将第 " + frame.time.toFixed(2) + " 秒的画面设为首帧。请描述接下来发生的动作，确认后再生成。";
    } catch (error) {
      if (player.open && signal.reason?.name !== "AbortError") {
        const why = error && error.message ? `（${error.message}）` : "";
        progress.textContent = "无法读取画面" + why + "，请强刷页面后重试或手动上传首帧。";
      }
    } finally {
      if (local) URL.revokeObjectURL(local);
      if (signal.reason?.name !== "AbortError") button.disabled = here.disabled = $("#inspect").disabled = false;
    }
  };
}

function currentProfile() {
  const views = Array.from($("#angles").files);
  if (views.length > 2) throw Error("最多两张补充照");
  return {name:$("#actorName").value.trim(), appearance:$("#appearance").value.trim(), views};
}
$("#angles").onchange = () => {
  try {
    const {views} = currentProfile();
    views.forEach(validateView);
    $("#views").textContent = views.map(f => f.name).join(" · ");
  } catch (e) {
    $("#angles").value = "";
    $("#views").textContent = e.message;
  }
};

function currentPlan() {
  return {prompt:$("#prompt").value.trim(), duration:Number($("#duration").value),
    movement:$("#movement").value, lens_mm:Number($("#lens").value),
    actor:!$("#identity").hidden};
}
function chosenModel() {
  return $("#model").value === "auto" ? selectEngine(currentPlan()).model : $("#model").value;
}
function refreshRoute() {
  const selected = selectEngine(currentPlan());
  $("#route").hidden = $("#model").value !== "auto" || $("#options").disabled;
  $("#route").textContent = "自动选择 " + selected.model + " · " + selected.reason;
}
for (const field of ["#model","#duration","#prompt"]) $(field).addEventListener("input",refreshRoute);

let storyboard = [];
let activePlan = -1;
function chooseShot(index) {
  if (activePlan >= 0) Object.assign(storyboard[activePlan], currentPlan());
  const shot = storyboard[index];
  activePlan = index;
  $("#prompt").value = shot.prompt;
  $("#duration").value = shot.duration;
  $("#movement").value = shot.movement;
  $("#lens").value = shot.lens_mm || "";
  Array.from($("#story").children).forEach((button,i) => button.setAttribute("aria-pressed",i === index));
  updateShot();
}
$("#write").onclick = async () => {
  await healthReady;
  const idea = $("#prompt").value.trim();
  if (!idea || idea.length > 1800) return $("#error").textContent = "请先输入 1–1800 字的故事创意。";
  if (!isHosted()) {
    const input = key.value.trim();
    if (!/^[!-~]{8,4096}$/.test(input)) {
      $("#provider").open = true;
      $("#error").textContent = "请先填写 MiniMax API Key";
      return key.focus();
    }
    token = input;
  }
  if (storyboard.length && !confirm("重新编写将替换本页的分镜计划，继续吗？")) return;
  const duration = Number($("#duration").value);
  const shots = Number($("#shotCount").value);
  $("#error").textContent = "";
  $("#write").textContent = "编写中…";
  $("#create").disabled = $("#settings").disabled = submit.disabled = $("#write").disabled = true;
  $("form").inert = true;
  try {
    const {script} = await request("write", {idea, shots, duration, region:$("#region").value});
    storyboard = planShots(script,duration);
    activePlan = -1;
    $("#storyTitle").textContent = script.title;
    $("#story").replaceChildren(...storyboard.map((shot,i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = (i+1) + " · " + shot.lens_mm + "mm · " + shot.action;
      button.onclick = () => chooseShot(i);
      return button;
    }));
  } catch (error) {
    $("#error").textContent = error.message;
  } finally {
    $("form").inert = false;
    $("#write").textContent = "生成分镜";
    $("#create").disabled = $("#settings").disabled = submit.disabled = $("#write").disabled = false;
  }
};
$("#exportPlan").onclick = () => {
  const shot = currentPlan();
  if (activePlan >= 0 && shot.prompt) Object.assign(storyboard[activePlan], shot);
  if (!storyboard.length && !shot.prompt) return $("#error").textContent = "请先填写画面描述。";
  const project = blenderProject($("#storyTitle").textContent || "镜头预演", storyboard.length ? storyboard : [shot]);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(project,null,2)], {type:"application/json"}));
  link.download = "realizer-previs.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),30000);
};

// Portable actor files contain only the selected portraits and profile text.
$("#exportActor").onclick = async () => {
  try {
    const {name,appearance} = currentProfile();
    const {actor,angles} = await shotSettings();
    if (!actor) throw Error("请先选择人物图片");
    const data = {format:"realizer-actor-1", name, appearance, portraits:[actor,...angles]};
    const link = document.createElement("a");
    link.download = "realizer-actor.json";
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], {type:"application/json"}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),30000);
    $("#saved").textContent = "角色文件包含原始照片和设定，请妥善保管。";
  } catch (e) {
    $("#saved").textContent = e.message;
  }
};
$("#importActor").onclick = () => $("#actorFile").click();
$("#actorFile").onchange = async event => {
  const source = event.target.files[0];
  if (!source) return;
  event.target.value = "";
  try {
    if (source.size > 22000000) throw Error();
    const {format, name, appearance, portraits} = JSON.parse(await source.text());
    if (format !== "realizer-actor-1" || typeof name !== "string" || name.length > 48 ||
        typeof appearance !== "string" || appearance.length > 240 ||
        !Array.isArray(portraits) || portraits.length < 1 || portraits.length > 3) throw Error();
    const files = [];
    for (const data of portraits) {
      if (typeof data !== "string" || !/^data:image\/(jpeg|png);base64,[A-Za-z0-9+/]+=*$/.test(data)) throw Error();
      const type = data.slice(5,data.indexOf(";"));
      const bytes = Uint8Array.from(atob(data.split(",")[1]), c => c.charCodeAt(0));
      const file = new File([bytes], "portrait-" + files.length + (type === "image/png" ? ".png" : ".jpg"), {type});
      if (file.size > (files.length ? 4000000 : 8000000)) throw Error();
      const bitmap = await createImageBitmap(file);
      const {width:w,height:h} = bitmap;
      bitmap.close();
      if (Math.min(w,h) < 256 || Math.max(w,h) > 5760 || w/h < .4 || w/h > 2.5) throw Error();
      files.push(file);
    }
    await localReferences(store => store.add({index:0, file:files[0],
      profile:{name,appearance,views:files.slice(1)}}));
    $("#saved").textContent = "已导入本机素材库，请从库中选择角色。";
  } catch {
    $("#saved").textContent = "导入失败，请检查角色文件及浏览器存储权限。";
  }
};
