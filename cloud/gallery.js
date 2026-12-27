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

for (const dialog of [panel, player, $("#library"), $("#guide")]) {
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

function play(film) {
  prepareContinuation(film);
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
  capture?.abort();
  $("#samples img").removeAttribute("src");
  $("#review").onclick = null;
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
  button.onclick = () => play(film);
  return button;
}

async function loadFilms() {
  try {
    const response = await fetch("/api/showcase");
    if (!response.ok) throw Error();
    films = (await response.json()).videos;
    $("#loading").textContent = films.length ? "" : "暂无视频";
    if (films.length) feature(0);
    measurePlayback(films[0]);
    $("#films").replaceChildren(...films.map(film => card(film)));
    $("#total").textContent = films.length;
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
  $("#tasks").replaceChildren(...jobs.map(job => {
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
