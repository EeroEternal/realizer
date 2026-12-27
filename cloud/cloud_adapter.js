"use strict";
/**
 * Cloudflare Workers BYOK adapter for the unified Realizer Studio frontend.
 *
 * Loaded ONLY in the Cloudflare build (before studio.js). Intercepts
 * /api/projects/* and /api/studio/* calls in the browser, storing project
 * state in localStorage and routing screenplay + video generation through
 * the same-origin Worker (/api/h3/*) using the user's in-memory MiniMax key.
 * Also preserves access to legacy history tasks (`realizer-cloud-h3-tasks`),
 * legacy drafts (`realizer-studio-v28`), and the Cloudflare R2 personal
 * movie library (`/api/library/*`).
 */
(function initRealizerCloudAdapter() {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  if (document.documentElement?.dataset?.cloud !== "h3") return;

  const STORE_KEY = "realizer-cloud-studio-projects-v1";
  const TASK_HISTORY_KEY = "realizer-cloud-h3-tasks";
  const LEGACY_DRAFT_KEY = "realizer-studio-v28";
  const ACCESS_KEY_SESSION = "realizer-cloud-access-key";
  const nativeFetch = window.fetch.bind(window);

  let apiKey = "";
  let accessKey = "";
  try {
    accessKey = sessionStorage.getItem(ACCESS_KEY_SESSION) || "";
  } catch {
    accessKey = "";
  }
  let apiRegion = "global";
  let h3Model = "MiniMax-H3-Highspeed";
  let h3Resolution = "768P";
  let libraryKey = "";
  const blobUrls = new Map();
  let showcaseCache = null;
  let healthCache = null;

  async function getServiceHealth() {
    if (healthCache) return healthCache;
    try {
      const resp = await nativeFetch("/api/health", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json().catch(() => null);
        if (data && typeof data === "object") {
          healthCache = data;
          return healthCache;
        }
      }
    } catch {
      // Fallback below.
    }
    return { mode: "byok", provider: "MiniMax-H3", access_key_required: false };
  }

  function setAccessKey(value) {
    accessKey = String(value || "").trim();
    try {
      if (accessKey) sessionStorage.setItem(ACCESS_KEY_SESSION, accessKey);
      else sessionStorage.removeItem(ACCESS_KEY_SESSION);
    } catch {
      // Ignore storage errors.
    }
  }

  async function fetchShowcaseVideos() {
    if (showcaseCache !== null) return showcaseCache;
    try {
      const resp = await nativeFetch("/api/showcase");
      if (!resp.ok) return [];
      const data = await resp.json().catch(() => null);
      showcaseCache = Array.isArray(data?.videos) ? data.videos : [];
      return showcaseCache;
    } catch {
      return [];
    }
  }

  function showcaseToProject(video) {
    const pid = `showcase-${video.id}`;
    const ts = 1797955200;
    const poster = video.poster || null;
    return {
      id: pid,
      showcase: true,
      duration_s: video.duration_s,
      title: video.title,
      status: "complete",
      script: video.description || video.title,
      revision: 1,
      created_at: ts,
      updated_at: ts,
      scene_plan_stale: false,
      scene_plan: {
        title: video.title,
        logline: video.description || "",
        characters: [],
        scenes: [{ title: video.title, location: video.title, setting: video.description || "", description: video.description || "" }],
      },
      shots: [
        {
          id: "shot_1",
          scene_index: 0,
          beat: video.title,
          characters: [],
          duration: 15,
          dialogue: [],
          screen_text: [],
          shot_design: video.description || "",
          prompt_brief: "",
          continuity: "hard_cut",
          from_shot: null,
          reference_first_frame: null,
          allow_static: false,
          plan: {
            prompt: video.description || video.title,
            mode: "t2v",
            duration: 15,
            ratio: "16:9",
            resolution: "768P",
            hard_cut: true,
            rationale: "Cloudflare R2 Showcase",
            effective_continuity: "hard_cut",
            first_frame_source: null,
            first_frame_attempt: null,
          },
          storyboard_prompt: null,
          continuity_warning: null,
          attempts: [
            {
              attempt: 1,
              seed: 1,
              clip_url: video.url,
              contact_sheet_url: poster,
              state_revision: 0,
              technical: { passed: true, source: "cloudflare-r2-showcase", file: video.file },
              technical_pass: true,
              review: { accepted: true, score: 95, summary: "已上传至 Cloudflare R2 的成片视频。" },
              accepted: true,
              error: null,
              created_at: ts,
            },
          ],
          selected_attempt: 1,
          selected_frame: null,
          status: "accepted",
          state_revision: 0,
          plan_stale: false,
          stale: false,
        },
      ],
      references: { actors: {}, costumes: {}, scenes: {} },
      sound: { original_db: 0, voices: {}, music: "off", music_db: -16, effects: false, enable_dubbing: false },
      color_grade: null,
      edits: [],
      chat: [],
      active_job: null,
      last_job: null,
      master: {
        url: video.url,
        poster_url: poster,
        technical: { passed: true, source: "cloudflare-r2-showcase", file: video.file },
        created_at: ts,
      },
    };
  }

  function loadStore() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
      return raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
    } catch {
      return {};
    }
  }

  function saveStore(store) {
    localStorage.setItem(STORE_KEY, JSON.stringify(store));
  }

  function loadTaskHistory() {
    try {
      const raw = JSON.parse(localStorage.getItem(TASK_HISTORY_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch {
      return [];
    }
  }

  function saveTaskHistory(items) {
    localStorage.setItem(
      TASK_HISTORY_KEY,
      JSON.stringify(
        items.slice(0, 100).map(({ id, region, title, shot, status, url, created_at }) => ({
          id,
          region,
          title,
          shot,
          status,
          ...(url ? { url } : {}),
          ...(created_at ? { created_at } : {}),
        })),
      ),
    );
  }

  function upsertTaskHistory(entry) {
    const items = loadTaskHistory();
    const idx = items.findIndex((item) => item.id === entry.id);
    if (idx >= 0) {
      items[idx] = { ...items[idx], ...entry };
    } else {
      items.unshift({ created_at: Date.now(), ...entry });
    }
    saveTaskHistory(items);
  }

  function jsonResponse(payload, status = 200) {
    return new Response(JSON.stringify(payload), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }

  function slugId(title) {
    const base = (title || "project")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 32) || "project";
    const stamp = new Date().toISOString().replace(/[-:T.Z]/g, "").slice(0, 14);
    const rand = Math.random().toString(36).slice(2, 6);
    return `${base}-${stamp}-${rand}`;
  }

  function nowSec() {
    return Date.now() / 1000;
  }

  function ensureAccessKey() {
    if (!accessKey.trim()) {
      const entered = window.prompt(
        "请输入 Realizer 访问密钥（Access Key，无需 MiniMax API Key）：",
        "",
      );
      if (!entered || !entered.trim()) {
        throw new Error("请在设置中输入访问密钥（Access Key）");
      }
      setAccessKey(entered);
    }
    return accessKey.trim();
  }

  function ensureApiKey() {
    if (!apiKey.trim()) {
      const entered = window.prompt(
        "请输入 MiniMax API Key（仅保存在当前标签页内存中，不落盘）：",
        "",
      );
      if (!entered || !entered.trim()) {
        throw new Error("请在设置中输入 MiniMax API Key");
      }
      apiKey = entered.trim();
    }
    return apiKey.trim();
  }

  async function callH3(action, body, regionOverride) {
    const health = await getServiceHealth();
    const isP2 = health.mode === "p2";
    const headers = { "Content-Type": "application/json" };
    if (isP2) {
      if (health.access_key_required) {
        headers["X-Realizer-Key"] = ensureAccessKey();
      } else if (accessKey.trim()) {
        headers["X-Realizer-Key"] = accessKey.trim();
      }
    } else {
      headers.Authorization = `Bearer ${ensureApiKey()}`;
    }
    const payloadBody = isP2
      ? { ...body }
      : { region: regionOverride || apiRegion, ...body };
    const response = await nativeFetch(`/api/h3/${action}`, {
      method: "POST",
      headers,
      body: JSON.stringify(payloadBody),
    });
    const data = await response.json().catch(() => null);
    if (response.status === 401 && isP2) {
      setAccessKey("");
    }
    if (!response.ok || !data) {
      throw new Error(data?.detail || `请求失败 (HTTP ${response.status})`);
    }
    return data;
  }

  async function callLibrary(path, method = "GET", body, secret = libraryKey) {
    const headers = { "X-Realizer-Library": secret };
    const binary = body instanceof Blob;
    if (body !== undefined) {
      headers["Content-Type"] = binary ? body.type : "application/json";
    }
    const response = await nativeFetch(`/api/library/${path}`, {
      method,
      headers,
      redirect: "error",
      cache: "no-store",
      body: body === undefined ? undefined : (binary ? body : JSON.stringify(body)),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => null);
      throw new Error(err?.detail || `电影库请求失败 (HTTP ${response.status})`);
    }
    if (path.startsWith("media/") && method === "GET") {
      return response.blob();
    }
    return response.json();
  }

  async function getLibraryMediaUrl(mediaId) {
    if (blobUrls.has(mediaId)) return blobUrls.get(mediaId);
    const blob = await callLibrary(`media/${mediaId}`, "GET");
    const url = URL.createObjectURL(blob);
    blobUrls.set(mediaId, url);
    return url;
  }

  function convertLegacyDraftToProject(rawDraft, idOverride) {
    const sc = rawDraft?.script || {};
    const title = (sc.title || "旧版草稿").trim();
    const actors = Object.entries(sc.actors || {}).map(([name, info]) => ({
      id: name,
      name,
      description: `${info?.appearance || ""} ${info?.costume || ""}`.trim(),
    }));
    const sceneEntries = Object.entries(sc.scenes || {});
    const sceneIndexByKey = new Map(sceneEntries.map(([k], idx) => [k, idx]));
    const scenes = sceneEntries.map(([k, info]) => ({
      title: info?.title || k,
      location: info?.title || k,
      setting: info?.setting || "",
      description: info?.setting || "",
    }));
    const shots = (sc.shots || []).map((s, idx) => ({
      id: `shot_${idx + 1}`,
      scene_index: sceneIndexByKey.get(s.scene) ?? 0,
      beat: s.action || `镜头 ${idx + 1}`,
      characters: Array.isArray(s.cast) ? s.cast : [],
      duration: Number(rawDraft?.duration) || 5,
      dialogue: Array.isArray(s.dialogue) ? s.dialogue.map((d) => d.text || "").filter(Boolean) : [],
      screen_text: [],
      shot_design: `${s.lens_mm || 50}mm, ${s.movement || "slow dolly"}, ${s.lighting || ""}`.trim(),
      prompt_brief: s.outcome || "",
      continuity: "hard_cut",
      from_shot: null,
      reference_first_frame: null,
      allow_static: false,
      plan: null,
      storyboard_prompt: null,
      continuity_warning: null,
      attempts: [],
      selected_attempt: null,
      selected_frame: null,
      status: "needs_plan",
      state_revision: 0,
      plan_stale: false,
      stale: false,
    }));
    const ts = nowSec();
    return {
      id: idOverride || slugId(title),
      title,
      status: shots.length ? "scene_ready" : "draft",
      script: sc.logline || shots.map((s) => s.beat).join("\n") || title,
      revision: 0,
      created_at: ts,
      updated_at: ts,
      scene_plan_stale: false,
      scene_plan: {
        title,
        logline: sc.logline || "",
        characters: actors,
        scenes: scenes.length ? scenes : [{ title: "主场景", location: "主场景", setting: "", description: "" }],
      },
      shots,
      references: { actors: {}, costumes: {}, scenes: {} },
      sound: {
        original_db: rawDraft?.sound?.original_db ?? 0,
        voices: { ...(rawDraft?.sound?.voices || {}) },
        music: rawDraft?.sound?.music || "off",
        music_db: rawDraft?.sound?.music_db ?? -16,
        effects: false,
        enable_dubbing: false,
      },
      color_grade: null,
      edits: [],
      chat: [],
      active_job: null,
      last_job: null,
      master: null,
    };
  }

  function migrateLegacyDraftIfNeeded() {
    const store = loadStore();
    if (Object.keys(store).length > 0) return;
    try {
      const legacy = JSON.parse(localStorage.getItem(LEGACY_DRAFT_KEY) || "null");
      if (legacy?.draft?.script?.shots?.length) {
        const proj = convertLegacyDraftToProject(legacy.draft, "legacy-studio-draft");
        store[proj.id] = proj;
        saveStore(store);
      }
    } catch {
      // Ignore corrupt legacy state.
    }
  }

  migrateLegacyDraftIfNeeded();

  function serializeProject(project) {
    const clone = JSON.parse(JSON.stringify(project));
    const refs = clone.references || { actors: {}, costumes: {}, scenes: {} };
    clone.references = refs;
    clone.references_urls = {
      actors: { ...(refs.actors || {}) },
      costumes: { ...(refs.costumes || {}) },
      scenes: { ...(refs.scenes || {}) },
    };
    for (const shot of clone.shots || []) {
      shot.reference_first_frame_url = shot.reference_first_frame || null;
      shot.selected_last_frame_url = null;
      for (const att of shot.attempts || []) {
        att.clip_url = att.clip_url || null;
        att.contact_sheet_url = att.contact_sheet_url || null;
      }
    }
    clone.cover_url =
      clone.master?.poster_url ||
      Object.values(refs.scenes || {})[0] ||
      Object.values(refs.actors || {})[0] ||
      null;
    return clone;
  }

  function summarizeProject(project) {
    const shots = Array.isArray(project.shots) ? project.shots : [];
    const accepted = shots.filter((s) => s.selected_attempt != null && !s.stale).length;
    return {
      id: project.id,
      title: project.title,
      status: project.status,
      revision: project.revision,
      showcase: project.showcase,
      duration_s: project.duration_s,
      shot_count: shots.length,
      accepted_count: accepted,
      created_at: project.created_at,
      updated_at: project.updated_at,
      cover_url: serializeProject(project).cover_url,
    };
  }

  function composeShotPrompt(project, shot) {
    const parts = [];
    const scene = project.scene_plan?.scenes?.[shot.scene_index];
    if (scene) {
      parts.push(`Scene: ${scene.location || scene.title || ""} ${scene.setting || scene.description || ""}`.trim());
    }
    if (shot.beat) parts.push(shot.beat);
    if (shot.shot_design) parts.push(shot.shot_design);
    if (shot.prompt_brief) parts.push(shot.prompt_brief);
    if (Array.isArray(shot.dialogue) && shot.dialogue.length) {
      parts.push(`Dialogue: ${shot.dialogue.join(" / ")}`);
    }
    const chars = (project.scene_plan?.characters || []).filter((c) =>
      (shot.characters || []).includes(c.id),
    );
    for (const c of chars) {
      parts.push(`${c.name || c.id}: ${c.description || ""}`.trim());
    }
    const sound = project.sound || {};
    if (sound.music && sound.music !== "off") {
      parts.push(`Background music: ${sound.music}`);
    }
    return parts.filter(Boolean).join("\n") || shot.beat || project.script.slice(0, 300);
  }

  function applyPatch(project, body) {
    if (body.base_revision !== project.revision) {
      return { conflict: true };
    }
    const changes = body.changes || {};
    if (changes.title !== undefined) project.title = String(changes.title);
    if (changes.script !== undefined) {
      if (project.script !== String(changes.script) && project.scene_plan) {
        project.scene_plan_stale = true;
      }
      project.script = String(changes.script);
    }
    if (changes.sound !== undefined && changes.sound) {
      project.sound = { ...(project.sound || {}), ...changes.sound };
    }
    if (changes.color_grade !== undefined) {
      project.color_grade = changes.color_grade;
    }
    if (changes.scene_plan && project.scene_plan) {
      Object.assign(project.scene_plan, changes.scene_plan);
    }
    if (changes.shots && typeof changes.shots === "object") {
      const byId = new Map((project.shots || []).map((s) => [s.id, s]));
      for (const [sid, patch] of Object.entries(changes.shots)) {
        const shot = byId.get(sid);
        if (!shot || !patch) continue;
        for (const [k, v] of Object.entries(patch)) {
          if (k === "plan") {
            if (v === null) {
              shot.plan = null;
            } else {
              shot.plan = { ...(shot.plan || { mode: "t2v", duration: shot.duration || 6, ratio: "16:9", resolution: h3Resolution, hard_cut: true }), ...v };
            }
          } else {
            shot[k] = v;
          }
        }
        shot.state_revision = (shot.state_revision || 0) + 1;
      }
    }
    project.revision += 1;
    project.updated_at = nowSec();
    return { conflict: false };
  }

  async function handleCloudApi(url, init) {
    const path = url.pathname;
    const method = (init?.method || "GET").toUpperCase();
    const bodyText = typeof init?.body === "string" ? init.body : "";
    const body = bodyText ? JSON.parse(bodyText) : {};

    if (path === "/api/studio/voices" && method === "GET") {
      return jsonResponse({
        voices: [
          { id: 1, label: "自然女声 (云端 H3 提示词)" },
          { id: 2, label: "沉稳男声 (云端 H3 提示词)" },
        ],
        cloud: true,
      });
    }
    if (path === "/api/studio/voice" && method === "POST") {
      return jsonResponse({ detail: "云端版使用 MiniMax H3 原生音色提示词；本地 WAV 试听需运行本机 Realizer 服务。" }, 501);
    }

    if (path === "/api/film-tasks" && method === "GET") {
      const showcaseVideos = await fetchShowcaseVideos();
      const historyTasks = loadTaskHistory();
      const tasks = [
        ...historyTasks.map((t) => ({
          id: t.id,
          title: t.title || t.id,
          status: t.status || "unknown",
        })),
        ...showcaseVideos.map((v) => ({
          id: `showcase:${v.id}`,
          title: v.title,
          status: "complete",
        })),
      ];
      return jsonResponse({ tasks, errors: [] });
    }

    const store = loadStore();

    if (path === "/api/projects" && method === "GET") {
      const showcaseVideos = await fetchShowcaseVideos();
      const merged = { ...store };
      for (const v of showcaseVideos) {
        const pid = `showcase-${v.id}`;
        if (!merged[pid]) merged[pid] = showcaseToProject(v);
      }
      const items = Object.values(merged)
        .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))
        .map(summarizeProject);
      return jsonResponse({ projects: items });
    }

    if (path === "/api/projects" && method === "POST") {
      const title = (body.title || "").trim() || "未命名云端项目";
      const script = String(body.script || "").trim();
      if (!script) return jsonResponse({ detail: "请输入剧本或故事创意" }, 422);
      const id = slugId(title);
      const ts = nowSec();
      const project = {
        id,
        title,
        status: "draft",
        script,
        revision: 0,
        created_at: ts,
        updated_at: ts,
        scene_plan_stale: false,
        scene_plan: null,
        shots: [],
        references: { actors: {}, costumes: {}, scenes: {} },
        sound: { original_db: 0, voices: {}, music: "off", music_db: -16, effects: false, enable_dubbing: false },
        color_grade: null,
        edits: [],
        chat: [],
        active_job: null,
        last_job: null,
        master: null,
      };
      store[id] = project;
      saveStore(store);
      return jsonResponse({ project: serializeProject(project) });
    }

    if (path === "/api/projects/import" && method === "POST") {
      const taskId = String(body.task_id || "").trim();
      if (!taskId) return jsonResponse({ detail: "请输入 MiniMax Task ID" }, 422);
      if (taskId.startsWith("showcase:")) {
        const sid = taskId.slice("showcase:".length);
        const showcaseVideos = await fetchShowcaseVideos();
        const found = showcaseVideos.find((v) => v.id === sid);
        if (!found) return jsonResponse({ detail: "未找到对应展示视频" }, 404);
        const proj = showcaseToProject(found);
        proj.id = slugId(found.title);
        proj.showcase = false;
        store[proj.id] = proj;
        saveStore(store);
        return jsonResponse({ project: serializeProject(proj) });
      }
      try {
        const queried = await callH3("query", { id: taskId });
        upsertTaskHistory({
          id: taskId,
          region: apiRegion,
          title: `导入任务 ${taskId.slice(0, 12)}`,
          shot: 1,
          status: queried.status,
          url: queried.url || null,
        });
        const ts = nowSec();
        const id = slugId(`task-${taskId.slice(0, 10)}`);
        const project = {
          id,
          title: `导入任务 ${taskId.slice(0, 16)}`,
          status: queried.url ? "complete" : "scene_ready",
          script: `从云端 MiniMax 任务 ${taskId} 导入。`,
          revision: 0,
          created_at: ts,
          updated_at: ts,
          scene_plan_stale: false,
          scene_plan: {
            title: `导入任务 ${taskId.slice(0, 16)}`,
            logline: "",
            characters: [],
            scenes: [{ title: "导入场景", location: "导入场景", setting: "", description: "" }],
          },
          shots: [
            {
              id: "shot_1",
              scene_index: 0,
              beat: `MiniMax 任务 ${taskId}`,
              characters: [],
              duration: 5,
              dialogue: [],
              screen_text: [],
              shot_design: "",
              prompt_brief: "",
              continuity: "hard_cut",
              from_shot: null,
              reference_first_frame: null,
              allow_static: false,
              plan: {
                prompt: `Imported MiniMax task ${taskId}`,
                mode: "t2v",
                duration: 5,
                ratio: "16:9",
                resolution: h3Resolution,
                hard_cut: true,
                rationale: "Imported cloud task",
                effective_continuity: "hard_cut",
                first_frame_source: null,
                first_frame_attempt: null,
              },
              storyboard_prompt: null,
              continuity_warning: null,
              attempts: queried.url
                ? [{
                    attempt: 1,
                    seed: 1,
                    clip_url: queried.url,
                    contact_sheet_url: null,
                    state_revision: 0,
                    technical: { passed: true, provider: "MiniMax-H3-Cloud", task_id: taskId },
                    technical_pass: true,
                    review: { accepted: true, score: 85, summary: "从历史任务导入的视频。" },
                    accepted: true,
                    error: null,
                    created_at: ts,
                  }]
                : [],
              selected_attempt: queried.url ? 1 : null,
              selected_frame: null,
              status: queried.url ? "accepted" : "planned",
              state_revision: 0,
              plan_stale: false,
              stale: false,
            },
          ],
          references: { actors: {}, costumes: {}, scenes: {} },
          sound: { original_db: 0, voices: {}, music: "off", music_db: -16, effects: false, enable_dubbing: false },
          color_grade: null,
          edits: [],
          chat: [],
          active_job: null,
          last_job: null,
          master: queried.url
            ? { url: queried.url, poster_url: null, technical: { passed: true, task_id: taskId }, created_at: ts }
            : null,
        };
        store[id] = project;
        saveStore(store);
        return jsonResponse({ project: serializeProject(project) });
      } catch (err) {
        return jsonResponse({ detail: err.message }, 502);
      }
    }

    const match = path.match(/^\/api\/projects\/([^/]+)(?:\/(.*))?$/);
    if (!match) return jsonResponse({ detail: "Not found" }, 404);
    const pid = decodeURIComponent(match[1]);
    const rest = match[2] || "";
    let project = store[pid];
    if (!project && pid.startsWith("showcase-")) {
      const showcaseVideos = await fetchShowcaseVideos();
      const found = showcaseVideos.find((v) => `showcase-${v.id}` === pid);
      if (found) project = showcaseToProject(found);
    }
    if (!project) return jsonResponse({ detail: "项目不存在" }, 404);

    if (!rest && method === "GET") {
      return jsonResponse({ project: serializeProject(project) });
    }
    if (!rest && method === "DELETE") {
      delete store[pid];
      saveStore(store);
      return jsonResponse({ deleted: pid });
    }
    if (!rest && method === "PATCH") {
      const res = applyPatch(project, body);
      if (res.conflict) {
        return jsonResponse({ detail: "项目版本已变更，请刷新后重试。" }, 409);
      }
      saveStore(store);
      return jsonResponse({ project: serializeProject(project) });
    }
    if (rest === "cancel" && method === "POST") {
      project.active_job = null;
      saveStore(store);
      return jsonResponse({ project: serializeProject(project) });
    }
    if (rest === "chat" && method === "POST") {
      return jsonResponse({
        detail: "云端版暂不支持本地 Agent CLI 对话改稿；请直接在“剧本 / 镜头设计 / 视频制作”表单编辑，或使用“生成分镜”。",
      }, 501);
    }

    if (rest === "references" && method === "POST") {
      const { kind, target, data_url } = body;
      const bucketKey = { actor: "actors", costume: "costumes", scene: "scenes" }[kind];
      if (!bucketKey || !target || typeof data_url !== "string" || !data_url.startsWith("data:image/")) {
        return jsonResponse({ detail: "请上传有效的 PNG/JPEG 图片" }, 422);
      }
      project.references = project.references || { actors: {}, costumes: {}, scenes: {} };
      project.references[bucketKey][target] = data_url;
      project.revision += 1;
      project.updated_at = nowSec();
      saveStore(store);
      return jsonResponse({ project: serializeProject(project) });
    }

    const refDel = rest.match(/^references\/([^/]+)\/(.+)$/);
    if (refDel && method === "DELETE") {
      const bucketKey = { actor: "actors", costume: "costumes", scene: "scenes" }[decodeURIComponent(refDel[1])];
      const target = decodeURIComponent(refDel[2]);
      if (bucketKey && project.references?.[bucketKey]) {
        const removed = project.references[bucketKey][target];
        delete project.references[bucketKey][target];
        for (const s of project.shots || []) {
          if (s.reference_first_frame === removed) s.reference_first_frame = null;
        }
      }
      project.revision += 1;
      project.updated_at = nowSec();
      saveStore(store);
      return jsonResponse({ project: serializeProject(project) });
    }

    if (rest === "plan-scene" && method === "POST") {
      const jobId = `cloud-plan-${Date.now()}`;
      const started = nowSec();
      project.active_job = { id: jobId, kind: "plan_scene", shot_id: null, status: "running", started_at: started };
      saveStore(store);
      try {
        const res = await callH3("write", { idea: project.script.slice(0, 1800), shots: 4, duration: 5 });
        const sc = res.script || {};
        const actors = Object.entries(sc.actors || {}).map(([name, info]) => ({
          id: name,
          name,
          description: `${info.appearance || ""} ${info.costume || ""}`.trim(),
        }));
        const sceneEntries = Object.entries(sc.scenes || {});
        const sceneIndexByKey = new Map(sceneEntries.map(([k], idx) => [k, idx]));
        const scenes = sceneEntries.map(([k, info]) => ({
          title: info.title || k,
          location: info.title || k,
          setting: info.setting || "",
          description: info.setting || "",
        }));
        const shots = (sc.shots || []).map((s, idx) => ({
          id: `shot_${idx + 1}`,
          scene_index: sceneIndexByKey.get(s.scene) ?? 0,
          beat: s.action || `镜头 ${idx + 1}`,
          characters: Array.isArray(s.cast) ? s.cast : [],
          duration: 5,
          dialogue: [],
          screen_text: [],
          shot_design: `${s.lens_mm || 50}mm, ${s.movement || "slow dolly"}, ${s.lighting || ""}`.trim(),
          prompt_brief: s.outcome || "",
          continuity: "hard_cut",
          from_shot: null,
          reference_first_frame: null,
          allow_static: false,
          plan: null,
          storyboard_prompt: null,
          continuity_warning: null,
          attempts: [],
          selected_attempt: null,
          selected_frame: null,
          status: "needs_plan",
          state_revision: 0,
          plan_stale: false,
          stale: false,
        }));
        if (sc.title) project.title = sc.title;
        project.scene_plan = {
          title: sc.title || project.title,
          logline: sc.logline || "",
          characters: actors,
          scenes: scenes.length ? scenes : [{ title: "主场景", location: "主场景", setting: "", description: "" }],
        };
        project.shots = shots;
        project.scene_plan_stale = false;
        project.status = "scene_ready";
        project.active_job = null;
        project.last_job = { id: jobId, kind: "plan_scene", shot_id: null, status: "succeeded", started_at: started, finished_at: nowSec(), error: null };
        project.revision += 1;
        project.updated_at = nowSec();
        saveStore(store);
        return jsonResponse({ job: project.last_job });
      } catch (err) {
        project.active_job = null;
        project.last_job = { id: jobId, kind: "plan_scene", shot_id: null, status: "failed", started_at: started, finished_at: nowSec(), error: err.message };
        saveStore(store);
        return jsonResponse({ detail: err.message }, 502);
      }
    }

    const shotAction = rest.match(/^shots\/([^/]+)\/(plan|generate|accept)$/);
    if (shotAction && method === "POST") {
      const sid = decodeURIComponent(shotAction[1]);
      const action = shotAction[2];
      const shotIndex = (project.shots || []).findIndex((s) => s.id === sid);
      const shot = shotIndex >= 0 ? project.shots[shotIndex] : null;
      if (!shot) return jsonResponse({ detail: `镜头不存在: ${sid}` }, 404);

      if (action === "plan") {
        const prompt = composeShotPrompt(project, shot);
        shot.plan = {
          prompt,
          mode: shot.reference_first_frame ? "i2v" : "t2v",
          duration: Math.max(4, Math.min(15, Number(shot.duration) || 5)),
          ratio: "16:9",
          resolution: h3Resolution,
          hard_cut: true,
          rationale: "Cloud BYOK prompt",
          effective_continuity: "hard_cut",
          first_frame_source: null,
          first_frame_attempt: null,
        };
        shot.status = "planned";
        shot.plan_stale = false;
        project.last_job = { id: `cloud-plan-${Date.now()}`, kind: "plan_shot", shot_id: sid, status: "succeeded", started_at: nowSec(), finished_at: nowSec(), error: null };
        project.revision += 1;
        project.updated_at = nowSec();
        saveStore(store);
        return jsonResponse({ job: project.last_job });
      }

      if (action === "generate") {
        if (!shot.plan?.prompt) {
          return jsonResponse({ detail: "请先规划本镜提示词后再生成视频" }, 409);
        }
        const jobId = `cloud-gen-${Date.now()}`;
        const started = nowSec();
        project.active_job = { id: jobId, kind: "generate", shot_id: sid, status: "running", started_at: started };
        shot.status = "generating";
        saveStore(store);
        try {
          const duration = Math.max(4, Math.min(15, Number(shot.plan.duration) || 5));
          const createReq = {
            prompt: shot.plan.prompt,
            model: h3Model,
            resolution: h3Resolution,
            duration,
            ratio: shot.plan.ratio || "16:9",
          };
          if (shot.reference_first_frame && shot.reference_first_frame.startsWith("data:image/")) {
            createReq.image = shot.reference_first_frame;
          }
          if (shot.reference_last_frame && shot.reference_last_frame.startsWith("data:image/")) {
            createReq.last_image = shot.reference_last_frame;
          }
          const created = await callH3("create", createReq);
          const taskId = created.id;
          const usedRegion = apiRegion;
          upsertTaskHistory({
            id: taskId,
            region: usedRegion,
            title: project.title,
            shot: shotIndex + 1,
            status: "queued",
          });

          (async () => {
            try {
              for (let i = 0; i < 120; i += 1) {
                await new Promise((r) => setTimeout(r, 5000));
                const queried = await callH3("query", { id: taskId }, usedRegion);
                upsertTaskHistory({
                  id: taskId,
                  region: usedRegion,
                  title: project.title,
                  shot: shotIndex + 1,
                  status: queried.status,
                  ...(queried.url ? { url: queried.url } : {}),
                });
                if (queried.status === "succeeded" && queried.url) {
                  const latest = loadStore();
                  const cur = latest[pid];
                  if (!cur) return;
                  const curShot = (cur.shots || []).find((s) => s.id === sid);
                  if (!curShot) return;
                  const attemptNo = (curShot.attempts?.length || 0) + 1;
                  curShot.attempts.push({
                    attempt: attemptNo,
                    seed: body.seed || attemptNo,
                    clip_url: queried.url,
                    contact_sheet_url: null,
                    state_revision: curShot.state_revision || 0,
                    technical: { passed: true, provider: "MiniMax-H3-Cloud", task_id: taskId },
                    technical_pass: true,
                    review: { accepted: true, score: 85, summary: "云端 MiniMax H3 生成完成，请人工预览后决定是否接受。" },
                    accepted: false,
                    error: null,
                    created_at: nowSec(),
                  });
                  curShot.status = "needs_review";
                  cur.active_job = null;
                  cur.last_job = { id: jobId, kind: "generate", shot_id: sid, status: "succeeded", started_at: started, finished_at: nowSec(), error: null };
                  cur.revision += 1;
                  cur.updated_at = nowSec();
                  saveStore(latest);
                  return;
                }
                if (["failed", "cancelled", "expired"].includes(queried.status)) {
                  throw new Error(`MiniMax 任务状态：${queried.status}`);
                }
              }
              throw new Error("MiniMax 查询超时，请稍后重试");
            } catch (err) {
              const latest = loadStore();
              const cur = latest[pid];
              if (!cur) return;
              cur.active_job = null;
              cur.last_job = { id: jobId, kind: "generate", shot_id: sid, status: "failed", started_at: started, finished_at: nowSec(), error: err.message };
              saveStore(latest);
            }
          })();

          return jsonResponse({ job: project.active_job });
        } catch (err) {
          project.active_job = null;
          shot.status = "planned";
          project.last_job = { id: jobId, kind: "generate", shot_id: sid, status: "failed", started_at: started, finished_at: nowSec(), error: err.message };
          saveStore(store);
          return jsonResponse({ detail: err.message }, 502);
        }
      }

      if (action === "accept") {
        const num = body.attempt ?? shot.attempts?.[shot.attempts.length - 1]?.attempt;
        const found = (shot.attempts || []).find((a) => a.attempt === num);
        if (!found) return jsonResponse({ detail: "未找到对应候选版本" }, 404);
        for (const a of shot.attempts) a.accepted = a.attempt === num;
        shot.selected_attempt = num;
        shot.status = "accepted";
        shot.stale = false;
        project.revision += 1;
        project.updated_at = nowSec();
        saveStore(store);
        return jsonResponse({ project: serializeProject(project) });
      }
    }

    if (rest === "mix" && method === "POST") {
      const acceptedClips = [];
      for (const s of project.shots || []) {
        const a = (s.attempts || []).find((item) => item.attempt === s.selected_attempt && item.clip_url);
        if (!a) return jsonResponse({ detail: `镜头 ${s.id} 尚未接受有效候选` }, 409);
        acceptedClips.push(a.clip_url);
      }
      if (!acceptedClips.length) return jsonResponse({ detail: "至少需要一个镜头才能合成" }, 409);
      project.master = {
        url: acceptedClips[0],
        poster_url: null,
        technical: { passed: true, mode: "cloud-byok", clips: acceptedClips },
        created_at: nowSec(),
      };
      project.status = "complete";
      project.last_job = { id: `cloud-mix-${Date.now()}`, kind: "mix", shot_id: null, status: "succeeded", started_at: nowSec(), finished_at: nowSec(), error: null };
      project.revision += 1;
      project.updated_at = nowSec();
      saveStore(store);
      return jsonResponse({ job: project.last_job });
    }

    if (rest === "edits" && method === "POST") {
      return jsonResponse({ detail: "云端 Worker 不含 FFmpeg；后期剪辑导出请在本机运行 Realizer 服务。" }, 501);
    }
    if (rest.endsWith("/previs") && method === "POST") {
      return jsonResponse({ detail: "Bob 3D 预演需要本机二进制；请在本地运行 Realizer 服务使用 3D 预演。" }, 501);
    }

    return jsonResponse({ detail: "云端模式暂不支持该接口" }, 501);
  }

  window.fetch = function cloudFetch(input, init) {
    const rawUrl = typeof input === "string" ? input : input?.url || "";
    let parsed;
    try {
      parsed = new URL(rawUrl, window.location.origin);
    } catch {
      return nativeFetch(input, init);
    }
    if (
      parsed.origin === window.location.origin &&
      (parsed.pathname.startsWith("/api/projects") ||
        parsed.pathname.startsWith("/api/studio/") ||
        parsed.pathname === "/api/film-tasks")
    ) {
      return handleCloudApi(parsed, init);
    }
    return nativeFetch(input, init);
  };

  function makeModal(title) {
    let dialog = document.getElementById("cloud-modal");
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.id = "cloud-modal";
      dialog.style.cssText =
        "max-width:760px;width:92vw;max-height:86vh;overflow:auto;border:1px solid #2c3440;border-radius:12px;background:#11151b;color:#e6e8eb;padding:18px;";
      document.body.append(dialog);
    }
    dialog.replaceChildren();
    dialog.setAttribute("aria-label", title);
    dialog.classList.toggle("cloud-settings", title === "设置");
    dialog.scrollTop = 0;
    const head = document.createElement("div");
    head.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px;";
    const h = document.createElement("h2");
    h.textContent = title;
    h.style.margin = "0";
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "button button--secondary";
    closeBtn.textContent = "关闭 ×";
    closeBtn.onclick = () => dialog.close();
    if (title !== "设置") {
      const back = document.createElement("button");
      back.type = "button";
      back.className = "button";
      back.textContent = "‹ 设置";
      back.onclick = showSettings;
      head.append(back);
      h.style.flex = "1";
    }
    head.append(h, closeBtn);
    const body = document.createElement("div");
    dialog.append(head, body);
    if (!dialog.open) dialog.showModal();
    return { dialog, body };
  }

  function showHistoryModal() {
    const { body } = makeModal("历史任务与视频（MiniMax H3）");
    const statusEl = document.createElement("p");
    statusEl.className = "field-hint";
    statusEl.textContent = "展示保存在本机浏览器的所有 MiniMax H3 任务记录；支持刷新状态、在线播放、下载或手动输入历史 Task ID 查询。";
    body.append(statusEl);

    const lookupRow = document.createElement("div");
    lookupRow.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 14px;";
    const idInput = document.createElement("input");
    idInput.className = "field-input";
    idInput.style.flex = "1";
    idInput.placeholder = "输入已有 MiniMax Task ID 手动查询并加入历史…";
    const lookupBtn = document.createElement("button");
    lookupBtn.type = "button";
    lookupBtn.className = "button button--primary";
    lookupBtn.textContent = "查询 Task ID";
    lookupBtn.onclick = async () => {
      const tid = idInput.value.trim();
      if (!tid) return;
      statusEl.textContent = `正在查询 ${tid}…`;
      try {
        const res = await callH3("query", { id: tid });
        upsertTaskHistory({
          id: tid,
          region: apiRegion,
          title: `手动查询 ${tid.slice(0, 12)}`,
          shot: 1,
          status: res.status,
          url: res.url || null,
        });
        showHistoryModal();
      } catch (err) {
        statusEl.textContent = `查询失败：${err.message}`;
      }
    };
    lookupRow.append(idInput, lookupBtn);
    body.append(lookupRow);

    const player = document.createElement("video");
    player.controls = true;
    player.playsInline = true;
    player.hidden = true;
    player.style.cssText = "width:100%;max-height:360px;border-radius:8px;margin-bottom:12px;background:#000;";
    body.append(player);

    const items = loadTaskHistory();
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "field-hint";
      empty.textContent = "当前浏览器暂无本地任务记录。你可以在上方输入 MiniMax Task ID 查询，或打开「我的电影库 (R2)」查看云端已保存的影片。";
      body.append(empty);
      return;
    }

    const list = document.createElement("div");
    list.style.cssText = "display:grid;gap:10px;";
    for (const item of items) {
      const card = document.createElement("div");
      card.style.cssText = "border:1px solid #262c36;border-radius:8px;padding:10px;display:flex;flex-wrap:wrap;align-items:center;gap:8px;justify-content:space-between;";
      const meta = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `${item.title || "未命名"} · 第 ${item.shot || 1} 镜`;
      const sub = document.createElement("div");
      sub.className = "field-hint";
      sub.textContent = `ID: ${item.id} · ${item.region || "global"} · 状态: ${item.status || "unknown"}`;
      meta.append(title, sub);

      const actions = document.createElement("div");
      actions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
      const refreshBtn = document.createElement("button");
      refreshBtn.type = "button";
      refreshBtn.className = "button button--secondary";
      refreshBtn.textContent = "查询最新视频";
      refreshBtn.onclick = async () => {
        statusEl.textContent = `正在查询 ${item.id}…`;
        try {
          const res = await callH3("query", { id: item.id }, item.region || apiRegion);
          upsertTaskHistory({ ...item, status: res.status, url: res.url || item.url || null });
          showHistoryModal();
        } catch (err) {
          statusEl.textContent = `查询失败：${err.message}`;
        }
      };
      actions.append(refreshBtn);

      if (item.url) {
        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "button button--primary";
        playBtn.textContent = "播放";
        playBtn.onclick = () => {
          player.src = item.url;
          player.hidden = false;
          void player.play().catch(() => {});
        };
        const dl = document.createElement("a");
        dl.className = "button button--secondary";
        dl.href = item.url;
        dl.target = "_blank";
        dl.rel = "noopener noreferrer";
        dl.textContent = "打开 MP4 ↗";
        actions.append(playBtn, dl);
      }

      card.append(meta, actions);
      list.append(card);
    }
    body.append(list);
  }

  async function showLibraryModal() {
    const { body } = makeModal("我的个人电影库（Cloudflare R2）");
    const statusEl = document.createElement("p");
    statusEl.className = "field-hint";
    body.append(statusEl);

    if (!libraryKey) {
      statusEl.textContent = "请输入管理员签发的个人电影库登录码（rz_...），或选择登录码 .txt 文件。登录码仅保留在当前标签页内存中。";
      const row = document.createElement("div");
      row.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;";
      const keyInput = document.createElement("input");
      keyInput.type = "password";
      keyInput.className = "field-input";
      keyInput.style.flex = "1";
      keyInput.placeholder = "输入 rz_... 电影库登录码";
      const fileInput = document.createElement("input");
      fileInput.type = "file";
      fileInput.accept = ".txt";
      fileInput.onchange = async () => {
        const f = fileInput.files?.[0];
        if (f && f.size < 256) keyInput.value = (await f.text()).trim();
      };
      const loginBtn = document.createElement("button");
      loginBtn.type = "button";
      loginBtn.className = "button button--primary";
      loginBtn.textContent = "登录电影库";
      loginBtn.onclick = async () => {
        const secret = keyInput.value.trim();
        if (!secret) return;
        statusEl.textContent = "正在验证电影库登录码…";
        try {
          await callLibrary("projects", "GET", undefined, secret);
          libraryKey = secret;
          void showLibraryModal();
        } catch (err) {
          statusEl.textContent = `登录失败：${err.message}`;
        }
      };
      row.append(keyInput, loginBtn);
      body.append(row, fileInput);
      return;
    }

    statusEl.textContent = "正在加载 R2 电影库项目与视频…";
    const player = document.createElement("video");
    player.controls = true;
    player.playsInline = true;
    player.hidden = true;
    player.style.cssText = "width:100%;max-height:360px;border-radius:8px;margin:10px 0;background:#000;";
    body.append(player);

    try {
      const { items = [] } = await callLibrary("projects", "GET");
      statusEl.textContent = items.length
        ? `共找到 ${items.length} 个云端电影库项目。`
        : "电影库中暂无已保存项目。";

      const list = document.createElement("div");
      list.style.cssText = "display:grid;gap:10px;margin-top:10px;";
      for (const item of items) {
        const card = document.createElement("div");
        card.style.cssText = "border:1px solid #262c36;border-radius:8px;padding:12px;display:flex;flex-direction:column;gap:8px;";
        const title = document.createElement("strong");
        title.textContent = `${item.title || item.id}`;
        const meta = document.createElement("span");
        meta.className = "field-hint";
        meta.textContent = `片段数：${item.clips || 0} · ${item.movie ? "含成片" : "无成片"} · 更新：${item.updated ? new Date(item.updated).toLocaleString() : "未知"}`;
        const actions = document.createElement("div");
        actions.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;";

        const playMovieBtn = document.createElement("button");
        playMovieBtn.type = "button";
        playMovieBtn.className = "button button--primary";
        playMovieBtn.textContent = "加载并播放视频";
        playMovieBtn.onclick = async () => {
          statusEl.textContent = `正在从 R2 读取《${item.title}》的视频…`;
          try {
            const detail = await callLibrary(`projects/${item.id}`, "GET");
            const mediaId = detail.movie || detail.clips?.[0];
            if (!mediaId) {
              statusEl.textContent = "该项目尚未保存视频文件。";
              return;
            }
            const url = await getLibraryMediaUrl(mediaId);
            player.src = url;
            player.hidden = false;
            void player.play().catch(() => {});
            statusEl.textContent = `正在播放《${item.title}》${detail.movie ? "（成片）" : "（第 1 镜片段）"}。`;
          } catch (err) {
            statusEl.textContent = `读取失败：${err.message}`;
          }
        };
        actions.append(playMovieBtn);

        const importBtn = document.createElement("button");
        importBtn.type = "button";
        importBtn.className = "button button--secondary";
        importBtn.textContent = "导入到 Studio 编辑";
        importBtn.onclick = async () => {
          statusEl.textContent = `正在导入《${item.title}》到 Studio…`;
          try {
            const detail = await callLibrary(`projects/${item.id}`, "GET");
            const proj = convertLegacyDraftToProject(detail.draft, `r2-${item.id.slice(0, 12)}`);
            if (detail.movie) {
              const movieUrl = await getLibraryMediaUrl(detail.movie);
              proj.master = {
                url: movieUrl,
                poster_url: null,
                technical: { passed: true, source: "r2-library", project_id: item.id },
                created_at: nowSec(),
              };
              proj.status = "complete";
            }
            const store = loadStore();
            store[proj.id] = proj;
            saveStore(store);
            window.location.assign(`/studio/${encodeURIComponent(proj.id)}?tab=script`);
          } catch (err) {
            statusEl.textContent = `导入失败：${err.message}`;
          }
        };
        actions.append(importBtn);

        if (item.share?.token) {
          const shareLink = document.createElement("a");
          shareLink.className = "button button--secondary";
          shareLink.href = `/s/${item.share.token}`;
          shareLink.target = "_blank";
          shareLink.rel = "noopener noreferrer";
          shareLink.textContent = "打开分享视频 ↗";
          actions.append(shareLink);
        }

        card.append(title, meta, actions);
        list.append(card);
      }
      body.append(list);

      const logoutBtn = document.createElement("button");
      logoutBtn.type = "button";
      logoutBtn.className = "button button--secondary";
      logoutBtn.style.marginTop = "12px";
      logoutBtn.textContent = "退出电影库";
      logoutBtn.onclick = () => {
        libraryKey = "";
        void showLibraryModal();
      };
      body.append(logoutBtn);
    } catch (err) {
      statusEl.textContent = `加载电影库失败：${err.message}`;
    }
  }

  async function showSettings() {
    const health = await getServiceHealth();
    const isP2 = health.mode === "p2";
    const { body, dialog } = makeModal("设置");
    if (isP2) {
      const needKey = Boolean(health.access_key_required);
      body.innerHTML = `
        <div class="cloud-links">
          <button class="button" id="settings-history">历史任务与视频</button>
          <button class="button" id="settings-library">我的电影库 (R2)</button>
        </div>
        <p class="field-hint" style="margin:0 0 12px;">
          已连接云端创作服务，开箱即用，无需配置 API Key。
        </p>
        <form class="cloud-options">
          <label>输出分辨率<select name="resolution" class="text-input">
            <option value="768P">768P（高清）</option>
            <option value="480P">480P（快速）</option>
          </select></label>
          ${needKey ? `<label class="cloud-key">访问密钥 (Access Key)
            <input type="password" name="key" autocomplete="off" class="text-input" placeholder="输入访问密钥">
            <span class="field-hint">仅保存在当前浏览器会话中。观看公开影片无需密钥。</span>
          </label>` : ""}
          <div class="cloud-save">
            ${needKey ? '<button type="button" class="button" id="settings-clear">清除密钥</button>' : ""}
            <button type="submit" class="button button--primary">保存设置</button>
          </div>
        </form>`;
    } else {
      body.innerHTML = `
        <div class="cloud-links">
          <button class="button" id="settings-history">历史任务与视频</button>
          <button class="button" id="settings-library">我的电影库 (R2)</button>
        </div>
        <form class="cloud-options">
          <label>服务区域<select name="region" class="text-input">
            <option value="global">国际 · minimax.io</option>
            <option value="cn">中国 · minimax.cn</option>
          </select></label>
          <label>视频模型<select name="model" class="text-input">
            <option value="MiniMax-H3-Highspeed">H3-Highspeed</option>
            <option value="MiniMax-H3">H3</option>
          </select></label>
          <label class="cloud-key">MiniMax API Key
            <input type="password" name="key" autocomplete="off" class="text-input" placeholder="输入 API Key">
            <span class="field-hint">仅在当前标签页使用。观看公开影片无需密钥。</span>
          </label>
          <div class="cloud-save">
            <button type="button" class="button" id="settings-clear">清除密钥</button>
            <button type="submit" class="button button--primary">保存设置</button>
          </div>
        </form>`;
    }
    const history = body.querySelector("#settings-history");
    const count = loadTaskHistory().length;
    if (count) history.textContent += ` (${count})`;
    history.onclick = showHistoryModal;
    const library = body.querySelector("#settings-library");
    if (libraryKey) library.textContent = "我的电影库 · 已登录";
    library.onclick = showLibraryModal;
    const form = body.querySelector("form");
    const clear = body.querySelector("#settings-clear");
    if (isP2) {
      const { resolution, key } = form.elements;
      resolution.value = h3Resolution;
      if (clear && key) {
        clear.hidden = !accessKey;
        if (accessKey) key.placeholder = "已设置，留空保留当前访问密钥";
        clear.onclick = () => {
          setAccessKey("");
          key.value = "";
          key.placeholder = "输入访问密钥";
          clear.hidden = true;
        };
      }
      form.onsubmit = (event) => {
        event.preventDefault();
        h3Resolution = resolution.value;
        if (key && key.value.trim()) setAccessKey(key.value);
        if (key) key.value = "";
        dialog.close();
      };
    } else {
      const { region, model, key } = form.elements;
      region.value = apiRegion;
      model.value = h3Model;
      clear.hidden = !apiKey;
      if (apiKey) key.placeholder = "已设置，留空保留当前密钥";
      clear.onclick = () => {
        apiKey = "";
        key.value = "";
        key.placeholder = "输入 API Key";
        clear.hidden = true;
      };
      form.onsubmit = (event) => {
        event.preventDefault();
        apiRegion = region.value;
        h3Model = model.value;
        if (key.value.trim()) apiKey = key.value.trim();
        key.value = "";
        dialog.close();
      };
    }
    dialog.onclose = () => dialog.replaceChildren();
    history.focus();
  }

  const STUDIO_SAMPLES = [
    {
      title: "雨夜末班电车",
      script: "深夜十一点半，细雨中的老城电车站。穿浅米色风衣、留齐肩短发的年轻女孩林夏，手里提着一盒热气腾腾的桂花糕，在雨幕中奔向即将关门的墨绿色复古电车。车厢暖黄灯光摇曳，靠窗戴圆框眼镜的老人抱着橘猫打盹。林夏上车收伞时，橘猫跳到过道蹭她的鞋尖，老人笑着递来纸巾。电车鸣响清脆铃声，缓缓驶入霓虹倒映的雨夜长街。",
    },
    {
      title: "云海石桥晨雾",
      script: "清晨破晓的群山云海之间，青苔石拱古桥横跨深谷。穿靛蓝布衣的年轻画师背着画筒走上石桥，在桥中央停步展开素描本，金色朝阳突然冲破云层照亮漫山松林，几只白鹭贴着雾面掠过桥下。画师微微抬头迎向晨光，露出会心微笑。",
    },
  ];
  let studioSampleIdx = 0;

  function attachStudioSampleButton() {
    const form = document.getElementById("new-project");
    const submitBtn = document.getElementById("create-project-submit");
    if (!form || !submitBtn || document.getElementById("studio-fill-sample")) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "studio-fill-sample";
    btn.className = "button button--secondary";
    btn.style.marginLeft = "8px";
    btn.textContent = "随机示例剧本 🎲";
    btn.onclick = async () => {
      btn.disabled = true;
      btn.textContent = "生成随机剧本中…";
      const status = document.getElementById("new-project-status");
      if (status) status.textContent = "正在用 Gemini 4 Neon 生成全新随机剧本…";
      let sample = null;
      try {
        const res = await callH3("sample", { kind: "director" });
        if (res?.sample?.prompt) {
          sample = { title: res.sample.title || "随机短片", script: res.sample.prompt };
        }
      } catch {
        sample = null;
      }
      if (!sample) {
        sample = STUDIO_SAMPLES[Math.floor(Math.random() * STUDIO_SAMPLES.length)];
      }
      const titleInput = document.getElementById("new-project-title");
      const scriptInput = document.getElementById("new-project-script");
      if (titleInput) titleInput.value = sample.title;
      if (scriptInput) {
        scriptInput.value = sample.script;
        scriptInput.focus();
      }
      if (status) {
        status.textContent = `已随机生成《${sample.title}》，点「创建项目」后即可生成分镜与视频。`;
      }
      btn.disabled = false;
      btn.textContent = "随机示例剧本 🎲";
    };
    submitBtn.insertAdjacentElement("afterend", btn);
  }

  window.addEventListener("DOMContentLoaded", () => {
    void getServiceHealth();
    const nav = document.querySelector(".header-nav");
    if (nav) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button button--secondary";
      button.textContent = "设置";
      button.setAttribute("aria-haspopup", "dialog");
      button.onclick = () => { void showSettings(); };
      nav.replaceChildren(button);
    }
    const app = document.getElementById("app");
    if (app && typeof MutationObserver !== "undefined") {
      new MutationObserver(() => attachStudioSampleButton()).observe(app, { childList: true, subtree: true });
    }
    attachStudioSampleButton();
  });
})();
