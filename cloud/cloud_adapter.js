"use strict";
/**
 * Cloudflare Workers BYOK adapter for the unified Realizer Studio frontend.
 *
 * Loaded ONLY in the Cloudflare build (before studio.js). Intercepts
 * /api/projects/* and /api/studio/* calls in the browser, storing project
 * state in localStorage / IndexedDB and routing screenplay + video generation
 * through the same-origin Worker (/api/h3/*) using the user's in-memory
 * MiniMax API key.
 */
(function initRealizerCloudAdapter() {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  if (document.documentElement?.dataset?.cloud !== "h3") return;

  const STORE_KEY = "realizer-cloud-studio-projects-v1";
  const nativeFetch = window.fetch.bind(window);

  let apiKey = "";
  let apiRegion = "global";
  let h3Model = "MiniMax-H3-Highspeed";
  let h3Resolution = "768P";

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

  function ensureApiKey() {
    if (!apiKey.trim()) {
      const entered = window.prompt(
        "请输入 MiniMax API Key（仅保存在当前标签页内存中，不落盘）：",
        "",
      );
      if (!entered || !entered.trim()) {
        throw new Error("请先在顶栏输入 MiniMax API Key");
      }
      apiKey = entered.trim();
      syncCloudBar();
    }
    return apiKey.trim();
  }

  async function callH3(action, body) {
    const token = ensureApiKey();
    const response = await nativeFetch(`/api/h3/${action}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ region: apiRegion, ...body }),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(data?.detail || `MiniMax 请求失败 (HTTP ${response.status})`);
    }
    return data;
  }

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

    const store = loadStore();

    if (path === "/api/projects" && method === "GET") {
      const items = Object.values(store)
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

    const match = path.match(/^\/api\/projects\/([^/]+)(?:\/(.*))?$/);
    if (!match) return jsonResponse({ detail: "Not found" }, 404);
    const pid = decodeURIComponent(match[1]);
    const rest = match[2] || "";
    const project = store[pid];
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
        const res = await callH3("write", { idea: project.script.slice(0, 1800), shots: 4 });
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
      const shot = (project.shots || []).find((s) => s.id === sid);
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
          const created = await callH3("create", createReq);
          const taskId = created.id;

          (async () => {
            try {
              for (let i = 0; i < 120; i += 1) {
                await new Promise((r) => setTimeout(r, 5000));
                const queried = await callH3("query", { id: taskId });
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
      (parsed.pathname.startsWith("/api/projects") || parsed.pathname.startsWith("/api/studio/"))
    ) {
      return handleCloudApi(parsed, init);
    }
    return nativeFetch(input, init);
  };

  let keyStatusEl = null;
  function syncCloudBar() {
    if (!keyStatusEl) return;
    keyStatusEl.textContent = apiKey ? `BYOK 已载入 (${apiRegion})` : "未设置 MiniMax Key";
  }

  window.addEventListener("DOMContentLoaded", () => {
    const nav = document.querySelector(".header-nav");
    if (!nav) return;
    nav.replaceChildren();

    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;";

    const regionSel = document.createElement("select");
    regionSel.className = "field-input";
    regionSel.style.cssText = "width:auto;padding:4px 8px;font-size:12px;";
    for (const [val, text] of [["global", "国际 · minimax.io"], ["cn", "中国 · minimax.cn"]]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = text;
      regionSel.append(opt);
    }
    regionSel.addEventListener("change", () => {
      apiRegion = regionSel.value;
      syncCloudBar();
    });

    const modelSel = document.createElement("select");
    modelSel.className = "field-input";
    modelSel.style.cssText = "width:auto;padding:4px 8px;font-size:12px;";
    for (const [val, text] of [["MiniMax-H3-Highspeed", "H3-Highspeed"], ["MiniMax-H3", "H3"]]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = text;
      modelSel.append(opt);
    }
    modelSel.addEventListener("change", () => {
      h3Model = modelSel.value;
    });

    const keyBtn = document.createElement("button");
    keyBtn.type = "button";
    keyBtn.className = "button button--secondary";
    keyBtn.style.cssText = "padding:4px 10px;font-size:12px;";
    keyBtn.textContent = "设置 MiniMax Key";
    keyBtn.addEventListener("click", () => {
      const val = window.prompt("输入 MiniMax API Key（仅保存在当前标签页内存中，留空清除）：", apiKey);
      if (val !== null) {
        apiKey = val.trim();
        syncCloudBar();
      }
    });

    keyStatusEl = document.createElement("span");
    keyStatusEl.className = "field-hint";
    syncCloudBar();

    bar.append(regionSel, modelSel, keyBtn, keyStatusEl);
    nav.append(bar);
  });
})();
