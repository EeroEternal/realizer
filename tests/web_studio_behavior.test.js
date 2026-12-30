"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const studioSource = fs.readFileSync(
  path.join(__dirname, "..", "web", "studio.js"),
  "utf8",
);

class FakeClassList {
  constructor(element) {
    this.element = element;
  }

  add(...names) {
    const values = new Set(this.element.className.split(/\s+/).filter(Boolean));
    names.forEach((name) => values.add(name));
    this.element.className = [...values].join(" ");
  }

  contains(name) {
    return this.element.className.split(/\s+/).includes(name);
  }
}

class FakeNode {
  constructor(tagName, fragment = false) {
    this.tagName = tagName.toUpperCase();
    this.isFragment = fragment;
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.classList = new FakeClassList(this);
    this._text = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.id = "";
  }

  set textContent(value) {
    for (const child of this.children) child.parentNode = null;
    this.children = [];
    this._text = String(value);
  }

  get textContent() {
    return this._text + this.children.map((child) => child.textContent).join("");
  }

  get firstChild() {
    return this.children[0] || null;
  }

  append(...nodes) {
    for (let node of nodes) {
      if (node === null || node === undefined) continue;
      if (node.isFragment) {
        this.append(...node.children.splice(0));
        continue;
      }
      if (typeof node === "string") {
        const text = new FakeNode("#text");
        text.textContent = node;
        node = text;
      }
      if (node.parentNode) {
        const previous = node.parentNode.children.indexOf(node);
        if (previous >= 0) node.parentNode.children.splice(previous, 1);
      }
      node.parentNode = this;
      this.children.push(node);
    }
  }

  remove() {
    if (!this.parentNode) return;
    const index = this.parentNode.children.indexOf(this);
    if (index >= 0) this.parentNode.children.splice(index, 1);
    this.parentNode = null;
  }

  replaceChildren(...nodes) {
    for (const child of this.children) child.parentNode = null;
    this.children = [];
    this._text = "";
    this.append(...nodes);
  }

  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === "id") this.id = String(value);
  }

  getAttribute(name) {
    return this.attributes[name] ?? null;
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  dispatch(type, values = {}) {
    const event = {
      target: this,
      currentTarget: this,
      preventDefault() {},
      ...values,
    };
    for (const listener of this.listeners.get(type) || []) {
      listener.call(this, event);
    }
  }

  focus() {
    this.focused = true;
  }
}

function walk(node, visit) {
  visit(node);
  for (const child of node.children || []) walk(child, visit);
}

function byId(root, id) {
  let found = null;
  walk(root, (node) => {
    if (!found && node.id === id) found = node;
  });
  return found;
}

function byClass(root, name) {
  const found = [];
  walk(root, (node) => {
    if (node.classList && node.classList.contains(name)) found.push(node);
  });
  return found;
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function jsonResponse(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return payload;
    },
  };
}

function makeProject() {
  return {
    id: "project-1",
    title: "Original title",
    status: "draft",
    script: "Original script",
    revision: 3,
    created_at: 100,
    updated_at: 100,
    scene_plan_stale: false,
    scene_plan: null,
    shots: [],
    chat: [],
    active_job: null,
    last_job: null,
    master: null,
    cover_url: null,
  };
}

function makeShotProject() {
  const shots = Array.from({ length: 7 }, (_, index) => ({
    id: `shot_${index + 1}`,
    scene_index: 0,
    beat: `Beat ${index + 1}`,
    characters: ["wang_miao"],
    duration: 6,
    dialogue: [`Line ${index + 1}`],
    screen_text: [],
    shot_design: `Design ${index + 1}`,
    prompt_brief: `Brief ${index + 1}`,
    continuity: "hard_cut",
    from_shot: null,
    allow_static: false,
    plan: null,
    storyboard_prompt: null,
    continuity_warning: null,
    attempts: [],
    selected_attempt: null,
    status: "needs_plan",
    state_revision: 0,
    plan_stale: index === 1,
    stale: index === 1,
  }));
  return {
    ...makeProject(),
    status: "scene_ready",
    scene_plan: {
      title: "Scene plan",
      logline: "A quiet night.",
      characters: [{
        id: "wang_miao",
        name: "王邈",
        gender: "male",
        age: "30",
        appearance: "Short hair",
        costume: "Dark coat",
        notes: "Reserved",
      }],
      scenes: [{
        heading: "Apartment - night",
        location: "Apartment",
        time_of_day: "night",
        weather: "Rain",
        style: "Realist",
        objects: ["Desk"],
      }],
    },
    shots,
  };
}

function productionPlan(overrides = {}) {
  return {
    prompt: "Cinematic <prompt> & night",
    mode: "t2v",
    duration: 6,
    ratio: "16:9",
    resolution: "768P",
    hard_cut: true,
    rationale: "Establish the scene",
    effective_continuity: "hard_cut",
    first_frame_source: null,
    first_frame_attempt: null,
    ...overrides,
  };
}

function productionAttempt(overrides = {}) {
  return {
    attempt: 1,
    seed: 1101,
    state_revision: 1,
    technical: { passed: true, video_duration_s: 6 },
    technical_pass: true,
    review: {
      accepted: true,
      score: 88,
      issues: [],
      needs_prompt_revision: false,
      prompt_feedback: null,
    },
    accepted: false,
    error: null,
    created_at: 120,
    clip_url: "/api/projects/project-1/media/shots/shot_1/attempt-01.mp4",
    contact_sheet_url: "/api/projects/project-1/media/shots/shot_1/attempt-01.jpg",
    ...overrides,
  };
}

function makeProductionProject() {
  const project = makeShotProject();
  const firstAttempt = productionAttempt({ accepted: true });
  const secondAttempt = productionAttempt({
    attempt: 2,
    seed: 1102,
    review: {
      accepted: true,
      score: 91,
      issues: [],
      needs_prompt_revision: false,
      prompt_feedback: null,
    },
    clip_url: "/api/projects/project-1/media/shots/shot_1/attempt-02.mp4",
    contact_sheet_url: "/api/projects/project-1/media/shots/shot_1/attempt-02.jpg",
  });
  const first = {
    ...project.shots[0],
    state_revision: 1,
    status: "accepted",
    plan_stale: false,
    stale: false,
    plan: productionPlan(),
    storyboard_prompt: "Storyboard <one>",
    attempts: [firstAttempt, secondAttempt],
    selected_attempt: 1,
  };
  const staleAttempt = productionAttempt({
    clip_url: "/api/projects/project-1/media/shots/shot_2/attempt-01.mp4",
    contact_sheet_url: "/api/projects/project-1/media/shots/shot_2/attempt-01.jpg",
  });
  const failedAttempt = productionAttempt({
    attempt: 2,
    seed: 1202,
    state_revision: 2,
    technical: { passed: false, video_duration_s: 6 },
    technical_pass: false,
    review: {
      accepted: false,
      score: 32,
      issues: ["Too dark <script>alert('x')</script>"],
      needs_prompt_revision: true,
      prompt_feedback: "Increase <exposure> & light",
    },
    error: "Technical gate failed",
    clip_url: "/api/projects/project-1/media/shots/shot_2/attempt-02.mp4",
    contact_sheet_url: "/api/projects/project-1/media/shots/shot_2/attempt-02.jpg",
  });
  const second = {
    ...project.shots[1],
    continuity: "from_shot",
    from_shot: "shot_1",
    state_revision: 2,
    status: "failed",
    plan_stale: false,
    stale: false,
    plan: productionPlan({
      mode: "i2v",
      hard_cut: false,
      effective_continuity: "from_shot",
      first_frame_source: "shot_1",
      first_frame_attempt: 1,
    }),
    storyboard_prompt: "Second storyboard",
    continuity_warning: null,
    attempts: [staleAttempt, failedAttempt],
    selected_attempt: null,
  };
  const third = {
    ...project.shots[2],
    plan: null,
    storyboard_prompt: null,
    plan_stale: false,
    stale: false,
    attempts: [],
    selected_attempt: null,
    status: "needs_plan",
  };
  return { ...project, shots: [first, second, third] };
}

function acceptedMasterShot(id, overrides = {}) {
  const attempt = productionAttempt({
    accepted: true,
    clip_url: `/api/projects/project-1/media/shots/${id}/attempt-01.mp4`,
    contact_sheet_url: `/api/projects/project-1/media/shots/${id}/attempt-01.jpg`,
  });
  return {
    id,
    scene_index: 0,
    beat: `Beat for ${id}`,
    characters: ["wang_miao"],
    duration: 6,
    dialogue: [],
    screen_text: [],
    shot_design: `Design for ${id}`,
    prompt_brief: `Brief for ${id}`,
    continuity: "hard_cut",
    from_shot: null,
    allow_static: false,
    plan: productionPlan(),
    storyboard_prompt: `Storyboard for ${id}`,
    continuity_warning: null,
    attempts: [attempt],
    selected_attempt: 1,
    status: "accepted",
    state_revision: 1,
    plan_stale: false,
    stale: false,
    ...overrides,
  };
}

function makeReadyMasterProject() {
  const project = makeShotProject();
  return {
    ...project,
    status: "scene_ready",
    shots: [
      acceptedMasterShot("shot_1", { beat: "Night <script>alert('x')</script>" }),
      acceptedMasterShot("shot_2"),
    ],
    master: null,
  };
}

function makeCompletedMasterProject() {
  return {
    ...makeReadyMasterProject(),
    status: "complete",
    revision: 4,
    master: {
      url: "/api/projects/project-1/media/master.mp4",
      poster_url: "/api/projects/project-1/media/master.jpg",
      technical: { passed: true, video_duration_s: 12 },
      created_at: 180,
    },
    last_job: { id: "job-mix-1", kind: "mix", shot_id: null, status: "succeeded" },
  };
}

function makeReferenceGateProject() {
  const project = makeShotProject();
  project.shots = project.shots.slice(0, 2);
  project.reference_plan = {
    characters: [{
      character_id: "wang_miao",
      views: [{ id: "front", prompt: "Front <prompt> & light", reference_ids: [] }],
    }],
    scenes: [{
      scene_index: 0,
      images: [{ id: "wide", prompt: "Wide apartment", reference_ids: [] }],
    }],
  };
  project.reference_assets = [
    {
      id: "character:wang_miao:front",
      kind: "character",
      owner: "wang_miao",
      prompt: "Front <prompt> & light",
      references: [],
      url: "/api/projects/project-1/media/references/wang_miao-front.png",
      review: { accepted: true, score: 96, issues: [], feedback: "Front looks right" },
      attempts: [],
    },
    {
      id: "scene:0:wide",
      kind: "scene",
      owner: "0",
      prompt: "Wide apartment",
      references: [],
      url: "/api/projects/project-1/media/references/scene-0-wide.png",
      review: { accepted: true, score: 94, issues: [], feedback: null },
      attempts: [],
    },
  ];
  project.workflow_status = "awaiting_user";
  project.workflow_gate = {
    stage: "references_reviewed",
    shot_id: null,
    reason: "Reference images are ready for review",
    actions: ["retry", "edit", "continue"],
    pause: false,
  };
  project.workflow_pause = null;
  project.last_job = { id: "job-references-1", kind: "references", shot_id: null, status: "succeeded" };
  return project;
}

function makeKeyframeGateProject() {
  const project = makeReferenceGateProject();
  const gate = {
    stage: "keyframes_reviewed",
    shot_id: "shot_1",
    reason: "Keyframes for shot shot_1 are ready for review",
    actions: ["retry", "edit", "continue"],
    pause: false,
  };
  project.shots[0] = {
    ...project.shots[0],
    plan: null,
    storyboard_prompt: null,
    attempts: [],
    selected_attempt: null,
    status: "needs_plan",
    plan_stale: false,
    stale: false,
    keyframes: {
      mode: "first_last",
      first_frame_url: "/api/projects/project-1/media/shots/shot_1/first.png",
      last_frame_url: "/api/projects/project-1/media/shots/shot_1/last.png",
      first_source: "generated",
      last_source: "generated",
      first_prompt: "First <frame> prompt",
      last_prompt: "Last frame prompt",
      reference_image_ids: ["character:wang_miao:front"],
      first_review: {
        accepted: true,
        score: 95,
        issues: [],
        feedback: "First frame looks right",
      },
      last_review: {
        accepted: false,
        score: 42,
        issues: ["Too dark <script>alert('x')</script>"],
        feedback: "Increase <exposure> & light",
      },
      attempts: [],
    },
    workflow_status: "keyframes_reviewed",
    workflow_gate: gate,
  };
  project.workflow_gate = gate;
  project.last_job = { id: "job-keyframes-1", kind: "keyframes", shot_id: "shot_1", status: "succeeded" };
  return project;
}

function makeMissingFirstOnlyProject(continuity = "continue_previous") {
  const project = makeReferenceGateProject();
  const gate = {
    stage: "keyframes_reviewed",
    shot_id: "shot_2",
    reason: "First frame dependency is missing",
    actions: ["retry", "edit"],
    pause: true,
  };
  project.shots[1] = {
    ...project.shots[1],
    continuity,
    from_shot: continuity === "from_shot" ? "shot_1" : null,
    workflow_gate: gate,
    workflow_status: "needs_keyframes",
  };
  project.workflow_status = "paused";
  project.workflow_gate = gate;
  project.workflow_pause = {
    stage: "first_frame",
    shot_id: "shot_2",
    image_id: "shot_2",
    owner: "shot_2",
    attempts: 0,
    attempt_history: [],
    review: null,
    error: "continuous first_only requires predecessor generated last frame or accepted video last frame",
  };
  return project;
}

async function settle() {
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
}

async function makeWorkspace({ project: initialProject = makeProject(), url } = {}) {
  const app = new FakeNode("main");
  app.id = "app";
  const announcer = new FakeNode("div");
  announcer.id = "studio-announcer";
  const roots = [app, announcer];
  const document = {
    title: "",
    createElement: (tag) => new FakeNode(tag),
    createTextNode: (text) => {
      const node = new FakeNode("#text");
      node.textContent = text;
      return node;
    },
    createDocumentFragment: () => new FakeNode("#fragment", true),
    getElementById(id) {
      for (const root of roots) {
        const found = byId(root, id);
        if (found) return found;
      }
      return null;
    },
    contains(target) {
      return roots.some((root) => {
        let found = false;
        walk(root, (node) => {
          if (node === target) found = true;
        });
        return found;
      });
    },
  };

  const location = new URL(url || "http://realizer.test/studio/project-1?tab=script");
  location.assign = () => {};
  const timers = new Map();
  let nextTimer = 1;
  const windowListeners = new Map();
  const requests = [];
  const project = initialProject;
  let fetchHandler = async () => jsonResponse({ project });
  const history = {
    pushState(_state, _title, url) {
      location.href = new URL(String(url), location).href;
    },
    replaceState(_state, _title, url) {
      location.href = new URL(String(url), location).href;
    },
  };
  const context = {
    console,
    document,
    location,
    history,
    URL,
    URLSearchParams,
    Intl,
    encodeURIComponent,
    fetch(path, options = {}) {
      requests.push({ path, options });
      return fetchHandler(path, options);
    },
    setTimeout(callback, delay) {
      const id = nextTimer;
      nextTimer += 1;
      timers.set(id, { callback, delay });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    confirm: () => true,
    addEventListener(type, listener) {
      const listeners = windowListeners.get(type) || [];
      listeners.push(listener);
      windowListeners.set(type, listeners);
    },
  };
  context.window = context;
  vm.createContext(context);
  vm.runInContext(studioSource, context, { filename: "web/studio.js" });
  await settle();
  if (location.searchParams.get("tab") === "script") {
    assert.ok(byId(app, "project-title"), "workspace harness renders the script editor");
  }

  return {
    app,
    context,
    document,
    project,
    requests,
    timers,
    setFetch(handler) {
      fetchHandler = handler;
    },
    async runNextTimer() {
      const entry = timers.entries().next().value;
      assert.ok(entry, "a poll timer is scheduled");
      const [id, timer] = entry;
      timers.delete(id);
      await timer.callback();
      await settle();
    },
    dispatchWindow(type) {
      for (const listener of windowListeners.get(type) || []) listener({ type });
    },
  };
}

test("active-job polling continues after a transient detail failure", async () => {
  const harness = await makeWorkspace();
  const { app, context, project, timers } = harness;
  vm.runInContext(
    'currentProject.active_job = { id: "job-1", kind: "plan_scene", status: "running" }',
    context,
  );
  let detailRequests = 0;
  harness.setFetch(async () => {
    detailRequests += 1;
    if (detailRequests === 1) return jsonResponse({ detail: "temporary network failure" }, 503);
    return jsonResponse({
      project: {
        ...project,
        active_job: null,
        last_job: { id: "job-1", kind: "plan_scene", status: "succeeded" },
      },
    });
  });

  context.startJobPolling();
  assert.equal(timers.size, 1);
  await harness.runNextTimer();

  assert.match(byId(app, "job-status").textContent, /任务状态刷新失败/);
  assert.match(byId(app, "job-status").textContent, /temporary network failure/);
  assert.equal(timers.size, 1, "a transient GET failure leaves the next poll scheduled");

  await harness.runNextTimer();
  assert.equal(detailRequests, 2);
  assert.equal(timers.size, 0, "terminal project state stops polling");
  assert.match(byId(app, "job-status").textContent, /已完成/);
});

test("save conflict remains visible after switching tabs", async () => {
  const harness = await makeWorkspace();
  const { app, context } = harness;
  const pending = deferred();
  harness.setFetch(() => pending.promise);
  const title = byId(app, "project-title");
  title.value = "Changed title";
  title.dispatch("input");

  const saving = context.saveScript();
  context.navigateStudioTab("shots");
  context.navigateStudioTab("script");
  pending.resolve(jsonResponse({ detail: "revision mismatch" }, 409));
  await saving;

  const status = byId(app, "script-status");
  assert.ok(status, "the action status remains attached after the tab switch");
  assert.match(status.textContent, /revision mismatch/);
  assert.equal(byClass(status, "conflict-reload").length, 1);

  harness.setFetch(async () => jsonResponse({
    project: { ...harness.project, title: "Server title", revision: 4 },
  }));
  byClass(status, "conflict-reload")[0].dispatch("click");
  await settle();
  assert.equal(byId(app, "script-status").textContent, "", "a successful reload clears the old conflict");
  assert.equal(byClass(byId(app, "script-status"), "conflict-reload").length, 0);
});

test("plan conflict remains visible after switching tabs", async () => {
  const harness = await makeWorkspace();
  const { app, context } = harness;
  const pending = deferred();
  harness.setFetch(() => pending.promise);

  const planning = context.startPlanScene();
  context.navigateStudioTab("production");
  context.navigateStudioTab("script");
  pending.resolve(jsonResponse({ detail: "project has an active job" }, 409));
  await planning;

  const status = byId(app, "script-status");
  assert.ok(status, "the action status remains attached after the tab switch");
  assert.match(status.textContent, /project has an active job/);
  assert.equal(byClass(status, "conflict-reload").length, 1);
});

test("refresh is disabled while save is in flight", async () => {
  const harness = await makeWorkspace();
  const { app, context, project } = harness;
  const pending = deferred();
  harness.setFetch(() => pending.promise);
  const title = byId(app, "project-title");
  title.value = "Changed title";
  title.dispatch("input");

  const saving = context.saveScript();
  assert.equal(byId(app, "workspace-refresh").disabled, true);
  pending.resolve(jsonResponse({
    project: { ...project, title: "Changed title", revision: 4 },
  }));
  await saving;
  assert.equal(byId(app, "workspace-refresh").disabled, false);
});

test("refresh is disabled while plan-scene is in flight", async () => {
  const harness = await makeWorkspace();
  const { app, context } = harness;
  const pending = deferred();
  harness.setFetch(() => pending.promise);

  const planning = context.startPlanScene();
  assert.equal(byId(app, "workspace-refresh").disabled, true);
  pending.resolve(jsonResponse({ detail: "planning unavailable" }, 503));
  await planning;
  assert.equal(byId(app, "workspace-refresh").disabled, false);
});

test("shot workspace shows one active shot and switches through the top selector", async () => {
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context } = harness;
  context.navigateStudioTab("shots");

  assert.equal(byClass(app, "shot-card").length, 1, "only the active shot is rendered");
  const panel = byId(app, "studio-panel-shots");
  assert.match(panel.textContent, /Apartment - night/);
  assert.match(panel.textContent, /王邈/);
  assert.match(panel.textContent, /wang_miao/);
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1");
  assert.equal(byId(app, "shot-shot_4-beat"), null);

  let selector = byId(app, "shot-switcher-select");
  assert.ok(selector, "the top shot selector is present");
  selector.value = "shot_2";
  selector.dispatch("change");
  assert.match(byId(app, "studio-panel-shots").textContent, /提示词已过期/);
  assert.match(byId(app, "studio-panel-shots").textContent, /结果已过期/);
  selector = byId(app, "shot-switcher-select");
  selector.value = "shot_4";
  selector.dispatch("change");
  assert.equal(new URL(context.location.href).searchParams.get("shot"), "shot_4");
  assert.equal(byClass(app, "shot-card").length, 1);
  assert.equal(byId(app, "shot-shot_4-beat").value, "Beat 4");
  assert.equal(byId(app, "shot-shot_1-beat"), null);
  assert.equal(byId(app, "shot-switcher-select").value, "shot_4");
});

test("shot editing saves a bounded revisioned ProjectChanges payload", async () => {
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context, project, requests } = harness;
  context.navigateStudioTab("shots");
  harness.setFetch(async (_path, options) => {
    const body = JSON.parse(options.body);
    const shots = project.shots.map((shot) => (
      shot.id === "shot_1" ? { ...shot, beat: body.changes.shots.shot_1.beat } : shot
    ));
    return jsonResponse({ project: { ...project, shots, revision: 4 } });
  });

  const beat = byId(app, "shot-shot_1-beat");
  beat.value = "A revised <beat> & action";
  beat.dispatch("input");
  byId(app, "save-shot-shot_1").dispatch("click");
  await settle();

  const request = requests.find((entry) => entry.options.method === "PATCH");
  assert.ok(request, "saving a shot calls the project PATCH endpoint");
  assert.equal(request.path, "/api/projects/project-1");
  const body = JSON.parse(request.options.body);
  assert.equal(body.base_revision, 3);
  assert.deepEqual(body.changes.shots.shot_1, { beat: "A revised <beat> & action" });
  assert.equal(body.changes.shots.shot_1.id, undefined);
  assert.equal(body.changes.shots.shot_1.attempts, undefined);
  assert.match(byId(app, "workspace-revision").textContent, /r4/);
  assert.match(byId(app, "script-status").textContent, /shot_1.*已保存/);
});

test("plan-shot starts a job and disables shot and chat actions while active", async () => {
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context, requests, timers } = harness;
  context.navigateStudioTab("shots");
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-shot-1", kind: "plan_shot", shot_id: "shot_1", status: "queued" },
  }));

  byId(app, "plan-shot-shot_1").dispatch("click");
  await settle();

  const request = requests.find((entry) => entry.path.endsWith("/shots/shot_1/plan"));
  assert.ok(request, "the shot planning endpoint is called");
  assert.equal(request.options.method, "POST");
  assert.equal(byId(app, "save-shot-shot_1").disabled, true);
  assert.equal(byId(app, "chat-input").disabled, true);
  assert.equal(byId(app, "chat-send").disabled, true);
  assert.equal(timers.size, 1, "the existing project polling loop follows the job");
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
});

function chatPreview() {
  return {
    reply: "I changed the title.",
    changes: { title: "Agent title" },
    diff: [{ path: "title", before: "Original <title>", after: "Agent title" }],
    base_revision: 3,
  };
}

function chatHistory() {
  return [
    { role: "user", content: "Rename the project", at: 101 },
    { role: "assistant", content: "I changed the title.", at: 102 },
  ];
}

test("chat send renders a safe diff preview and never applies before confirmation", async () => {
  const harness = await makeWorkspace();
  const { app, requests } = harness;
  harness.setFetch(async () => jsonResponse(chatPreview()));

  byId(app, "chat-input").value = "Rename the project";
  byId(app, "chat-input").dispatch("input");
  byId(app, "chat-send").dispatch("click");
  await settle();

  const chatRequest = requests.find((entry) => entry.path.endsWith("/chat"));
  assert.ok(chatRequest);
  assert.equal(chatRequest.options.method, "POST");
  assert.deepEqual(JSON.parse(chatRequest.options.body), { message: "Rename the project" });
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);
  assert.match(byId(app, "chat-messages").textContent, /I changed the title/);
  const diff = byId(app, "chat-diff").textContent;
  assert.match(diff, /title/);
  assert.match(diff, /Original <title>/);
  assert.match(diff, /Agent title/);
  assert.ok(byId(app, "chat-apply"));
  assert.ok(byId(app, "chat-cancel"));

  byId(app, "chat-cancel").dispatch("click");
  assert.equal(byId(app, "chat-preview").hidden, true);
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);
});

test("chat apply uses the current revision and only the proposed changes", async () => {
  const harness = await makeWorkspace();
  const { app, project, requests } = harness;
  const preview = chatPreview();
  harness.setFetch(async (path, options) => {
    if (path.endsWith("/chat")) return jsonResponse(preview);
    return jsonResponse({
      project: { ...project, title: "Agent title", revision: 4, chat: chatHistory() },
    });
  });

  byId(app, "chat-input").value = "Rename the project";
  byId(app, "chat-send").dispatch("click");
  await settle();
  byId(app, "chat-apply").dispatch("click");
  await settle();

  const patches = requests.filter((entry) => entry.options.method === "PATCH");
  assert.equal(patches.length, 1);
  assert.deepEqual(JSON.parse(patches[0].options.body), {
    base_revision: 3,
    changes: { title: "Agent title" },
  });
  assert.equal(byId(app, "chat-preview").hidden, true);
  assert.match(byId(app, "workspace-revision").textContent, /r4/);
  assert.match(byId(app, "chat-status").textContent, /已应用/);
});

test("chat apply conflict offers reload and discards the stale preview on reload", async () => {
  const harness = await makeWorkspace();
  const { app, project, requests } = harness;
  harness.setFetch(async (path) => {
    if (path.endsWith("/chat")) return jsonResponse(chatPreview());
    if (path.endsWith("/project-1")) {
      return jsonResponse({ detail: "revision mismatch" }, 409);
    }
    return jsonResponse({ project: { ...project, revision: 4, chat: chatHistory() } });
  });

  byId(app, "chat-input").value = "Rename the project";
  byId(app, "chat-send").dispatch("click");
  await settle();
  byId(app, "chat-apply").dispatch("click");
  await settle();

  assert.match(byId(app, "chat-status").textContent, /revision mismatch/);
  assert.equal(byId(app, "chat-status").classList.contains("chat-status"), true);
  const reload = byClass(byId(app, "chat-status"), "conflict-reload");
  assert.equal(reload.length, 1);
  assert.equal(requests.filter((entry) => entry.options.method === "PATCH").length, 1);

  harness.setFetch(async () => jsonResponse({
    project: { ...project, revision: 4, chat: chatHistory() },
  }));
  reload[0].dispatch("click");
  await settle();
  assert.equal(byId(app, "chat-preview").hidden, true);
  assert.equal(byClass(byId(app, "chat-status"), "conflict-reload").length, 0);
});

test("chat-applied shot edits replace clean cached drafts without a stale revert", async () => {
  const project = makeShotProject();
  const harness = await makeWorkspace({ project });
  const { app, context, requests } = harness;
  context.navigateStudioTab("shots");
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1", "the clean draft is cached");
  const preview = {
    reply: "Updated shot one.",
    changes: { shots: { shot_1: { beat: "Agent beat" } } },
    diff: [{ path: "shots.shot_1.beat", before: "Beat 1", after: "Agent beat" }],
    base_revision: 3,
  };
  harness.setFetch(async (path) => {
    if (path.endsWith("/chat")) return jsonResponse(preview);
    return jsonResponse({
      project: {
        ...project,
        revision: 4,
        shots: project.shots.map((shot) => (
          shot.id === "shot_1" ? { ...shot, beat: "Agent beat" } : shot
        )),
        chat: chatHistory(),
      },
    });
  });

  byId(app, "chat-input").value = "Change shot one";
  byId(app, "chat-send").dispatch("click");
  await settle();
  byId(app, "chat-apply").dispatch("click");
  await settle();

  assert.equal(byId(app, "shot-shot_1-beat").value, "Agent beat");
  assert.equal(context.shotIsDirty("shot_1"), false);
  assert.equal(byId(app, "save-shot-shot_1").disabled, true);
  await context.saveShot("shot_1");
  assert.equal(requests.filter((entry) => entry.options.method === "PATCH").length, 1);
});

test("job polling rebuilds clean shot drafts from the server payload", async () => {
  const project = {
    ...makeShotProject(),
    active_job: { id: "job-1", kind: "plan_shot", shot_id: "shot_1", status: "running" },
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&page=1&per_page=3",
  });
  const { app, context } = harness;
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1");
  harness.setFetch(async () => jsonResponse({
    project: {
      ...project,
      revision: 4,
      active_job: null,
      last_job: { id: "job-1", kind: "plan_shot", shot_id: "shot_1", status: "succeeded" },
      shots: project.shots.map((shot) => (
        shot.id === "shot_1" ? { ...shot, beat: "Polled server beat" } : shot
      )),
    },
  }));

  await harness.runNextTimer();

  assert.equal(byId(app, "shot-shot_1-beat").value, "Polled server beat");
  assert.equal(context.shotIsDirty("shot_1"), false);
});

test("chat apply preserves genuinely dirty shot drafts with an explicit merge warning", async () => {
  const project = makeShotProject();
  const harness = await makeWorkspace({ project });
  const { app, context, requests } = harness;
  context.navigateStudioTab("shots");
  const beat = byId(app, "shot-shot_1-beat");
  beat.value = "Local unfinished beat";
  beat.dispatch("input");
  const preview = {
    reply: "Updated the prompt brief.",
    changes: { shots: { shot_1: { prompt_brief: "Agent brief" } } },
    diff: [{ path: "shots.shot_1.prompt_brief", before: "Brief 1", after: "Agent brief" }],
    base_revision: 3,
  };
  harness.setFetch(async (path, options) => {
    if (path.endsWith("/chat")) return jsonResponse(preview);
    const body = JSON.parse(options.body);
    if (body.base_revision === 3) {
      return jsonResponse({
        project: {
          ...project,
          revision: 4,
          shots: project.shots.map((shot) => (
            shot.id === "shot_1" ? { ...shot, prompt_brief: "Agent brief" } : shot
          )),
          chat: chatHistory(),
        },
      });
    }
    const shots = project.shots.map((shot) => (
      shot.id === "shot_1"
        ? { ...shot, beat: "Local unfinished beat", prompt_brief: "Agent brief" }
        : shot
    ));
    return jsonResponse({ project: { ...project, revision: 5, shots, chat: chatHistory() } });
  });

  byId(app, "chat-input").value = "Change the brief";
  byId(app, "chat-send").dispatch("click");
  await settle();
  byId(app, "chat-apply").dispatch("click");
  await settle();

  assert.equal(byId(app, "shot-shot_1-beat").value, "Local unfinished beat");
  assert.equal(byId(app, "shot-shot_1-prompt_brief").value, "Agent brief");
  assert.equal(context.shotIsDirty("shot_1"), true);
  assert.match(byId(app, "shot-card-shot_1").textContent, /未保存修改.*保留/);
  assert.match(byId(app, "shot-card-shot_1").textContent, /只提交你修改过的字段/);

  byId(app, "save-shot-shot_1").dispatch("click");
  await settle();
  const patches = requests.filter((entry) => entry.options.method === "PATCH");
  assert.equal(patches.length, 2);
  assert.deepEqual(JSON.parse(patches[1].options.body), {
    base_revision: 4,
    changes: { shots: { shot_1: { beat: "Local unfinished beat" } } },
  });
});

test("continuity round-trip does not leave a hidden from_shot dirty change", async () => {
  const harness = await makeWorkspace({
    project: makeShotProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app, context, requests } = harness;
  const continuity = byId(app, "shot-shot_2-continuity");
  continuity.value = "from_shot";
  continuity.dispatch("change");
  const source = byId(app, "shot-shot_2-from_shot");
  source.value = "shot_1";
  source.dispatch("change");
  continuity.value = "hard_cut";
  continuity.dispatch("change");

  assert.equal(context.shotIsDirty("shot_2"), false);
  assert.equal(byId(app, "save-shot-shot_2").disabled, true);
  await context.saveShot("shot_2");
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);
});

test("from_shot and duration edits produce typed partial changes", async () => {
  const project = makeShotProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app, context, requests } = harness;
  harness.setFetch(async (_path, options) => {
    const body = JSON.parse(options.body);
    const update = body.changes.shots.shot_2;
    return jsonResponse({
      project: {
        ...project,
        revision: 4,
        shots: project.shots.map((shot) => shot.id === "shot_2" ? { ...shot, ...update } : shot),
      },
    });
  });
  const continuity = byId(app, "shot-shot_2-continuity");
  continuity.value = "from_shot";
  continuity.dispatch("change");
  const source = byId(app, "shot-shot_2-from_shot");
  source.value = "shot_1";
  source.dispatch("change");
  const duration = byId(app, "shot-shot_2-duration");
  duration.value = "8";
  duration.dispatch("input");

  byId(app, "save-shot-shot_2").dispatch("click");
  await settle();
  const request = requests.find((entry) => entry.options.method === "PATCH");
  assert.deepEqual(JSON.parse(request.options.body), {
    base_revision: 3,
    changes: { shots: { shot_2: { duration: 8, continuity: "from_shot", from_shot: "shot_1" } } },
  });
});

test("invalid changed duration is rejected without a PATCH", async () => {
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context, requests } = harness;
  context.navigateStudioTab("shots");
  const duration = byId(app, "shot-shot_1-duration");
  duration.value = "0";
  duration.dispatch("input");

  await context.saveShot("shot_1");
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);
  assert.match(byId(app, "script-status").textContent, /大于 0 的整数/);
});

test("shot URL selection responds to the shot selector and popstate", async () => {
  const harness = await makeWorkspace({
    project: makeShotProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_7",
  });
  const { app, context } = harness;
  assert.equal(byClass(app, "shot-card").length, 1);
  assert.equal(byId(app, "shot-shot_7-beat").value, "Beat 7");

  context.navigateShot("shot_1");
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1");
  context.location.href = "http://realizer.test/studio/project-1?tab=shots&shot=shot_7";
  harness.dispatchWindow("popstate");
  assert.equal(byClass(app, "shot-card").length, 1);
  assert.equal(byId(app, "shot-shot_7-beat").value, "Beat 7");
});

test("a locally stale chat revision offers reload without sending PATCH", async () => {
  const harness = await makeWorkspace();
  const { app, context, requests } = harness;
  harness.setFetch(async () => jsonResponse(chatPreview()));
  byId(app, "chat-input").value = "Rename the project";
  byId(app, "chat-send").dispatch("click");
  await settle();
  vm.runInContext("currentProject.revision = 4", context);

  await context.applyChatChanges();
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);
  assert.match(byId(app, "chat-status").textContent, /已过期/);
  assert.equal(byClass(byId(app, "chat-status"), "conflict-reload").length, 1);
});

test("production renders editors, safe attempt media and reviews, and dependency gates", async () => {
  const harness = await makeWorkspace({
    project: makeProductionProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, context } = harness;

  assert.equal(byId(app, "production-prompt-shot_1").value, "Cinematic <prompt> & night");
  assert.equal(byId(app, "production-storyboard-shot_1").value, "Storyboard <one>");
  assert.equal(byId(app, "production-prompt-shot_3"), null, "only the active shot is rendered");
  assert.ok(byId(app, "attempt-selector-shot_1"), "accepted/latest version selector is present");

  const video = byClass(byId(app, "attempt-shot_1-1"), "attempt-video")[0];
  assert.equal(video.tagName, "VIDEO");
  assert.equal(video.controls, true);
  assert.equal(video.src, "http://realizer.test/api/projects/project-1/media/shots/shot_1/attempt-01.mp4");
  const sheet = byClass(byId(app, "attempt-shot_1-1"), "attempt-contact-sheet")[0];
  assert.equal(sheet.tagName, "IMG");
  assert.equal(sheet.src, "http://realizer.test/api/projects/project-1/media/shots/shot_1/attempt-01.jpg");

  context.navigateShot("shot_2");
  assert.equal(byId(app, "production-prompt-shot_1"), null);
  assert.ok(byId(app, "attempt-shot_2-2"), "latest attempt is the default when none is accepted");
  assert.equal(byId(app, "accept-attempt-shot_2-2").disabled, true, "a technical failure cannot be accepted");
  assert.match(byId(app, "attempt-shot_2-2").textContent, /Too dark <script>alert\('x'\)<\/script>/);
  assert.match(byId(app, "attempt-shot_2-2").textContent, /Increase <exposure> & light/);
  assert.match(byId(app, "attempt-shot_2-2").textContent, /Technical gate failed/);
  assert.match(byId(app, "production-shot-shot_2").textContent, /shot_1.*第 1 次/);

  context.navigateShot("shot_3");
  assert.equal(byId(app, "production-prompt-shot_3").disabled, true, "an unplanned shot cannot be prompt-edited");
  assert.equal(byId(app, "generate-shot-shot_3").disabled, true, "an unplanned shot cannot generate video");
});

test("production prompt save requires confirmation and sends only dirty revisioned fields", async () => {
  const project = makeProductionProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, context, requests } = harness;
  const prompt = byId(app, "production-prompt-shot_1");
  const storyboard = byId(app, "production-storyboard-shot_1");
  prompt.value = "Revised <prompt>";
  prompt.dispatch("input");
  storyboard.value = "Revised storyboard & safe";
  storyboard.dispatch("input");
  context.confirm = () => false;

  byId(app, "save-production-shot_1").dispatch("click");
  await settle();
  assert.equal(requests.some((entry) => entry.options.method === "PATCH"), false);

  context.confirm = () => true;
  harness.setFetch(async (_path, options) => {
    const update = JSON.parse(options.body).changes.shots.shot_1;
    const shots = project.shots.map((shot) => shot.id === "shot_1" ? {
      ...shot,
      plan: { ...shot.plan, ...update.plan },
      storyboard_prompt: update.storyboard_prompt,
      state_revision: 2,
      selected_attempt: null,
      status: "planned",
      stale: true,
    } : shot);
    return jsonResponse({ project: { ...project, revision: 4, shots } });
  });
  byId(app, "save-production-shot_1").dispatch("click");
  await settle();

  const patches = requests.filter((entry) => entry.options.method === "PATCH");
  assert.equal(patches.length, 1);
  assert.deepEqual(JSON.parse(patches[0].options.body), {
    base_revision: 3,
    changes: {
      shots: {
        shot_1: {
          plan: { prompt: "Revised <prompt>" },
          storyboard_prompt: "Revised storyboard & safe",
        },
      },
    },
  });
  assert.equal(byId(app, "production-prompt-shot_1").value, "Revised <prompt>");
  assert.equal(byId(app, "save-production-shot_1").disabled, true);
  assert.match(byId(app, "script-status").textContent, /shot_1.*已保存.*r4/);
});

test("generation follows the job while polling preserves another shot's dirty prompt", async () => {
  const project = makeProductionProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, context, requests, timers } = harness;
  const localPrompt = byId(app, "production-prompt-shot_1");
  localPrompt.value = "Local unfinished prompt";
  localPrompt.dispatch("input");
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-generate-2", kind: "generate", shot_id: "shot_2", status: "queued" },
  }));

  context.navigateShot("shot_2");
  byId(app, "generate-shot-shot_2").dispatch("click");
  await settle();

  const generations = requests.filter((entry) => entry.path.endsWith("/shots/shot_2/generate"));
  assert.equal(generations.length, 1);
  assert.equal(generations[0].options.method, "POST");
  assert.equal(timers.size, 1);
  assert.equal(byId(app, "production-prompt-shot_2").disabled, true);
  assert.equal(byId(app, "chat-input").disabled, true);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);

  harness.setFetch(async () => jsonResponse({
    project: {
      ...project,
      revision: 4,
      active_job: null,
      last_job: { id: "job-generate-2", kind: "generate", shot_id: "shot_2", status: "succeeded" },
      shots: project.shots.map((shot) => shot.id === "shot_1" ? {
        ...shot,
        plan: { ...shot.plan, prompt: "Polled server prompt" },
      } : shot),
    },
  }));
  await harness.runNextTimer();

  assert.equal(timers.size, 0);
  context.navigateShot("shot_1");
  assert.equal(byId(app, "production-prompt-shot_1").value, "Local unfinished prompt");
  assert.match(byId(app, "production-shot-shot_1").textContent, /未保存修改.*保留/);
  assert.equal(requests.filter((entry) => entry.path.endsWith("/generate")).length, 1);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
});

test("production plan button starts only a plan-shot job", async () => {
  const harness = await makeWorkspace({
    project: makeProductionProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_3",
  });
  const { app, requests, timers } = harness;
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-plan-3", kind: "plan_shot", shot_id: "shot_3", status: "queued" },
  }));

  byId(app, "production-plan-shot-shot_3").dispatch("click");
  await settle();

  assert.equal(requests.filter((entry) => entry.path.endsWith("/shots/shot_3/plan")).length, 1);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
  assert.equal(timers.size, 1);
});

test("accepting an approved current attempt posts its number without review override", async () => {
  const project = makeProductionProject();
  project.shots = [project.shots[0]];
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, context, requests } = harness;
  let confirmations = 0;
  context.confirm = () => { confirmations += 1; return true; };
  harness.setFetch(async () => jsonResponse({
    project: {
      ...project,
      revision: 4,
      shots: [{
        ...project.shots[0],
        selected_attempt: 2,
        status: "accepted",
        attempts: project.shots[0].attempts.map((attempt) => ({
          ...attempt,
          accepted: attempt.attempt === 2,
        })),
      }],
    },
  }));

  const selector = byId(app, "attempt-selector-shot_1");
  selector.value = "2";
  selector.dispatch("change");
  byId(app, "accept-attempt-shot_1-2").dispatch("click");
  await settle();

  const accepts = requests.filter((entry) => entry.path.endsWith("/shots/shot_1/accept"));
  assert.equal(accepts.length, 1);
  assert.deepEqual(JSON.parse(accepts[0].options.body), { attempt: 2, override_review: false });
  assert.equal(confirmations, 0);
  assert.match(byId(app, "script-status").textContent, /shot_1.*第 2 次.*已接受/);
});

test("review rejection and low score require explicit override confirmation", async () => {
  for (const review of [
    { accepted: false, score: 90, issues: ["Rejected"], needs_prompt_revision: false, prompt_feedback: null },
    { accepted: true, score: 10, issues: [], needs_prompt_revision: false, prompt_feedback: null },
  ]) {
    const project = makeProductionProject();
    project.shots = [project.shots[1]];
    project.shots[0].attempts[1].technical_pass = true;
    project.shots[0].attempts[1].technical = { passed: true, video_duration_s: 6 };
    project.shots[0].attempts[1].review = review;
    const harness = await makeWorkspace({
      project,
      url: "http://realizer.test/studio/project-1?tab=production",
    });
    const { context, requests } = harness;
    context.confirm = () => false;

    await context.acceptAttempt("shot_2", 2);
    assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);

    context.confirm = () => true;
    harness.setFetch(async () => jsonResponse({ project: { ...project, revision: 4 } }));
    await context.acceptAttempt("shot_2", 2);
    const accepts = requests.filter((entry) => entry.path.endsWith("/shots/shot_2/accept"));
    assert.equal(accepts.length, 1);
    assert.deepEqual(JSON.parse(accepts[0].options.body), { attempt: 2, override_review: true });
  }
});

test("server review-threshold conflict offers confirmed override without automatic retry", async () => {
  const project = makeProductionProject();
  project.shots = [project.shots[0]];
  project.shots[0].attempts[1].review = {
    accepted: true,
    score: 65,
    issues: [],
    needs_prompt_revision: false,
    prompt_feedback: null,
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=production",
  });
  const { app, context, requests } = harness;
  let acceptCalls = 0;
  harness.setFetch(async () => {
    acceptCalls += 1;
    if (acceptCalls === 1) {
      return jsonResponse({
        detail: "attempt 2 was rejected or scored below 70; override_review=True is required",
      }, 409);
    }
    return jsonResponse({ project: { ...project, revision: 4 } });
  });

  await context.acceptAttempt("shot_1", 2);
  assert.equal(acceptCalls, 1, "the first request uses the UI-visible review state");
  assert.deepEqual(JSON.parse(requests.find((entry) => entry.path.endsWith("/accept")).options.body), {
    attempt: 2,
    override_review: false,
  });
  const status = byId(app, "script-status");
  assert.match(status.textContent, /override_review/);
  const overrideButtons = byClass(status, "review-override-accept");
  assert.equal(overrideButtons.length, 1, "a server-specific threshold offers a manual override action");
  assert.equal(acceptCalls, 1, "a 409 never retries acceptance automatically");

  context.confirm = () => false;
  overrideButtons[0].dispatch("click");
  await settle();
  assert.equal(acceptCalls, 1, "the override action still requires confirmation");

  context.confirm = () => true;
  overrideButtons[0].dispatch("click");
  await settle();
  assert.equal(acceptCalls, 2);
  const accepts = requests.filter((entry) => entry.path.endsWith("/accept"));
  assert.deepEqual(JSON.parse(accepts[1].options.body), { attempt: 2, override_review: true });
});

test("technical failure and replacing a dependent first frame cannot bypass confirmation", async () => {
  const project = makeProductionProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=production",
  });
  const { context, requests } = harness;

  await context.acceptAttempt("shot_2", 2);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
  assert.match(byId(harness.app, "script-status").textContent, /技术检查/);

  let warning = "";
  context.confirm = (message) => { warning = message; return false; };
  await context.acceptAttempt("shot_1", 2);
  assert.match(warning, /shot_2/);
  assert.match(warning, /首帧/);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);

  context.confirm = () => true;
  harness.setFetch(async () => jsonResponse({ project: { ...project, revision: 4 } }));
  await context.acceptAttempt("shot_1", 2);
  const accepts = requests.filter((entry) => entry.path.endsWith("/shots/shot_1/accept"));
  assert.equal(accepts.length, 1);
  assert.deepEqual(JSON.parse(accepts[0].options.body), { attempt: 2, override_review: false });
});

test("master renders accepted shots, safe player poster, and a read-only task report link", async () => {
  const harness = await makeWorkspace({
    project: makeCompletedMasterProject(),
    url: "http://realizer.test/studio/project-1?tab=master",
  });
  const { app } = harness;

  assert.match(byId(app, "master-shot-summary").textContent, /2 \/ 2/);
  assert.match(byId(app, "master-shot-shot_1").textContent, /Night <script>alert\('x'\)<\/script>/);
  assert.match(byId(app, "master-shot-shot_1").textContent, /第 1 次/);
  const player = byId(app, "master-player");
  assert.equal(player.tagName, "VIDEO");
  assert.equal(player.controls, true);
  assert.equal(player.src, "http://realizer.test/api/projects/project-1/media/master.mp4");
  assert.equal(player.poster, "http://realizer.test/api/projects/project-1/media/master.jpg");
  const report = byId(app, "master-report-link");
  assert.equal(report.href, "/tasks/project-1");
  assert.match(report.textContent, /报告/);
  assert.match(byId(app, "master-report").textContent, /只读/);
  assert.equal(byId(app, "mix-project").disabled, false);
  assert.match(byId(app, "mix-project").textContent, /重新合成成片/);
});

test("master refuses mix until every shot has a current accepted selected attempt", async () => {
  const project = makeReadyMasterProject();
  project.shots[1] = acceptedMasterShot("shot_2", {
    attempts: [],
    selected_attempt: null,
    status: "reviewed",
  });
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=master",
  });
  const { app, context, requests } = harness;

  assert.match(byId(app, "master-shot-summary").textContent, /1 \/ 2/);
  assert.equal(byId(app, "mix-project").disabled, true);
  assert.equal(byId(app, "master-report-link"), null);
  await context.startMix();
  assert.equal(requests.some((entry) => entry.path.endsWith("/mix")), false);
  assert.match(byId(app, "script-status").textContent, /当前已接受/);
});

test("mix is click-triggered and polling reveals the master without generation or acceptance", async () => {
  const project = makeReadyMasterProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=master",
  });
  const { app, requests, timers } = harness;
  assert.equal(requests.some((entry) => entry.path.endsWith("/mix")), false);

  harness.setFetch(async () => jsonResponse({
    job: { id: "job-mix-1", kind: "mix", shot_id: null, status: "queued" },
  }));
  byId(app, "mix-project").dispatch("click");
  await settle();

  const mixes = requests.filter((entry) => entry.path.endsWith("/mix"));
  assert.equal(mixes.length, 1);
  assert.equal(mixes[0].options.method, "POST");
  assert.equal(timers.size, 1);
  assert.equal(byId(app, "mix-project").disabled, true);
  assert.equal(byId(app, "chat-input").disabled, true);

  harness.setFetch(async () => jsonResponse({ project: makeCompletedMasterProject() }));
  await harness.runNextTimer();

  assert.equal(timers.size, 0);
  assert.ok(byId(app, "master-player"));
  assert.ok(byId(app, "master-report-link"));
  assert.equal(byId(app, "mix-project").disabled, false);
  assert.equal(requests.filter((entry) => entry.path.endsWith("/mix")).length, 1);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
});


test("agent preview hides unchanged diff entries", async () => {
  const harness = await makeWorkspace();
  const { app } = harness;
  const preview = chatPreview();
  preview.diff.push({ path: "script", before: "Unchanged script", after: "Unchanged script" });
  harness.setFetch(async () => jsonResponse(preview));
  byId(app, "chat-input").value = "Rename the project";
  byId(app, "chat-input").dispatch("input");
  byId(app, "chat-send").dispatch("click");
  await settle();
  const diff = byId(app, "chat-diff").textContent;
  assert.match(diff, /title/);
  assert.doesNotMatch(diff, /Unchanged script/);
});

test("reference job completion exposes a manual gate without starting keyframes or video", async () => {
  const terminal = makeReferenceGateProject();
  const initial = {
    ...terminal,
    reference_assets: [],
    workflow_status: "running",
    workflow_gate: null,
    active_job: { id: "job-references-1", kind: "references", shot_id: null, status: "running" },
    last_job: null,
  };
  const harness = await makeWorkspace({ project: initial });
  const { app, requests } = harness;
  harness.setFetch(async () => jsonResponse({ project: terminal }));

  await harness.runNextTimer();

  const summary = byId(app, "workflow-gate-summary");
  assert.ok(summary, "the completed references job exposes its gate on the current page");
  assert.match(summary.textContent, /参考图/);
  assert.match(summary.textContent, /不会自动/);
  byId(app, "open-reference-gate").dispatch("click");
  assert.equal(new URL(harness.context.location.href).searchParams.get("tab"), "cast");
  assert.ok(byId(app, "workflow-reference-gate"));
  assert.equal(byId(app, "reference-view-wang_miao-front"), null, "legacy duplicate actor panel is hidden for the unified plan");
  assert.equal(
    byId(app, "workflow-reference-image-character:wang_miao:front").src,
    "http://realizer.test/api/projects/project-1/media/references/wang_miao-front.png",
  );
  assert.equal(requests.some((entry) => entry.path.includes("/keyframes")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/plan")), false);

  byId(app, "continue-reference-gate").dispatch("click");
  assert.equal(new URL(harness.context.location.href).searchParams.get("tab"), "shots");
  assert.ok(byId(app, "shot-switcher-select"), "continue reuses the existing shot switcher");
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
});

test("reference prompt edits persist before an asset-scoped retry", async () => {
  const project = makeReferenceGateProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, requests } = harness;
  const assetId = "character:wang_miao:front";
  const savedProject = {
    ...project,
    revision: 4,
    reference_assets: project.reference_assets.map((asset) => (
      asset.id === assetId ? { ...asset, prompt: "Edited front <prompt>" } : asset
    )),
  };
  harness.setFetch(async (_path, options) => {
    if (options.method === "PATCH") return jsonResponse({ project: savedProject });
    return jsonResponse({
      job: { id: "job-reference-retry", kind: "references", shot_id: null, status: "queued" },
    });
  });

  byId(app, `edit-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  const prompt = byId(app, `workflow-reference-prompt-${assetId}`);
  prompt.value = "Edited front <prompt>";
  prompt.dispatch("input");
  assert.equal(byId(app, `retry-workflow-reference-${assetId}`).disabled, true);
  await harness.context.retryWorkflowReference(assetId);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
  assert.match(byId(app, "script-status").textContent, /先保存/);

  byId(app, `save-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  const patch = requests.find((entry) => entry.options.method === "PATCH");
  assert.ok(patch, "the edited reference prompt is saved explicitly");
  assert.equal(
    patch.path,
    "/api/projects/project-1/workflow/references/character%3Awang_miao%3Afront",
  );
  assert.deepEqual(JSON.parse(patch.options.body), { prompt: "Edited front <prompt>" });

  byId(app, `edit-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  byId(app, `retry-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  const retries = requests.filter((entry) => entry.path.endsWith("/retry"));
  assert.equal(retries.length, 1);
  assert.equal(
    retries[0].path,
    "/api/projects/project-1/workflow/references/character%3Awang_miao%3Afront/retry",
  );
  assert.equal(retries[0].options.method, "POST");
  assert.ok(requests.findIndex((entry) => entry === patch) < requests.findIndex((entry) => entry === retries[0]));
  assert.equal(requests.some((entry) => entry.path.includes("scene:0:wide") && entry.options.method === "POST"), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
});

test("paused reference gate renders the planned asset and its review for edit or retry", async () => {
  const project = makeReferenceGateProject();
  const assetId = "character:wang_miao:front";
  project.reference_assets = project.reference_assets.filter((asset) => asset.id !== assetId);
  project.workflow_status = "paused";
  project.workflow_gate = { ...project.workflow_gate, pause: true };
  project.workflow_pause = {
    stage: "references",
    shot_id: null,
    image_id: assetId,
    owner: assetId,
    attempts: 3,
    attempt_history: [],
    review: { accepted: false, score: 21, issues: ["Wrong silhouette"], feedback: "Use the planned view" },
    error: "Reference review failed after 3 attempts",
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, requests } = harness;

  const card = byId(app, `workflow-reference-${assetId}`);
  assert.ok(card, "a failed planned asset remains actionable even without an accepted asset");
  byId(app, `edit-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  assert.equal(byId(app, `workflow-reference-prompt-${assetId}`).value, "Front <prompt> & light");
  const modal = byId(app, "reference-editor");
  assert.match(modal.textContent, /Wrong silhouette/);
  assert.match(modal.textContent, /Reference review failed after 3 attempts/);
  assert.ok(byId(app, `retry-workflow-reference-${assetId}`));
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
});

test("each active shot posts only its selected keyframe mode after an explicit click", async () => {
  for (const [shotId, mode] of [["shot_1", "first_last"], ["shot_2", "first_only"]]) {
    const harness = await makeWorkspace({
      project: makeReferenceGateProject(),
      url: `http://realizer.test/studio/project-1?tab=shots&shot=${shotId}`,
    });
    const { app, requests, timers } = harness;
    assert.ok(byId(app, `generate-keyframes-first-last-${shotId}`));
    assert.ok(byId(app, `generate-keyframes-first-only-${shotId}`));
    assert.equal(requests.some((entry) => entry.path.includes("/keyframes")), false);
    harness.setFetch(async () => jsonResponse({
      job: { id: `job-${mode}`, kind: "keyframes", shot_id: shotId, status: "queued" },
    }));

    const buttonId = mode === "first_last"
      ? `generate-keyframes-first-last-${shotId}`
      : `generate-keyframes-first-only-${shotId}`;
    byId(app, buttonId).dispatch("click");
    await settle();

    const keyframeRequests = requests.filter((entry) => entry.path.includes("/keyframes"));
    assert.equal(keyframeRequests.length, 1);
    assert.equal(keyframeRequests[0].path, `/api/projects/project-1/shots/${shotId}/keyframes`);
    assert.equal(keyframeRequests[0].options.method, "POST");
    assert.deepEqual(JSON.parse(keyframeRequests[0].options.body), { mode });
    assert.equal(timers.size, 1);
    assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
    assert.equal(requests.some((entry) => entry.path.endsWith("/plan")), false);
  }
});

test("keyframe reviews and frame-scoped edit then retry preserve the other frame and video gates", async () => {
  for (const frame of ["first", "last"]) {
    const project = makeKeyframeGateProject();
    const harness = await makeWorkspace({
      project,
      url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
    });
    const { app, requests } = harness;
    assert.match(byId(app, "keyframe-gate-shot_1").textContent, /等待/);
    assert.equal(
      byId(app, "keyframe-image-shot_1-first").src,
      "http://realizer.test/api/projects/project-1/media/shots/shot_1/first.png",
    );
    assert.equal(
      byId(app, "keyframe-image-shot_1-last").src,
      "http://realizer.test/api/projects/project-1/media/shots/shot_1/last.png",
    );
    assert.match(byId(app, "keyframe-review-shot_1-last").textContent, /Too dark <script>alert\('x'\)<\/script>/);
    assert.match(byId(app, "keyframe-review-shot_1-last").textContent, /Increase <exposure> & light/);

    const editedPrompt = `Edited ${frame} <frame> prompt`;
    const savedProject = {
      ...project,
      revision: 4,
      shots: project.shots.map((shot) => shot.id === "shot_1" ? {
        ...shot,
        keyframes: { ...shot.keyframes, [`${frame}_prompt`]: editedPrompt },
      } : shot),
    };
    harness.setFetch(async (_path, options) => {
      if (options.method === "PATCH") return jsonResponse({ project: savedProject });
      return jsonResponse({
        job: { id: `job-keyframe-${frame}`, kind: "keyframes", shot_id: "shot_1", status: "queued" },
      });
    });
    const prompt = byId(app, `keyframe-prompt-shot_1-${frame}`);
    prompt.value = editedPrompt;
    prompt.dispatch("input");
    assert.equal(byId(app, `retry-keyframe-shot_1-${frame}`).disabled, true);

    byId(app, `save-keyframe-shot_1-${frame}`).dispatch("click");
    await settle();
    const patch = requests.find((entry) => entry.options.method === "PATCH");
    assert.equal(patch.path, `/api/projects/project-1/shots/shot_1/keyframes/${frame}`);
    assert.deepEqual(JSON.parse(patch.options.body), { prompt: editedPrompt });

    byId(app, `retry-keyframe-shot_1-${frame}`).dispatch("click");
    await settle();
    const retries = requests.filter((entry) => entry.path.endsWith("/retry"));
    assert.equal(retries.length, 1);
    assert.equal(retries[0].path, `/api/projects/project-1/shots/shot_1/keyframes/${frame}/retry`);
    assert.equal(retries[0].options.method, "POST");
    assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
    assert.equal(requests.some((entry) => entry.path.endsWith("/plan")), false);
  }
});

test("keyframe review exhaustion displays pause details without continuing automatically", async () => {
  const project = makeKeyframeGateProject();
  const gate = { ...project.workflow_gate, pause: true };
  project.workflow_status = "paused";
  project.workflow_gate = gate;
  project.shots[0].workflow_gate = gate;
  project.workflow_pause = {
    stage: "last_frame",
    shot_id: "shot_1",
    image_id: "shot_1",
    owner: "shot_1",
    attempts: 3,
    attempt_history: [],
    review: { accepted: false, score: 20, issues: ["Still too dark"], feedback: "Add light" },
    error: "Image review failed after 3 attempts",
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, requests } = harness;

  const pause = byId(app, "keyframe-pause-shot_1");
  assert.ok(pause);
  assert.equal(pause.getAttribute("role"), "alert");
  assert.match(pause.textContent, /3/);
  assert.match(pause.textContent, /Image review failed after 3 attempts/);
  assert.match(pause.textContent, /Still too dark/);
  assert.equal(byId(app, "continue-keyframe-gate-shot_1"), null);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
});

test("continuous first-only missing source gives valid manual recovery guidance", async () => {
  const harness = await makeWorkspace({
    project: makeMissingFirstOnlyProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app, requests } = harness;

  const blocked = byId(app, "keyframe-pause-shot_2");
  assert.ok(blocked);
  assert.match(blocked.textContent, /连续镜头仅生成首帧被阻止/);
  assert.match(blocked.textContent, /来源镜头的生成尾帧/);
  assert.match(blocked.textContent, /来源镜头已接受视频的尾帧/);
  assert.match(blocked.textContent, /在来源镜头生成尾帧，或接受来源镜头的视频，再手动重试/);
  assert.match(blocked.textContent, /不会自动生成替代帧/);
  assert.doesNotMatch(blocked.textContent, /改选“生成首帧\+尾帧”/);
  assert.match(blocked.textContent, /accepted video last frame/);
  assert.equal(requests.some((entry) => entry.path.includes("/keyframes")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
});

test("from_shot first-only blocked message identifies the arbitrary source shot", async () => {
  const harness = await makeWorkspace({
    project: makeMissingFirstOnlyProject("from_shot"),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app } = harness;

  const blocked = byId(app, "keyframe-pause-shot_2");
  assert.ok(blocked);
  assert.match(blocked.textContent, /来源镜头 shot_1/);
  assert.match(blocked.textContent, /接受来源镜头 shot_1 的视频/);
  assert.doesNotMatch(blocked.textContent, /上一镜/);
  assert.doesNotMatch(blocked.textContent, /改选“生成首帧\+尾帧”/);
});

test("new keyframe flow requires separate continue, prompt, and video clicks", async () => {
  const project = makeKeyframeGateProject();
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, requests } = harness;
  assert.equal(byId(app, "generate-shot-shot_1").disabled, true);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);

  byId(app, "continue-keyframe-gate-shot_1").dispatch("click");
  assert.equal(byId(app, "production-plan-shot-shot_1").focused, true);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);

  harness.setFetch(async () => jsonResponse({
    job: { id: "job-manual-plan", kind: "plan_shot", shot_id: "shot_1", status: "queued" },
  }));
  byId(app, "production-plan-shot-shot_1").dispatch("click");
  await settle();
  assert.equal(requests.filter((entry) => entry.path.endsWith("/shots/shot_1/plan")).length, 1);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);

  const planned = {
    ...project,
    revision: 4,
    workflow_status: "running",
    workflow_gate: null,
    active_job: null,
    last_job: { id: "job-manual-plan", kind: "plan_shot", shot_id: "shot_1", status: "succeeded" },
    shots: project.shots.map((shot) => shot.id === "shot_1" ? {
      ...shot,
      plan: productionPlan({ mode: "i2v" }),
      storyboard_prompt: "Planned storyboard",
      status: "planned",
      workflow_status: "prompt_ready",
      workflow_gate: null,
    } : shot),
  };
  harness.setFetch(async () => jsonResponse({ project: planned }));
  await harness.runNextTimer();
  assert.equal(byId(app, "generate-shot-shot_1").disabled, false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);

  harness.setFetch(async () => jsonResponse({
    job: { id: "job-manual-video", kind: "generate", shot_id: "shot_1", status: "queued" },
  }));
  byId(app, "generate-shot-shot_1").dispatch("click");
  await settle();
  const generations = requests.filter((entry) => entry.path.endsWith("/shots/shot_1/generate"));
  assert.equal(generations.length, 1);
  assert.equal(generations[0].options.method, "POST");
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
});

test("keyframe job completion reveals a gate without chaining production jobs", async () => {
  const terminal = makeKeyframeGateProject();
  const initial = {
    ...terminal,
    workflow_status: "running",
    workflow_gate: null,
    active_job: { id: "job-keyframes-1", kind: "keyframes", shot_id: "shot_1", status: "running" },
    last_job: null,
    shots: terminal.shots.map((shot) => shot.id === "shot_1" ? {
      ...shot,
      keyframes: null,
      workflow_status: "needs_keyframes",
      workflow_gate: null,
    } : shot),
  };
  const harness = await makeWorkspace({
    project: initial,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app, requests } = harness;
  harness.setFetch(async () => jsonResponse({ project: terminal }));

  await harness.runNextTimer();

  assert.ok(byId(app, "keyframe-gate-shot_1"));
  assert.match(byId(app, "keyframe-gate-shot_1").textContent, /等待/);
  assert.equal(byId(app, "generate-shot-shot_1").disabled, true);
  assert.equal(requests.some((entry) => entry.path.endsWith("/plan")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/accept")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/mix")), false);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);

  byId(app, "continue-keyframe-gate-shot_1").dispatch("click");
  assert.equal(byId(app, "production-plan-shot-shot_1").focused, true);
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
});

test("reopening the same project clears reference and keyframe prompt drafts", async () => {
  const project = makeKeyframeGateProject();
  project.workflow_gate = {
    stage: "references_reviewed",
    shot_id: null,
    reason: "Reference images are ready for review",
    actions: ["retry", "edit", "continue"],
    pause: false,
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, context } = harness;
  byId(app, "edit-workflow-reference-character:wang_miao:front").dispatch("click");
  await settle();
  const referencePrompt = byId(app, "workflow-reference-prompt-character:wang_miao:front");
  referencePrompt.value = "Stale reference edit";
  referencePrompt.dispatch("input");
  context.navigateStudioTab("shots");
  const keyframePrompt = byId(app, "keyframe-prompt-shot_1-first");
  keyframePrompt.value = "Stale keyframe edit";
  keyframePrompt.dispatch("input");
  assert.equal(vm.runInContext("workflowReferenceDrafts.size", context), 1);
  assert.equal(vm.runInContext("keyframePromptDrafts.size", context), 1);

  harness.setFetch(async () => jsonResponse({ project }));
  await context.openWorkspace("project-1");

  assert.equal(vm.runInContext("workflowReferenceDrafts.size", context), 0);
  assert.equal(vm.runInContext("keyframePromptDrafts.size", context), 0);
  context.navigateStudioTab("cast");
  byId(app, "edit-workflow-reference-character:wang_miao:front").dispatch("click");
  await settle();
  assert.equal(
    byId(app, "workflow-reference-prompt-character:wang_miao:front").value,
    "Front <prompt> & light",
  );
  context.navigateStudioTab("shots");
  assert.equal(byId(app, "keyframe-prompt-shot_1-first").value, "First <frame> prompt");
});

test("accepted-video reused-frame guidance does not recommend an invalid mode switch", async () => {
  const project = makeKeyframeGateProject();
  project.shots[0].keyframes.first_source = "previous_video";
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app } = harness;

  const card = byId(app, "keyframe-frame-shot_1-first");
  assert.match(card.textContent, /已接受视频的尾帧/);
  assert.match(card.textContent, /处理来源镜头/);
  assert.doesNotMatch(card.textContent, /改用首帧\+尾帧/);
});

test("missing continuous dependencies disable only mode generation and retain frame retry", async () => {
  const missingHarness = await makeWorkspace({
    project: makeMissingFirstOnlyProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  assert.equal(byId(missingHarness.app, "generate-keyframes-first-last-shot_2").disabled, true);
  assert.equal(byId(missingHarness.app, "generate-keyframes-first-only-shot_2").disabled, true);

  const paused = makeKeyframeGateProject();
  paused.workflow_status = "paused";
  paused.workflow_gate = { ...paused.workflow_gate, pause: true };
  paused.shots[0].workflow_gate = paused.workflow_gate;
  paused.workflow_pause = {
    stage: "last_frame",
    shot_id: "shot_1",
    image_id: "shot_1",
    owner: "shot_1",
    attempts: 3,
    attempt_history: [],
    review: { accepted: false, score: 20, issues: ["Too dark"], feedback: "Add light" },
    error: "Image review failed after 3 attempts",
  };
  const retryHarness = await makeWorkspace({
    project: paused,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  assert.equal(byId(retryHarness.app, "generate-keyframes-first-last-shot_1").disabled, false);
  assert.equal(byId(retryHarness.app, "generate-keyframes-first-only-shot_1").disabled, false);
  assert.equal(byId(retryHarness.app, "retry-keyframe-shot_1-last").disabled, false);
});


test("generated character and scene references stay visible after the reference gate is gone", async () => {
  const project = makeReferenceGateProject();
  project.workflow_status = "running";
  project.workflow_gate = null;
  project.workflow_pause = null;
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app } = harness;

  assert.ok(byId(app, "workflow-reference-assets"), "the generated reference section remains");
  assert.equal(
    byId(app, "workflow-reference-image-scene:0:wide").src,
    "http://realizer.test/api/projects/project-1/media/references/scene-0-wide.png",
  );
  byId(app, "edit-workflow-reference-scene:0:wide").dispatch("click");
  await settle();
  assert.equal(
    byId(app, "workflow-reference-prompt-scene:0:wide").value,
    "Wide apartment",
  );
  assert.equal(byId(app, "continue-reference-gate"), null);
});


test("a project without generated references exposes an explicit reference generation start", async () => {
  const project = makeReferenceGateProject();
  project.reference_plan = null;
  project.reference_assets = [];
  project.workflow_gate = null;
  project.workflow_status = "running";
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, requests } = harness;
  const button = byId(app, "generate-workflow-references");
  assert.ok(button, "the start button is visible when no workflow reference plan/assets exist");
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-references-start", kind: "references", shot_id: null, status: "queued" },
  }));
  button.dispatch("click");
  await settle();
  const posts = requests.filter((entry) => entry.options.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].path, "/api/projects/project-1/workflow/references");
  assert.equal(requests.some((entry) => entry.path.includes("/keyframes")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
});


test("scene assets expose their prompt and asset-scoped regeneration in the unified reference panel", async () => {
  const project = makeReferenceGateProject();
  project.workflow_status = "running";
  project.workflow_gate = null;
  project.workflow_pause = null;
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, requests } = harness;
  const assetId = "scene:0:wide";
  byId(app, `edit-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  assert.equal(
    byId(app, `workflow-reference-prompt-${assetId}`).value,
    "Wide apartment",
  );
  assert.ok(byId(app, `reference-editor-image-${assetId}`));
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-scene-retry", kind: "references", shot_id: null, status: "queued" },
  }));
  byId(app, `retry-workflow-reference-${assetId}`).dispatch("click");
  await settle();
  const retries = requests.filter((entry) => entry.path.endsWith("/retry"));
  assert.equal(retries.length, 1);
  assert.equal(
    retries[0].path,
    "/api/projects/project-1/workflow/references/scene%3A0%3Awide/retry",
  );
  assert.equal(retries[0].options.method, "POST");
});


test("reference cards are grouped into characters first and scenes second", async () => {
  const harness = await makeWorkspace({
    project: makeReferenceGateProject(),
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app } = harness;
  assert.ok(byId(app, "workflow-reference-character-group"));
  assert.ok(byId(app, "workflow-reference-scene-group"));
  assert.match(byId(app, "workflow-reference-character-group").textContent, /人物参考图/);
  assert.match(byId(app, "workflow-reference-scene-group").textContent, /场景参考图/);
  const section = byId(app, "workflow-reference-gate") || byId(app, "workflow-reference-assets");
  assert.ok(
    section.children.indexOf(byId(app, "workflow-reference-character-group"))
      < section.children.indexOf(byId(app, "workflow-reference-scene-group")),
  );
});


test("a missing planned reference exposes explicit remaining-generation without auto-start", async () => {
  const project = makeReferenceGateProject();
  project.reference_assets = project.reference_assets.filter(
    (asset) => asset.id !== "scene:0:wide",
  );
  project.workflow_status = "running";
  project.workflow_gate = null;
  project.workflow_pause = null;
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, requests } = harness;
  assert.ok(byId(app, "continue-workflow-references"));
  assert.equal(requests.some((entry) => entry.options.method === "POST"), false);
  harness.setFetch(async () => jsonResponse({
    job: { id: "job-ref-continue", kind: "references", shot_id: null, status: "queued" },
  }));
  byId(app, "continue-workflow-references").dispatch("click");
  await settle();
  const posts = requests.filter((entry) => entry.options.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].path, "/api/projects/project-1/workflow/references");
  assert.equal(requests.some((entry) => entry.path.includes("/keyframes")), false);
  assert.equal(requests.some((entry) => entry.path.endsWith("/generate")), false);
});


test("keyframe cards show the reference images used for their generation", async () => {
  const project = makeKeyframeGateProject();
  project.workflow_gate = null;
  project.workflow_status = "running";
  project.shots[0].workflow_gate = null;
  project.shots[0].workflow_status = "keyframes_reviewed";
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app } = harness;
  const references = byId(app, "keyframe-references-shot_1-first");
  assert.ok(references);
  assert.match(references.textContent, /character:wang_miao:front/);
  const image = byClass(references, "keyframe-reference-image")[0];
  assert.equal(
    image.src,
    "http://realizer.test/api/projects/project-1/media/references/wang_miao-front.png",
  );
});


test("video acceptance defaults to the latest reviewed attempt instead of an older accepted one", async () => {
  const project = makeProductionProject();
  project.workflow_gate = {
    stage: "video_acceptance",
    shot_id: "shot_1",
    reason: "Video for shot shot_1 is ready for acceptance",
    actions: ["accept", "retry"],
    pause: false,
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app } = harness;

  assert.ok(byId(app, "attempt-shot_1-2"));
  assert.equal(byId(app, "attempt-shot_1-1"), null);
  assert.equal(byId(app, "attempt-selector-shot_1").value, "2");
});


test("keyframe cards show resolved earlier-shot last-frame references", async () => {
  const project = makeKeyframeGateProject();
  project.shots[0].keyframes.reference_image_ids = ["shot:shot_2:last"];
  project.shots[1].keyframes = {
    mode: "first_only",
    first_frame_url: "/api/projects/project-1/media/shots/shot_2/first.png",
    last_frame_url: null,
    first_source: "generated",
    last_source: "none",
    first_prompt: "first",
    last_prompt: null,
    reference_image_ids: [],
    first_review: null,
    last_review: null,
    attempts: [],
  };
  project.shot_reference_frames = {
    "shot:shot_2:last": "/api/projects/project-1/media/shots/shot_2/attempt-03-last.jpg",
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app } = harness;
  const references = byId(app, "keyframe-references-shot_1-first");
  assert.ok(references);
  const image = byClass(references, "keyframe-reference-image")[0];
  assert.equal(
    image.src,
    "http://realizer.test/api/projects/project-1/media/shots/shot_2/attempt-03-last.jpg",
  );
});


test("a from_shot shot previews its specified first frame before keyframes exist", async () => {
  const project = makeReferenceGateProject();
  project.workflow_gate = null;
  project.shots[1] = {
    ...project.shots[1],
    continuity: "from_shot",
    from_shot: "shot_1",
    keyframes: null,
    plan: null,
  };
  project.shot_reference_frames = {
    "shot:shot_1:last": "/api/projects/project-1/media/shots/shot_1/attempt-04-last.jpg",
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app } = harness;
  const preview = byId(app, "keyframe-specified-first-shot_2");
  assert.ok(preview);
  const image = byId(app, "keyframe-specified-first-image-shot_2");
  assert.equal(
    image.src,
    "http://realizer.test/api/projects/project-1/media/shots/shot_1/attempt-04-last.jpg",
  );
});


test("a reused keyframe first frame does not show the missing-source warning", async () => {
  const project = makeProductionProject();
  project.shots[0] = {
    ...project.shots[0],
    continuity: "from_shot",
    from_shot: "shot_2",
    plan: productionPlan({
      effective_continuity: "from_shot",
      first_frame_source: null,
      first_frame_attempt: null,
    }),
    keyframes: {
      mode: "first_only",
      first_frame_url: "/api/projects/project-1/media/shots/shot_2/attempt-03-last.jpg",
      last_frame_url: null,
      first_source: "previous_video",
      last_source: "none",
      first_prompt: "reused",
      last_prompt: null,
      reference_image_ids: [],
      first_review: null,
      last_review: null,
      attempts: [],
    },
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const { app } = harness;
  assert.doesNotMatch(
    byId(app, "production-shot-shot_1").textContent,
    /未记录可用的已接受首帧来源/,
  );
  assert.match(
    byId(app, "production-shot-shot_1").textContent,
    /关键帧已记录此首帧/,
  );
});


test("first_last mode is enabled when the source has an accepted video last frame", async () => {
  const project = makeProductionProject();
  project.shots[1] = {
    ...project.shots[1],
    continuity: "from_shot",
    from_shot: "shot_1",
    keyframes: null,
    plan: null,
  };
  project.shots[0].selected_last_frame_url =
    "/api/projects/project-1/media/shots/shot_1/attempt-01-last.jpg";
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_2",
  });
  const { app } = harness;
  assert.equal(
    byId(app, "generate-keyframes-first-last-shot_2").disabled,
    false,
  );
  assert.equal(
    byId(app, "generate-keyframes-first-only-shot_2").disabled,
    false,
  );
});


test("workflow reference cards can delete an existing reference asset", async () => {
  const project = makeReferenceGateProject();
  project.workflow_gate = null;
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app, context, requests } = harness;
  context.confirm = () => true;
  harness.setFetch(async () => jsonResponse({ project }));
  byId(app, "edit-workflow-reference-scene:0:wide").dispatch("click");
  await settle();
  const button = byId(app, "delete-workflow-reference-scene:0:wide");
  assert.ok(button);
  button.dispatch("click");
  await settle();
  const deletes = requests.filter((entry) => entry.options.method === "DELETE");
  assert.equal(deletes.length, 1);
  assert.equal(
    deletes[0].path,
    "/api/projects/project-1/workflow/references/scene%3A0%3Awide",
  );
});


test("incomplete first_last keyframes block video generation", async () => {
  const project = makeProductionProject();
  project.shots[0] = {
    ...project.shots[0],
    workflow_status: "prompt_ready",
    keyframes: {
      mode: "first_last",
      first_frame_url: "/api/projects/project-1/media/shots/shot_1/first.png",
      last_frame_url: null,
      first_prompt: "first",
      last_prompt: "last",
      reference_image_ids: [],
      first_source: "generated",
      last_source: "generated",
    },
  };
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=shots&shot=shot_1",
  });
  const button = byId(harness.app, "generate-shot-shot_1");
  assert.equal(button.disabled, true);
  assert.match(button.title, /关键帧不完整/);
});


test("character references are grouped by person and edited in a dialog", async () => {
  const project = makeReferenceGateProject();
  project.reference_plan.characters.push({
    character_id: "lin",
    views: [{ id: "front", prompt: "Lin front", reference_ids: [] }],
  });
  project.reference_assets.push({
    id: "character:lin:front",
    kind: "character",
    owner: "lin",
    prompt: "Lin front",
    references: [],
    url: "/api/projects/project-1/media/references/lin-front.png",
    review: { accepted: true, score: 90, issues: [], feedback: null },
    attempts: [],
  });
  const harness = await makeWorkspace({
    project,
    url: "http://realizer.test/studio/project-1?tab=cast",
  });
  const { app } = harness;

  assert.ok(byId(app, "workflow-reference-character-wang_miao"));
  assert.ok(byId(app, "workflow-reference-character-lin"));
  assert.equal(
    byId(app, "workflow-reference-prompt-character:wang_miao:front"),
    null,
    "the base card exposes only image, description and edit",
  );
  assert.equal(byId(app, "retry-workflow-reference-character:wang_miao:front"), null);
  assert.ok(byId(app, "edit-workflow-reference-character:wang_miao:front"));

  byId(app, "edit-workflow-reference-character:wang_miao:front").dispatch("click");
  await settle();
  const modal = byId(app, "reference-editor");
  assert.ok(modal);
  assert.ok(byId(app, "reference-editor-image-character:wang_miao:front"));
  assert.equal(
    byId(app, "workflow-reference-prompt-character:wang_miao:front").value,
    "Front <prompt> & light",
  );
  assert.ok(byId(app, "retry-workflow-reference-character:wang_miao:front"));
  assert.ok(byId(app, "delete-workflow-reference-character:wang_miao:front"));
});
