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
  if (location.searchParams.get("tab") !== "shots") {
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

test("shot cards paginate through the URL and show scene character and stale metadata", async () => {
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context } = harness;
  context.navigateStudioTab("shots");

  assert.equal(byClass(app, "shot-card").length, 3, "three shots are shown by default");
  const panel = byId(app, "studio-panel-shots");
  assert.match(panel.textContent, /Apartment - night/);
  assert.match(panel.textContent, /王邈/);
  assert.match(panel.textContent, /wang_miao/);
  assert.match(panel.textContent, /提示词已过期/);
  assert.match(panel.textContent, /结果已过期/);
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1");
  assert.equal(byId(app, "shot-shot_4-beat"), null);

  byId(app, "shots-next").dispatch("click");
  assert.equal(new URL(context.location.href).searchParams.get("page"), "2");
  assert.equal(byClass(app, "shot-card").length, 3);
  assert.equal(byId(app, "shot-shot_4-beat").value, "Beat 4");
  assert.equal(byId(app, "shot-shot_1-beat"), null);

  const pageSize = byId(app, "shot-page-size");
  pageSize.value = "6";
  pageSize.dispatch("change");
  assert.equal(new URL(context.location.href).searchParams.get("page"), "1");
  assert.equal(new URL(context.location.href).searchParams.get("per_page"), "6");
  assert.equal(byClass(app, "shot-card").length, 6);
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
  const harness = await makeWorkspace({ project: makeShotProject() });
  const { app, context, requests } = harness;
  context.navigateStudioTab("shots");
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
  const harness = await makeWorkspace({ project });
  const { app, context, requests } = harness;
  context.navigateStudioTab("shots");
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

test("shot URL pagination canonicalizes ranges and responds to popstate", async () => {
  const harness = await makeWorkspace({
    project: makeShotProject(),
    url: "http://realizer.test/studio/project-1?tab=shots&page=99&per_page=6",
  });
  const { app, context } = harness;
  assert.equal(new URL(context.location.href).searchParams.get("page"), "2");
  assert.equal(byClass(app, "shot-card").length, 1);
  assert.equal(byId(app, "shot-shot_7-beat").value, "Beat 7");

  context.navigateShotPage(1);
  assert.equal(byId(app, "shot-shot_1-beat").value, "Beat 1");
  context.location.href = "http://realizer.test/studio/project-1?tab=shots&page=2&per_page=6";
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
