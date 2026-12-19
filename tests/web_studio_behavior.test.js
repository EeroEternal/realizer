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

async function settle() {
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
}

async function makeWorkspace() {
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

  const location = new URL("http://realizer.test/studio/project-1?tab=script");
  location.assign = () => {};
  const timers = new Map();
  let nextTimer = 1;
  const windowListeners = new Map();
  const requests = [];
  const project = makeProject();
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
  assert.ok(byId(app, "project-title"), "workspace harness renders the script editor");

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
