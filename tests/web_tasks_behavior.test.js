"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const tasksSource = fs.readFileSync(
  path.join(__dirname, "..", "web", "tasks.js"),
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
    this.open = false;
  }

  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }

  get textContent() {
    return this._text + this.children.map((child) => child.textContent).join("");
  }

  append(...nodes) {
    for (const node of nodes) {
      if (node === null || node === undefined) continue;
      if (node.isFragment) {
        this.append(...node.children.splice(0));
        continue;
      }
      const child = typeof node === "string" ? new FakeNode("#text") : node;
      if (typeof node === "string") child.textContent = node;
      child.parentNode = this;
      this.children.push(child);
    }
  }

  replaceChildren(...nodes) {
    this.children = [];
    this._text = "";
    this.append(...nodes);
  }

  replaceWith(node) {
    if (!this.parentNode) return;
    const index = this.parentNode.children.indexOf(this);
    if (index >= 0) {
      this.parentNode.children[index] = node;
      node.parentNode = this.parentNode;
      this.parentNode = null;
    }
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
    const event = { target: this, preventDefault() {}, ...values };
    for (const listener of this.listeners.get(type) || []) {
      listener.call(this, event);
    }
  }

  focus() {
    this.focused = true;
  }

  load() {
    this.loadedSource = this.src;
  }

  play() {
    return Promise.resolve();
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  querySelectorAll(selector) {
    const matches = [];
    walk(this, (node) => {
      if (selector.startsWith(".") && node.classList.contains(selector.slice(1))) {
        matches.push(node);
      } else if (selector.startsWith("#") && node.id === selector.slice(1)) {
        matches.push(node);
      }
    });
    return matches;
  }
}

function walk(node, visit) {
  visit(node);
  for (const child of node.children || []) walk(child, visit);
}

function byClass(root, name) {
  return root.querySelectorAll(`.${name}`);
}

function byId(root, id) {
  return root.querySelectorAll(`#${id}`)[0] || null;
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

function makeContext() {
  const ids = [
    "task-list",
    "task-state",
    "task-errors",
    "task-error-list",
    "refresh",
    "app",
  ];
  const elements = Object.fromEntries(
    ids.map((id) => {
      const element = new FakeNode("div");
      element.id = id;
      return [id, element];
    }),
  );
  const document = {
    title: "",
    createElement: (tag) => new FakeNode(tag),
    createDocumentFragment: () => new FakeNode("#fragment", true),
    getElementById: (id) => elements[id] || null,
  };
  const location = new URL("http://realizer.test/tasks");
  const windowListeners = new Map();
  const historyEntries = [{ url: location.href, state: null }];
  let historyIndex = 0;
  const firePopstate = () => {
    for (const listener of windowListeners.get("popstate") || []) listener();
  };
  const history = {
    pushState(state, _title, url) {
      location.href = new URL(String(url), location).href;
      historyEntries.splice(historyIndex + 1);
      historyEntries.push({ url: location.href, state });
      historyIndex += 1;
    },
    replaceState(state, _title, url) {
      location.href = new URL(String(url), location).href;
      historyEntries[historyIndex] = { url: location.href, state };
    },
    back() {
      if (historyIndex === 0) return;
      historyIndex -= 1;
      location.href = historyEntries[historyIndex].url;
      firePopstate();
    },
    forward() {
      if (historyIndex + 1 >= historyEntries.length) return;
      historyIndex += 1;
      location.href = historyEntries[historyIndex].url;
      firePopstate();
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
    fetch: () => new Promise(() => {}),
    addEventListener(type, listener) {
      const listeners = windowListeners.get(type) || [];
      listeners.push(listener);
      windowListeners.set(type, listeners);
    },
  };
  context.window = context;
  vm.createContext(context);
  vm.runInContext(tasksSource, context, { filename: "web/tasks.js" });
  return { context, document, elements, history, location };
}

function resultShot(status, accepted) {
  return {
    shot_id: `shot-${status}`,
    status,
    accepted,
    attempts: [],
    selected: null,
    review: null,
    review_6frame: null,
  };
}

test("planning, running, and no-attempt shots remain unreviewed", () => {
  const { context } = makeContext();
  for (const status of ["planning", "running", "unknown"]) {
    const card = context.createShotResultCard(resultShot(status, null), 0);
    assert.equal(card.classList.contains("is-rejected"), false, status);
    assert.equal(byClass(card, "shot-rejected-warning").length, 0, status);
    assert.equal(byClass(card, "shot-pending-warning").length, 1, status);
    assert.match(card.textContent, /尚无当前评审结论/, status);
  }
});

test("failed shots report generation failure rather than review rejection", () => {
  const { context } = makeContext();
  const card = context.createShotResultCard(resultShot("failed", null), 0);

  assert.equal(byClass(card, "shot-rejected-warning").length, 0);
  assert.equal(byClass(card, "shot-failed-warning").length, 1);
  assert.match(card.textContent, /生成或技术检查失败/);
  assert.doesNotMatch(card.textContent, /未通过当前评审/);
});

test("rejected shots retain the current-review warning", () => {
  const { context } = makeContext();
  const card = context.createShotResultCard(resultShot("rejected", false), 0);

  assert.equal(card.classList.contains("is-rejected"), true);
  assert.equal(byClass(card, "shot-rejected-warning").length, 1);
  assert.match(card.textContent, /未通过当前评审/);
});

test("malformed optional character and scene entries do not replace detail", async () => {
  const { context, elements } = makeContext();
  const detail = {
    id: "run-a",
    title: "Run",
    status: "planning",
    script: "script survives",
    scene_plan: {
      characters: [null, [], 42, "string character", { name: "valid character" }],
      scenes: [null, [], false, "string scene", { heading: "valid scene" }],
    },
    shots: [],
    master: null,
    calls: { available: false },
  };
  context.fetch = async () => jsonResponse(detail);

  await context.initializeTaskDetail("run-a");

  assert.match(elements.app.textContent, /script survives/);
  assert.match(elements.app.textContent, /valid character/);
  assert.match(elements.app.textContent, /valid scene/);
  assert.doesNotMatch(elements.app.textContent, /任务加载失败/);
  assert.equal(byClass(elements.app, "character-card").length, 2);
  assert.equal(byClass(elements.app, "scene-card").length, 2);
});

test("one malformed call summary does not hide valid calls", async () => {
  const { context } = makeContext();
  const detail = { id: "run-a", title: "Run", status: "complete", shots: [] };
  context.renderTaskDetail(detail);
  const panel = new FakeNode("section");
  context.fetch = async () => jsonResponse({
    available: true,
    source: "agent_transcript.json",
    note: null,
    calls: [
      { index: null, kind: "invalid", tool_names: [] },
      { index: 2, kind: "valid", title: "valid call", tool_names: [] },
    ],
  });

  await context.renderCalls(detail, panel);

  assert.equal(byClass(panel, "call-row").length, 1);
  assert.match(panel.textContent, /#2 · valid/);
  assert.match(panel.textContent, /共 1 次原始 Agent 调用/);
  assert.doesNotMatch(panel.textContent, /调用记录加载失败/);
});

test("an older calls-list response cannot overwrite a newer retry", async () => {
  const { context } = makeContext();
  const detail = { id: "run-a", title: "Run", status: "complete", shots: [] };
  context.renderTaskDetail(detail);
  const panel = new FakeNode("section");
  const first = deferred();
  const second = deferred();
  const requests = [first, second];
  context.fetch = () => requests.shift().promise;

  const oldRender = context.renderCalls(detail, panel);
  const newRender = context.renderCalls(detail, panel);
  second.resolve(jsonResponse({
    available: true,
    calls: [{ index: 2, kind: "new", title: "new response", tool_names: [] }],
  }));
  await newRender;
  first.resolve(jsonResponse({
    available: true,
    calls: [{ index: 1, kind: "old", title: "old response", tool_names: [] }],
  }));
  await oldRender;

  assert.match(panel.textContent, /new response/);
  assert.doesNotMatch(panel.textContent, /old response/);
  assert.equal(panel.getAttribute("aria-busy"), "false");
});

test("shot page size is stored in history and restored on popstate", async () => {
  const { context, elements, history, location } = makeContext();
  location.href = "http://realizer.test/tasks/run-a?tab=shots&page=1";
  const shots = Array.from({ length: 7 }, (_, index) => ({
    shot_id: `shot-${index + 1}`,
    index: index + 1,
    status: "planning",
    plan: {},
  }));
  context.fetch = async () => jsonResponse({
    id: "run-a",
    title: "Run",
    status: "planning",
    script: "script",
    scene_plan: {},
    shots,
    master: null,
  });

  await context.initializeTaskDetail("run-a");
  let select = byId(elements.app, "shot-page-size");
  select.value = "6";
  select.dispatch("change");
  assert.equal(new URLSearchParams(location.search).get("page_size"), "6");
  assert.equal(byClass(elements.app, "shot-card").length, 6);

  select = byId(elements.app, "shot-page-size");
  select.value = "3";
  select.dispatch("change");
  assert.equal(byClass(elements.app, "shot-card").length, 3);

  history.back();
  select = byId(elements.app, "shot-page-size");
  assert.equal(select.value, "6");
  assert.equal(byClass(elements.app, "shot-card").length, 6);

  history.forward();
  select = byId(elements.app, "shot-page-size");
  assert.equal(select.value, "3");
  assert.equal(byClass(elements.app, "shot-card").length, 3);
});

test("failed master and legacy current review have adjacent warnings", () => {
  const { context } = makeContext();
  const panel = new FakeNode("section");
  const shot = resultShot("accepted", true);
  shot.review = { score: 80, issues: [] };

  context.renderResults({
    id: "run-a",
    title: "Run",
    status: "complete",
    review_method: "legacy",
    master: { passed: false, sources: [] },
    shots: [shot],
  }, panel);

  assert.equal(byClass(panel, "master-check-warning").length, 1);
  assert.match(panel.textContent, /成片检查未通过/);
  assert.equal(byClass(panel, "legacy-review-badge").length, 1);
  assert.match(panel.textContent, /未标记评审方法/);
});
