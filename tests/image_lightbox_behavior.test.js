"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(
  path.join(__dirname, "..", "web", "image-lightbox.js"),
  "utf8",
);

class FakeClassList {
  constructor(target) {
    this.target = target;
    this.values = new Set();
  }
  add(...names) {
    names.forEach((name) => this.values.add(name));
    this.target.className = [...this.values].join(" ");
  }
  remove(...names) {
    names.forEach((name) => this.values.delete(name));
    this.target.className = [...this.values].join(" ");
  }
  contains(name) {
    return this.values.has(name);
  }
}

class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.classList = new FakeClassList(this);
    this.hidden = false;
    this.src = "";
    this.currentSrc = "";
    this.alt = "";
    this.textContent = "";
    this.type = "";
    this.focused = false;
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node.parentNode) {
        node.parentNode.children = node.parentNode.children.filter((item) => item !== node);
      }
      node.parentNode = this;
      this.children.push(node);
    }
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  getAttribute(name) {
    return this.attributes[name] ?? null;
  }
  removeAttribute(name) {
    delete this.attributes[name];
    if (name === "src") this.src = "";
  }
  addEventListener(type, listener) {
    const list = this.listeners.get(type) || [];
    list.push(listener);
    this.listeners.set(type, list);
  }
  focus() {
    this.focused = true;
    document.activeElement = this;
  }
  contains(candidate) {
    if (candidate === this) return true;
    return this.children.some((child) => child.contains(candidate));
  }
  closest(selector) {
    if (selector !== "img") return null;
    return this.tagName === "IMG" ? this : null;
  }
}

const document = {
  body: new FakeElement("body"),
  documentElement: new FakeElement("html"),
  activeElement: null,
  listeners: new Map(),
  createElement(tag) { return new FakeElement(tag); },
  addEventListener(type, listener) {
    const list = this.listeners.get(type) || [];
    list.push(listener);
    this.listeners.set(type, list);
  },
};

vm.runInNewContext(source, {
  document,
  Element: FakeElement,
  console,
  setTimeout,
  clearTimeout,
});

const overlay = document.body.children.find((item) => item.className.includes("image-lightbox"));
assert.ok(overlay, "lightbox overlay is mounted");
const overlayImage = overlay.children[0].children.find((item) => item.tagName === "IMG");
assert.ok(overlayImage, "lightbox image exists");

const sourceImage = document.createElement("img");
sourceImage.src = "http://realizer.test/api/projects/p/1/media/example.png";
sourceImage.alt = "reference frame";
document.body.append(sourceImage);

test("clicking any image opens the shared lightbox", () => {
  const click = document.listeners.get("click")[0];
  let prevented = false;
  click({
    target: sourceImage,
    preventDefault: () => { prevented = true; },
    stopPropagation: () => {},
  });
  assert.equal(prevented, true);
  assert.equal(overlay.hidden, false);
  assert.equal(overlayImage.src, sourceImage.src);
  assert.equal(overlayImage.alt, "reference frame");
  assert.equal(document.documentElement.classList.contains("image-lightbox-open"), true);
});

test("Escape and backdrop close the lightbox", () => {
  const keydown = document.listeners.get("keydown")[0];
  keydown({ key: "Escape" });
  assert.equal(overlay.hidden, true);
  assert.equal(document.documentElement.classList.contains("image-lightbox-open"), false);

  const click = document.listeners.get("click")[0];
  click({ target: sourceImage, preventDefault: () => {}, stopPropagation: () => {} });
  overlay.children[0].dispatch = () => {};
  const overlayListener = overlay.listeners.get("click")[0];
  overlayListener({ target: overlay });
  assert.equal(overlay.hidden, true);
});
