"use strict";

(() => {
  const overlay = document.createElement("div");
  overlay.className = "image-lightbox";
  overlay.hidden = true;
  overlay.setAttribute("role", "dialog");
  overlay.setAttribute("aria-modal", "true");
  overlay.setAttribute("aria-label", "图片预览");

  const stage = document.createElement("figure");
  stage.className = "image-lightbox-stage";
  const image = document.createElement("img");
  image.className = "image-lightbox-image";
  image.alt = "";
  const close = document.createElement("button");
  close.type = "button";
  close.className = "image-lightbox-close";
  close.setAttribute("aria-label", "关闭图片预览");
  close.textContent = "×";
  stage.append(image, close);
  overlay.append(stage);
  document.body.append(overlay);

  let previousFocus = null;

  function closeLightbox() {
    if (overlay.hidden) return;
    overlay.hidden = true;
    image.removeAttribute("src");
    document.documentElement.classList.remove("image-lightbox-open");
    if (previousFocus && typeof previousFocus.focus === "function") {
      previousFocus.focus();
    }
    previousFocus = null;
  }

  function openLightbox(sourceImage) {
    const src = sourceImage.currentSrc || sourceImage.src || sourceImage.getAttribute("src");
    if (!src) return;
    previousFocus = document.activeElement;
    image.src = src;
    image.alt = sourceImage.alt || "";
    overlay.hidden = false;
    document.documentElement.classList.add("image-lightbox-open");
    close.focus();
  }

  document.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const sourceImage = target.closest("img");
    if (!sourceImage || overlay.contains(sourceImage)) return;
    const src = sourceImage.currentSrc || sourceImage.src || sourceImage.getAttribute("src");
    if (!src) return;
    event.preventDefault();
    event.stopPropagation();
    openLightbox(sourceImage);
  }, true);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeLightbox();
  });

  overlay.addEventListener("click", (event) => {
    if (event.target === overlay || event.target === close) closeLightbox();
  });
  image.addEventListener("error", closeLightbox);
})();
