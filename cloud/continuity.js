"use strict";

// Store only explicit saves. No session credentials or generation history in this DB.
async function localReferences(operation) {
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open("realizer-references", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("pictures", {autoIncrement:true, keyPath:"id"});
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction("pictures", operation ? "readwrite" : "readonly");
      tx.onabort = () => reject(tx.error);
      const store = tx.objectStore("pictures");
      const result = operation ? operation(store) : store.getAll();
      tx.oncomplete = () => resolve(result?.result);
    });
  } finally {
    db.close();
  }
}

// Seek in a separate element so the viewer's position and normal playback are preserved.
async function captureFrame(url, signal, position, inspect = false) {
  const clip = document.createElement("video");
  if (!String(url).startsWith("blob:")) clip.crossOrigin = "anonymous";
  clip.preload = "auto";
  clip.muted = true;
  clip.playsInline = true;
  try {
    function waitFor(event, start) {
      return new Promise((resolve, reject) => {
        signal.throwIfAborted();
        signal.addEventListener("abort", () => reject(signal.reason), {once:true});
        clip.onerror = () => reject(Error("无法读取视频帧"));
        clip.addEventListener(event, resolve, {once:true});
        start();
      });
    }
    await waitFor("loadedmetadata", () => { clip.src = url; });
    if (!(clip.duration > 0 && Number.isFinite(clip.duration))) throw Error("无法读取时长");
    const sample = document.createElement("canvas");
    sample.width = sample.height = 32;
    const ctx = sample.getContext("2d", {willReadFrequently:true});
    if (inspect) {
      const sheet = document.createElement("canvas");
      const w = Math.round(448 * Math.min(1,clip.videoWidth / clip.videoHeight));
      const h = Math.round(448 * Math.min(1,clip.videoHeight / clip.videoWidth));
      sheet.width = w * 4;
      sheet.height = h * 2;
      const warnings = [];
      let previous, dark = 0, bright = 0, still = 0;
      for (let i = 0; i < 7; i++) {
        const target = clip.duration * (i + .5) / 7;
        await waitFor("seeked", () => { clip.currentTime = target; });
        if (Math.abs(target - clip.currentTime) > .35) throw Error("无法定位采样帧");
        ctx.drawImage(clip, 0, 0, 32, 32);
        sheet.getContext("2d").drawImage(clip, (i%4)*w, Math.floor(i/4)*h, w, h);
        const pixels = ctx.getImageData(0, 0, 32, 32).data;
        let diff = 0, luma = 0;
        for (let j = 0; j < pixels.length; j += 4) {
          luma += .2126*pixels[j] + .7152*pixels[j+1] + .0722*pixels[j+2];
          if (previous) for (let c=0;c<3;c++) diff += Math.abs(pixels[j+c] - previous[j+c]);
        }
        if (previous && diff / 3072 < 1.5) still++;
        if (luma / 1024 < 12) dark++;
        if (luma / 1024 > 243) bright++;
        previous = pixels;
      }
      if (dark) warnings.push(dark + " 帧过暗");
      if (bright) warnings.push(bright + " 帧过亮");
      if (still >= 3) warnings.push("多处疑似静止");
      const report = clip.videoWidth + " × " + clip.videoHeight + " · " + clip.duration.toFixed(2)
        + " 秒 · 抽查 7 帧 · " + (warnings.join("，") || "未发现大面积黑白画面或长时间静止");
      return {report, sheet:sheet.toDataURL("image/jpeg",.9)};
    }
    // Skip a near-black fade only when choosing the end automatically.
    for (const offset of [.001, .25, .6, 1.2, 2]) {
      const target = Math.max(0, Math.min(position ?? clip.duration - offset, clip.duration - .001));
      await waitFor("seeked", () => { clip.currentTime = target; });
      if (Math.abs(target - clip.currentTime) > .35) throw Error("无法定位到所选画面");
      if (position != null || !target) break;
      ctx.drawImage(clip, 0, 0, 32, 32);
      const pixels = ctx.getImageData(0, 0, 32, 32).data;
      let light = 0;
      for (let i = 0; i < pixels.length; i += 4) light += Math.max(pixels[i],pixels[i+1],pixels[i+2]);
      if (light / 1024 > (offset === .001 ? 18 : 55)) break;
    }
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 2560 / Math.max(clip.videoWidth, clip.videoHeight));
    canvas.width = Math.round(clip.videoWidth * scale);
    canvas.height = Math.round(clip.videoHeight * scale);
    canvas.getContext("2d").drawImage(clip, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .95));
    if (!blob || blob.size > 8000000) throw Error("无法转换画面");
    return {file:new File([blob], "接拍首帧.jpg", {type:blob.type}), time:clip.currentTime};
  } finally {
    clip.removeAttribute("src");
    clip.load();
  }
}
