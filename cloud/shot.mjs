// H3 takes camera direction as text. Images are native conditioning inputs.
const moves = new Map([
  ["locked", "固定机位，保持构图，让画面内的动作推动叙事。"],
  ["push", "缓慢向主体推进，保留前后景视差，主体清晰，最后平稳停住。"],
  ["pull", "从主体平稳后移，逐渐揭示周围的环境和人物关系。"],
  ["track", "侧向平行跟拍，匹配主体自然变化的速度，保留前景掠过的视差。"],
  ["orbit", "围绕主体做小弧度环绕，焦点跟随主体，背景透视连续变化。"],
  ["crane", "从低机位缓慢升起，越过前景，逐步展现远处空间。"],
]);
const lenses = new Map([
  [24, "24mm 广角，突出环境纵深，人物远离画面边缘。"],
  [35, "35mm 中广角，兼顾人物动作和周围环境。"],
  [50, "50mm 标准镜头，自然透视，保持主体轮廓清晰。"],
  [85, "85mm 人像镜头，眼睛与嘴部清晰，背景柔和虚化。"],
]);

export function compileShot(input) {
  const {prompt, movement, lens_mm, image, last_image, actor, location} = input;
  if (typeof prompt !== "string" || !prompt.trim() || prompt.length > 7000) return null;
  const directions = [];
  if (movement != null) {
    if (!moves.has(movement)) return null;
    directions.push(moves.get(movement));
  }
  if (lens_mm != null) {
    if (!lenses.has(lens_mm)) return null;
    directions.push(lenses.get(lens_mm));
  }
  const {angles = [], identity = ""} = input;
  if (!Array.isArray(angles) || angles.length > 2 || typeof identity !== "string" ||
      identity.length > 300 || ((angles.length || identity) && actor == null)) return null;
  const references = actor != null || location != null;
  const frames = image != null || last_image != null;
  if (references && frames) return null;
  const images = [];
  function add(url, role, hint) {
    if (url == null) return true;
    if (typeof url !== "string" || url.length > 11200000 ||
        !/^data:image\/(jpeg|png);base64,[A-Za-z0-9+/]+=*$/.test(url)) return false;
    images.push({type:"image_url", image_url:{url}, role});
    if (hint) directions.push("参考图" + images.length + hint);
    return true;
  }
  if (!add(image, "first_frame") || !add(last_image, "last_frame") ||
      !add(actor, "reference_image", "用于人物，保持五官、发型和服饰一致。") ||
      !angles.every(url => url != null && add(url, "reference_image", "是图1同一人物的补充视角，保持身份一致。")) ||
      !add(location, "reference_image", "用于场景，保持建筑、空间布局和光线一致。")) return null;
  if (identity) directions.push("人物设定：" + identity);
  const text = [prompt.trim(), ...directions].join("\n");
  if (text.length > 7000) return null;
  return {content:[{type:"text", text}, ...images], frames};
}
