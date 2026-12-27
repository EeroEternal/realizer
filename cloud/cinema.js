"use strict";

function selectEngine(shot) {
  const standard = "MiniMax-H3";
  const fast = "MiniMax-H3-Highspeed";
  if (shot.actor || shot.lens_mm === 85 || /对白|开口|说道|说话|特写|[“”"]|dialogue|close.up/i.test(shot.prompt))
    return {model:standard, reason:"人物与对白"};
  if (shot.duration >= 10 || ["orbit","crane"].includes(shot.movement) || /追逐|奔跑|爆炸|追车|fight|chase/i.test(shot.prompt))
    return {model:standard, reason:"长镜头或复杂运动"};
  return {model:fast, reason:"常规镜头"};
}

function planShots(script, duration) {
  const paths = [[/固定|静止|locked|static/i,"locked"],[/环绕|弧形|orbit/i,"orbit"],
    [/后拉|拉远|pull/i,"pull"],[/升起|升降|摇臂|crane/i,"crane"],
    [/跟随|跟拍|横移|track/i,"track"],[/推近|推进|push/i,"push"]];
  return script.shots.map(s => {
    const cast = s.cast.map(name => {
      const actor = script.actors[name];
      return name + "，" + actor.appearance + "，" + actor.costume;
    });
    const movement = paths.find(([pattern]) => pattern.test(s.movement))?.[1] || "";
    const prompt = [script.scenes[s.scene].setting, ...cast, s.action, s.lighting,
      ...s.dialogue.map(d => d.actor + "说：“" + d.text + "”。保留台词原语言，嘴形与发音同步。"),
      movement ? "" : s.movement, "结尾：" + s.outcome].filter(Boolean).join("\n");
    const lens_mm = [24,35,50,85].reduce((a,b) => Math.abs(a-s.lens_mm) < Math.abs(b-s.lens_mm) ? a : b);
    if (prompt.length > 6700) throw Error("分镜描述过长，请缩短创意。");
    return {prompt, movement, lens_mm, duration, action:s.action};
  });
}

function blenderProject(title, plans) {
  return {title, actors:{subject:{appearance:"预演替身"}}, shots:plans.map(plan => {
    const lens = plan.lens_mm || 35;
    const distance = Math.max(3, lens * .12);
    const path = plan.movement || "locked";
    return {prompt:plan.prompt, duration:plan.duration,
      cast:{subject:{start:[0,0,0], end:path === "track" ? [1.2,0,0] : null}},
      camera:{movement:path, path, lens_mm:lens, start:[0,-distance,1.6], target:[0,0,1.1]}};
  })};
}

function validateView(file) {
  if (file.size > 4000000 || !["image/jpeg","image/png"].includes(file.type))
    throw Error("每张补充照请使用 4 MB 以内的 JPG 或 PNG。");
}
async function viewData(file) {
  validateView(file);
  const bitmap = await createImageBitmap(file);
  const {width:w, height:h} = bitmap;
  bitmap.close();
  if (Math.min(w,h) < 256 || Math.max(w,h) > 5760 || w/h < .4 || w/h > 2.5)
    throw Error("补充照尺寸或比例超出范围");
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(Error("读取补充照失败"));
    reader.readAsDataURL(file);
  });
}
