"use strict";
// This script is only loaded by the Workers build. Drafts and task IDs stay on this device.
const taskKey="realizer-cloud-h3-tasks";
const tasks=JSON.parse(localStorage.getItem(taskKey)||"[]");
let apiKey="",region="global";
const watching=new Set();
const images=new Map();
const database=new Promise((resolve,reject)=>{
  const req=indexedDB.open("realizer-images",1);
  req.onupgradeneeded=()=>req.result.createObjectStore("frames");
  req.onsuccess=()=>resolve(req.result);
  req.onerror=()=>reject(req.error);
});
async function frame(id,file){
  const db=await database;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction("frames",file?"readwrite":"readonly"),store=tx.objectStore("frames");
    const req=file?store.put(file,id):store.get(id);
    tx.oncomplete=()=>resolve(req.result);
    tx.onabort=()=>reject(tx.error);
  });
}
async function cloudImage(file){
  if(!["image/jpeg","image/png"].includes(file.type)||file.size>8388608)throw Error("请选择不超过 8 MiB 的 PNG 或 JPEG");
  const bitmap=await createImageBitmap(file);bitmap.close();
  const id=crypto.randomUUID();await frame(id,file);return id;
}
function cloudArt(n,s){
  if(!images.has(s.board))images.set(s.board,frame(s.board).then(file=>file?URL.createObjectURL(file):null));
  n.style.backgroundImage="none";
  images.get(s.board).then(url=>{
    if(n.id==="poster"&&s!==shots()[selected])return;
    n.style.backgroundImage=url?"url("+url+")":"none";
    n.style.backgroundPosition="center";n.style.backgroundSize=n.id==="poster"?"contain":"cover";
    if(n.id==="poster")n.querySelector("span").textContent=!url?"请重新导入图片":s.use_board?"视频首帧":"分镜预览";
  });
}
function cloudDraft(raw){
  const s=raw?.script;
  if(!s||typeof s.title!=="string"||!s.actors||!s.scenes||!Array.isArray(s.shots)||!s.shots.length||s.shots.length>32||
    !s.shots.every(b=>Object.hasOwn(s.scenes,b.scene)&&typeof b.action==="string"&&Array.isArray(b.cast)&&b.cast.every(a=>Object.hasOwn(s.actors,a))&&(!b.board||/^[a-f0-9-]{36}$/.test(b.board))))throw Error("草稿字段不完整");
  return {...raw,provider:"minimax",duration:Number.isInteger(raw.duration)?raw.duration:5};
}
function cloudPrompt(s){
  const scene=script().scenes[s.scene];
  const sound=draft.sound,lines=(s.dialogue||[]).map(l=>
    l.start+"秒，"+l.actor+"用"+(voiceStyles[sound?.voices?.[l.actor]??1]||"自然中音")+"，语气"+emotions[l.emotion??"natural"]+"，语速"+(l.speed??1)+"倍说：“"+l.text+"”。嘴唇动作与发音同步，保持角色音色。");
  const a=s.acoustics;
  if(a?.ambience&&a.ambience!=="off")lines.push("环境音为"+ambienceStyles[a.ambience]+"。");
  if(a?.effect&&a.effect!=="off")lines.push(a.offset+"秒出现"+effectStyles[a.effect]+"。");
  if(sound?.music&&sound.music!=="off")lines.push("原创器乐配乐，"+musicStyles[sound.music]+"，本镜"+dynamics[a?.intensity??"normal"]+"，对白时降低音量。");
  return [...lines,s.action, "End: "+s.outcome, s.lens_mm+" mm, "+s.movement,
    scene.title+" · "+scene.setting,"Lighting: "+s.lighting,
    ...s.cast.map(name=>{const a=script().actors[name];return name+" · "+a.appearance+" "+a.costume;})].join("\n");
}
async function h3(action,body,token){
  let response;
  try{
    response=await fetch("/api/h3/"+action,{method:"POST",signal:AbortSignal.timeout(action==="write"?180000:90000),headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},body:JSON.stringify(body)});
  }catch{throw Error(action==="write"?"编剧请求结果未知，请核对平台记录。":action==="create"?"提交结果未知，请先核对 MiniMax 记录，避免重复扣费。":"网络中断，请恢复查询。");}
  const result=await response.json().catch(()=>null);
  if(!response.ok||!result)throw Error(result?.detail||"服务暂不可用，请核对 MiniMax 任务记录。");
  return result;
}
function keyInput(){
  const label=el("label","MiniMax API Key"),input=el("input");
  input.type="password";input.autocomplete="off";input.required=true;input.value=apiKey;
  input.placeholder="仅本标签页内存中使用";label.append(input);
  return {label,input};
}
function saveTasks(){
  localStorage.setItem(taskKey,JSON.stringify(tasks.map(({id,region,title,shot,status})=>({id,region,title,shot,status}))));
}
function cloudUpdate(){
  libraryButton.textContent=projectLink()?"电影库 · 已关联":libraryKey?"我的电影库":"电影库";
  $("#forget").hidden=!apiKey;
  $("#mode").textContent="MiniMax H3 · Cloud";
  $("#status").textContent="云端导演 · 草稿保存在本机 · "+(apiKey?"密钥已载入":"使用自己的 MiniMax 密钥");
  const area=$("#takes");area.replaceChildren();
  if(!tasks.length)area.append(el("small","选择镜头并点击「生成本镜」。支持文字和首帧图片，视频由 MiniMax 生成。"));
  for(const t of tasks.slice(0,6))area.append(taskRow(t));
}
function taskRow(t){
  const names={queued:"排队中",running:"生成中",succeeded:"已完成",failed:"失败",cancelled:"已取消",expired:"已过期"};
  const line=el("div",undefined,"candidate");
  line.append(el("b",t.title+" · "+pad(t.shot)),el("small",t.problem||names[t.status]||t.status),el("div","","spacer"));
  if(t.url){
    line.append(button("播放",()=>{dialog.close();play(t.url);}));
    const link=el("a","打开 MP4 ↗");link.href=t.url;link.target="_blank";link.rel="noopener noreferrer";line.append(link);
  }
  if(!["failed","expired","cancelled"].includes(t.status))line.append(button("查询",()=>queryDialog(t)));
  return line;
}
async function refresh(t,token){
  const result=await h3("query",{region:t.region,id:t.id},token);
  Object.assign(t,result,{problem:null});saveTasks();cloudUpdate();
}
async function monitor(t,token){
  if(watching.has(t))return;
  watching.add(t);
  try{
    while(token===apiKey && ["queued","running"].includes(t.status)){
      await new Promise(resolve=>setTimeout(resolve,5500));
      if(token!==apiKey)break;
      await refresh(t,token);
    }
  }catch(e){t.problem=e.message;cloudUpdate();}
  finally{watching.delete(t);}
}
function queryDialog(t){
  dialog.close();
  const {label,input}=keyInput();
  modal("查询任务",[el("small",t.id+" · "+t.region),label],"查询",async()=>{
    const token=input.value.trim();await refresh(t,token);apiKey=token;region=t.region;monitor(t,token);
  });
}
function createDialog(){
  const s=shots()[selected],{label,input}=keyInput();
  if(s.transition!=="cut")return message("云端逐镜生成。请选择独立切入，并根据需要导入上一镜的末帧。");
  const validLines=duration=>(!s.acoustics||s.acoustics.effect==="off"||
    (s.acoustics.offset>=0&&s.acoustics.offset<duration))&&(s.dialogue||[]).every(l=>s.cast.includes(l.actor)&&l.text?.trim()&&(l.speed??1)>=0.7&&(l.speed??1)<=1.4&&l.start>=0&&l.start<duration);
  if(!validLines(draft.duration))return message("请检查台词、语速、发言人和音效起点。");
  const d={region,model:"MiniMax-H3",duration:draft.duration,resolution:"768P",ratio:"16:9",prompt:cloudPrompt(s)};
  const ratio=field("画幅",d,"ratio",{items:{"16:9":"16:9","9:16":"9:16","1:1":"1:1"}},noop);
  if(s.use_board)ratio.replaceChildren(el("small","画幅随首帧自动适配"));
  modal("生成第 "+pad(selected+1)+" 镜",[
    field("拍摄提示词",d,"prompt",{rows:5},noop),
    row(field("模型",d,"model",{items:{"MiniMax-H3":"MiniMax H3","MiniMax-H3-Highspeed":"H3 Highspeed"}},noop),
      field("秒数",d,"duration",{min:4,max:15},noop)),
    row(field("分辨率",d,"resolution",{items:{"768P":"768P","480P":"480P"}},noop),
      ratio),
    field("API 区域",d,"region",{items:{global:"国际 · api.minimax.io",cn:"中国 · api.minimax.cn"}},noop),label,
    el("small",(s.use_board?"将提交指定首帧。":"本次为文生视频。")+"密钥经 Cloudflare Worker 转发给所选 MiniMax 服务，不写入草稿或任务记录。提交一次生成请求，费用由 MiniMax 收取。")
  ],"确认付费生成",async()=>{
    if(!validLines(d.duration))throw Error("请检查对白和音效起点与镜头时长");
    if(!d.prompt.trim())throw Error("请输入拍摄提示词");
    const token=input.value.trim();
    if(s.use_board){
      const file=await frame(s.board);
      if(!file)throw Error("请重新导入首帧");
      d.image=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(file);});
    }
    const result=await h3("create",d,token);
    apiKey=token;region=d.region;input.value="";draft.duration=d.duration;
    const t={id:result.id,region,title:script().title,shot:selected+1,status:"queued"};
    tasks.unshift(t);saveTasks();persist();list();cloudUpdate();monitor(t,token);
  });
}
$("#autoFilm").textContent="AI 导演";$("#autoFilm").onclick=directorDialog;
$("#autoFilm").before(button("一句话编剧",writerDialog));
const fresh=button("新建",()=>{
  const project={title:"新影片"};
  modal("新建影片",[field("片名",project,"title",{},noop),el("small","将替换当前草稿。如需保留，请先保存草稿。")],"新建",()=>{
    draft={duration:5,provider:"minimax",script:{title:project.title,logline:"",actors:{},
      scenes:{s1:{title:"场景一",setting:""}},
      shots:[{scene:"s1",cast:[],action:"",outcome:"",lighting:"自然光",lens_mm:35,movement:"固定机位",transition:"cut"}]}};
    selected=0;tab="shot";detach();persist();render();
  });
});
$("#open").before(fresh);
$("#settings").textContent="生成本镜 ↗";$("#settings").onclick=createDialog;
$("#history").onclick=()=>modal("本机制作记录",tasks.length?tasks.map(taskRow):[el("small","暂无任务")]);
const forget=$("#write");forget.id="forget";forget.textContent="清除密钥";forget.className="";
forget.onclick=()=>{apiKey="";dialog.querySelectorAll("input[type=password]").forEach(i=>i.value="");cloudUpdate();};
dialog.addEventListener("close",()=>{if(!dialog.open)$("#dialogBody").replaceChildren();});
$(".sub").textContent="云端电影工作室";
$(".monitor .section:nth-last-child(2) b").textContent="最近任务";
init().then(()=>{
  $("header").inert=false;
  $("main").inert=false;
}).catch(e=>message(e.message));
const mobileTools=button("菜单",()=>{
  const expanded=$("header").classList.toggle("toolsOpen");
  mobileTools.setAttribute("aria-expanded",String(expanded));mobileTools.textContent=expanded?"收起":"菜单";
});
mobileTools.className="mobileTools";mobileTools.setAttribute("aria-expanded","false");
libraryButton.after(mobileTools);
for(const item of document.querySelectorAll("nav [data-tab]")){
  item.addEventListener("click",()=>{
    if(matchMedia("(max-width:740px)").matches)$(".editor").scrollIntoView({block:"start"});
  });
}
