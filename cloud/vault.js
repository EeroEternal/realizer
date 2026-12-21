"use strict";
// Login and project bindings are scoped to this tab and this login.
let libraryKey="",connections=new WeakMap(),mediaIds=new WeakMap();
const libraryButton=button("电影库",()=>showLibrary());
libraryButton.id="library";
$("#open").before(libraryButton);
const projectLink=()=>connections.get(script());
async function libraryAPI(path,method="GET",body,secret=libraryKey){
  const headers={"X-Realizer-Library":secret};
  const binary=body instanceof Blob;
  if(body!==undefined)headers["Content-Type"]=binary?body.type:"application/json";
  const r=await fetch("/api/library/"+path,{method,headers,redirect:"error",
    body:binary?body:JSON.stringify(body),cache:"no-store"});
  if(!r.ok)throw Error((await r.json().catch(()=>null))?.detail||"电影库请求失败，请稍后重试");
  if(path.startsWith("media/")&&method==="GET")return r.blob();
  return r.json();
}
async function storeBlob(blob){
  if(mediaIds.has(blob))return mediaIds.get(blob);
  const id=crypto.randomUUID();
  await libraryAPI("media/"+id,"PUT",blob);
  mediaIds.set(blob,id);return id;
}
async function readBlob(id){
  const blob=await libraryAPI("media/"+id);
  const ext={"video/mp4":"mp4","video/webm":"webm","image/jpeg":"jpg","image/png":"png"}[blob.type];
  const file=new File([blob],id+"."+ext,{type:blob.type});
  mediaIds.set(file,id);return file;
}
async function syncProject(copy=false){
  const project=script(),cut=cloudCuts.get(project)||{files:[]};
  const link=!copy&&projectLink()||{id:crypto.randomUUID(),revision:null,boards:{}};
  if(!libraryKey)throw Error("请登录电影库");
  if(cut.files.length>32||cut.files.some(f=>!["video/mp4","video/webm"].includes(f.type)))
    throw Error("同步最多支持 32 个 MP4 或 WebM 片段");
  if(cut.resume&&cut.resume.count!==cut.files.length)throw Error("片段已更改，请先重置续拍进度");
  const boards={};
  for(const shot of project.shots){
    if(!shot.board||boards[shot.board])continue;
    const file=await frame(shot.board);
    if(!file)throw Error("分镜图片缺失，请重新导入");
    boards[shot.board]=link.boards[shot.board]||await storeBlob(file);
  }
  const clips=[];
  for(const file of cut.files)clips.push(await storeBlob(file));
  const movie=cut.blob?await storeBlob(cut.blob):null;
  const result=await libraryAPI("projects/"+link.id,"PUT",{
    revision:link.revision,draft:{script:project,duration:draft.duration,sound:draft.sound},
    post:postSettings.get(project),boards,clips,movie,resume:cut.resume||null
  });
  connections.set(project,{...link,revision:result.revision,boards});
  libraryButton.textContent="电影库 · 已关联";
}
async function openLibraryItem(id){
  const item=await libraryAPI("projects/"+id);
  const next=cloudDraft(item.draft),cut={files:[],resume:item.resume};
  const boards={};
  for(const [key,value] of Object.entries(item.boards)){
    const file=await readBlob(value);
    const board=await cloudImage(file);
    for(const s of next.script.shots)if(s.board===key)s.board=board;
    boards[board]=value;
  }
  for(const media of item.clips)cut.files.push(await readBlob(media));
  if(item.movie){
    cut.blob=await readBlob(item.movie);cut.url=URL.createObjectURL(cut.blob);
    cut.ext=cut.blob.type==="video/mp4"?"mp4":"webm";cut.title=next.script.title;
  }
  detach();draft=next;selected=0;tab=cut.files.length||cut.url?"post":"shot";
  connections.set(script(),{id,revision:item.revision,boards});
  cloudCuts.set(script(),cut);
  if(item.post)postSettings.set(script(),item.post);
  persist();render();
}
function libraryAction(label,fn){
  const control=button(label,async()=>{
    if(busy)return;
    busy=true;control.disabled=true;
    try{await fn();}catch(e){$("#error").textContent=e.message;}
    finally{busy=false;control.disabled=false;}
  });
  return control;
}
function sharePanel(id,title,link,hasMovie){
  const path="projects/"+id+"/share";
  const nodes=[el("b",title),el("small","仅分享当前保存的成片。持有链接的人可观看和下载，七天后失效。撤销无法删除他人已下载的副本。")];
  if(link){
    const url=location.origin+"/s/"+link.token,box=el("input");
    box.value=url;box.readOnly=true;box.onclick=()=>box.select();
    nodes.push(box,el("small","到期时间 "+new Date(link.expires).toLocaleString()),
      row(libraryAction("复制链接",async()=>{await navigator.clipboard.writeText(url);box.select();}),
      libraryAction("撤销链接",async()=>{await libraryAPI(path,"DELETE");await showLibrary();})));
  }
  if(!hasMovie){
    if(!link)return message("请先合成影片并保存到电影库。");
    return modal("管理已有分享",nodes);
  }
  modal("分享成片",nodes,link?"替换旧链接":"创建七天链接",async()=>{
    const next=await libraryAPI(path,"POST");
    setTimeout(()=>sharePanel(id,title,next.link,true),0);
  });
}
async function showLibrary(){
  if(!libraryKey){
    const text=el("label","电影库登录码"),input=el("input");
    input.type="password";input.required=true;input.autocomplete="off";text.append(input);
    const file=el("input");file.type="file";file.accept=".txt";file.onchange=async()=>{
      const f=file.files[0];if(f&&f.size<256)input.value=(await f.text()).trim();
    };
    modal("登录个人电影库",[text,el("small","也可选择管理员签发的登录码文件。登录码只用于当前标签页，请勿填写 MiniMax 密钥。"),file],"登录",async()=>{
      const secret=input.value.trim();
      await libraryAPI("projects","GET",undefined,secret);
      libraryKey=secret;input.value="";setTimeout(showLibrary,0);
    });return;
  }
  try{
    const {items}=await libraryAPI("projects");
    const linked=projectLink();
    const save=copy=>button(copy?"另存副本":"保存到云端",()=>{
      modal("同步到私有电影库",[el("b",script().title),
        el("small","上传当前草稿、分镜图片、剪辑片段和成片。关联后，AI 导演会自动保存任务编号、通过检查的片段和新成片。其他编辑请再次手动保存。")],
        "确认保存",async()=>{await syncProject(copy);setTimeout(showLibrary,0);});
    });
    const logout=button("退出登录",()=>{
      libraryKey="";connections=new WeakMap();mediaIds=new WeakMap();apiKey="";
      dialog.close();cloudUpdate();
    });
    const nodes=[row(save(false),...(linked?[save(true)]:[]),logout),
      el("small","默认私有。退出后本机草稿和已打开的媒体仍保留。更换设备时请先保存，再登录并打开项目。")];
    if(!items.length)nodes.push(el("small","电影库还没有项目"));
    for(const it of items){
      const box=el("div",undefined,"group");
      const open=button("打开项目",()=>modal("打开云端项目",[el("b",it.title),
        el("small","将下载项目素材并替换本机草稿，请先保存本机改动。")],"打开",()=>openLibraryItem(it.id)));
      const actions=row(open);
      actions.append(libraryAction(it.movie==="yes"?"分享成片":"管理分享",async()=>{
        const data=await libraryAPI("projects/"+it.id+"/share");sharePanel(it.id,it.title,data.link,it.movie==="yes");
      }));
      box.append(el("b",(linked?.id===it.id?"当前 · ":"")+it.title),
        el("small",it.clips+" 段素材 · "+it.shots+" 镜 · "+new Date(it.updated).toLocaleString()),actions);
      nodes.push(box);
    }
    modal("个人电影库",nodes);
  }catch(e){message(e.message);}
}
function notifyFilm(title){
  $("#status").textContent="已完成 · "+title;
  if(window.Notification?.permission==="granted"){
    try{new Notification("Realizer · 成片已完成",{body:title,icon:"/logo.svg"});}catch{}
  }
}
function notificationButton(){
  if(!window.Notification||Notification.permission==="denied")return el("small","完成后在页面内提示");
  const b=button(Notification.permission==="granted"?"已开启完成通知":"开启本机完成通知",async()=>{
    const result=await Notification.requestPermission();
    b.textContent=result==="granted"?"已开启完成通知":"仅在页面内提示";
  });
  return b;
}

async function planSignature(d,plans){
  const serialized=JSON.stringify([d.model,d.region,d.resolution,d.duration,d.link,plans]);
  const bytes=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(serialized));
  return Array.from(new Uint8Array(bytes),x=>x.toString(16).padStart(2,"0")).join("");
}
async function readTaskClip(region,id,token,shot,signal){
  const r=await fetch("/api/h3/asset",{method:"POST",signal,
    headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},body:JSON.stringify({region,id})});
  if(!r.ok||r.headers.get("Content-Type")?.split(";")[0]!=="video/mp4")
    throw Error("无法读取片段。请核对任务状态或从制作记录手动下载。");
  return new File([await r.blob()],pad(shot)+".mp4",{type:"video/mp4"});
}
function recoverTake(cut){
  const state=cut.resume,{region,pending}=state;
  const {label,input}=keyInput();
  const uncertain=pending==="uncertain";
  const field=el("label","MiniMax 任务编号"),id=el("input");
  id.required=true;id.value=uncertain?"":pending;id.readOnly=!uncertain;field.append(id);
  modal("恢复第 "+(state.count+1)+" 镜",[field,label,
    el("small",uncertain?"上次提交结果未知。请核对 MiniMax 记录并填入对应编号。":"仅查询并取回已生成片段，不发起新拍摄。")],
    "查询并取回",async()=>{
      const secret=input.value.trim(),task=id.value.trim();
      const result=await h3("query",{region,id:task},secret);
      if(result.status!=="succeeded")throw Error("当前状态 "+result.status+"。未重新提交。");
      const file=await readTaskClip(region,task,secret,state.count+1);
      const take=await inspectTake(file,draft.duration);
      if(take.reason)throw Error("检查未通过 · "+take.reason);
      apiKey=secret;
      cut.files.push(file);state.pending=null;state.count++;
      try{await syncProject();}
      catch(e){cut.files.pop();state.count--;state.pending=pending;throw e;}
      tab="post";render();
    });
}
function checkpointControls(cut){
  const state=cut.resume;
  const reset=button("重置续拍进度",()=>modal("重置续拍进度",[
    el("small","保留已有媒体，清除续拍标记。重新拍摄将从第一镜开始并可能重复计费。请先核对平台任务。")],
    "我已核对，重置进度",async()=>{
      cut.resume=null;
      try{if(projectLink())await syncProject();}
      catch(e){cut.resume=state;throw e;}
      editor();
    }));
  fields.append(el("small","已通过 "+state.count+" / "+shots().length+" 镜 · "+(state.pending?"有待核对的任务":"可从 AI 导演继续")),reset);
  if(state.pending&&projectLink())fields.append(button("恢复待处理镜头",()=>recoverTake(cut)));
}
