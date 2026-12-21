"use strict";
const regions={global:"国际 · api.minimax.io",cn:"中国 · api.minimax.cn"};
function writerDialog(){
  const d={region,idea:script().logline||"",shots:Math.min(12,shots().length),duration:draft.duration};
  const {label,input}=keyInput();
  modal("一句话编剧",[
    field("故事创意",d,"idea",{rows:4},noop),
    row(field("分镜数",d,"shots",{max:12},noop),field("每镜秒数",d,"duration",{min:4,max:15},noop)),
    field("API 区域",d,"region",{items:regions},noop),label,
    el("small","只提交一次 MiniMax-M3.1-Flash 编剧请求，按账户规则计费。成功后替换当前草稿，请先保存需要保留的内容。拍摄需另行确认。")
  ],"确认调用编剧",async()=>{
    const token=input.value.trim();
    if(!d.idea.trim()||d.idea.length>1800)throw Error("请输入 1 至 1800 字的创意");
    const result=await h3("write",d,token);
    const next=cloudDraft({duration:d.duration,script:result.script});
    apiKey=token;input.value="";region=d.region;
    detach();draft=next;selected=0;tab="shot";persist();render();
    $("#status").textContent="分镜已生成。核对演员和剧情后，打开「AI 导演」拍摄。";
  });
}
function dataURL(blob){
  return new Promise((resolve,reject)=>{
    const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=()=>reject(Error("首帧读取失败"));r.readAsDataURL(blob);
  });
}
async function prepareShots(config){
  const plans=[],previous=new Map();
  for(const [i,s] of shots().entries()){
    const problem=msg=>Error("第 "+(i+1)+" 镜"+msg);
    if(!s.action?.trim()||!s.outcome?.trim())throw problem("缺少动作或结尾画面");
    if((s.dialogue||[]).some(l=>!l.text?.trim()||!s.cast.includes(l.actor)||!(l.start>=0&&l.start<config.duration)||
      !((l.speed??1)>=0.7&&(l.speed??1)<=1.4)))throw problem("对白无效");
    const a=s.acoustics;
    if(a&&a.effect!=="off"&&!(a.offset>=0&&a.offset<config.duration))throw problem("音效起点无效");
    const prompt=cloudPrompt(s);
    if(prompt.length>7000)throw problem("提示词过长");
    const plan={prompt};
    if(s.use_board){
      if(!s.board||s.transition!=="cut")throw problem("首帧设置无效");
      const file=await frame(s.board);
      if(!file)throw problem("缺少本机首帧，请重新导入");
      plan.image=await dataURL(file);
    }else if(s.transition==="continue"||s.transition==="return"||
      (config.link==="yes"&&i>0&&s.scene===shots()[i-1].scene&&s.cast.length===1&&
       shots()[i-1].cast.length===1&&s.cast[0]===shots()[i-1].cast[0])){
      const anchor=previous.get(s.scene);
      if(anchor===undefined||(s.transition!=="return"&&anchor!==i-1))throw problem("没有可接续的同场景镜头");
      plan.anchor=anchor;
    }
    plans.push(plan);previous.set(s.scene,i);
  }
  return plans;
}
function waitMedia(v,event){
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>fail(),20000);
    function clean(){clearTimeout(timer);v.removeEventListener("error",fail);v.removeEventListener(event,ok);}
    function fail(){clean();reject(Error("浏览器无法解码或读取片段，已停止提交"));}
    function ok(){clean();resolve();}
    v.addEventListener(event,ok);v.addEventListener("error",fail);
  });
}
async function inspectTake(file,duration){
  const v=el("video"),canvas=el("canvas"),ctx=canvas.getContext("2d",{willReadFrequently:true});
  v.muted=true;v.preload="auto";v.playsInline=true;
  try{
    const ready=waitMedia(v,"loadeddata");v.src=URL.createObjectURL(file);await ready;
    if(!v.videoWidth||!Number.isFinite(v.duration))throw Error("无法读取视频时长");
    if(v.duration<duration*.82)return {reason:"片段过短"};
    canvas.width=64;canvas.height=36;
    let last,delta=0,bright=0;
    for(const fraction of [.1,.35,.6,.85,1]){
      const ready=waitMedia(v,"seeked");
      v.currentTime=Math.min(v.duration-.04,v.duration*fraction);await ready;
      ctx.drawImage(v,0,0,64,36);
      const data=ctx.getImageData(0,0,64,36).data;
      for(let j=0;j<data.length;j+=4){
        bright+=(data[j]+data[j+1]+data[j+2])/3;
        if(last)delta+=Math.abs(data[j+1]-last[j+1]);
      }
      last=data;
    }
    const mean=bright/(64*36*5);
    if(mean<3||mean>252)return {reason:"近乎全黑或全白"};
    if(delta/(64*36*4)<.4)return {reason:"画面近乎静止"};
    const scale=Math.min(1,1280/Math.max(v.videoWidth,v.videoHeight));
    canvas.width=Math.round(v.videoWidth*scale);canvas.height=Math.round(v.videoHeight*scale);
    ctx.drawImage(v,0,0,canvas.width,canvas.height);
    return {file,last:canvas.toDataURL("image/jpeg",.93)};
  }finally{URL.revokeObjectURL(v.src);v.removeAttribute("src");v.load();}
}
function directorDialog(){
  const d={region,model:"MiniMax-H3",duration:draft.duration,resolution:"768P",ratio:"16:9",
    price:"",budget:"",retakes:0,link:"no"};
  const saved=cloudCuts.get(script()),resume=saved?.resume;
  if(resume&&!projectLink())return message("请登录电影库并重新打开项目，或在剪辑页重置续拍进度。");
  if(resume?.pending)return recoverTake(saved);
  if(resume?.count>=shots().length)return message("已完成全部镜头，可在剪辑页合成或重置续拍进度。");
  if(resume)Object.assign(d,{region:resume.region,model:resume.model,resolution:resume.resolution,link:resume.link});
  const {label,input}=keyInput(),estimate=el("small"),count=shots().length-(resume?.count||0);
  const update=()=>{
    try{
      const q=quote(d,count);
      estimate.textContent=count+" 镜 · 首轮 "+(q.base/10000).toFixed(4)+" · 最多 "+q.limit+" 次提交，估算上限 "+(q.maximum/10000).toFixed(4);
    }catch(e){estimate.textContent=e.message;}
  };
  const model=field("模型",d,"model",{items:{"MiniMax-H3":"H3","MiniMax-H3-Highspeed":"H3 Highspeed"}},update);
  const size=field("分辨率",d,"resolution",{items:{"768P":"768P","480P":"480P"}},update);
  const price=field("每秒单价",d,"price",{},update),cap=field("本次预算",d,"budget",{},update);
  for(const n of [price,cap])n.querySelector("input").inputMode="decimal";
  const zone=field("API 区域",d,"region",{items:regions},update);
  for(const n of [model,size,zone])n.addEventListener("change",()=>{price.querySelector("input").value=d.price="";update();});
  const summary=el("details");summary.append(el("summary",script().title+" · "+count+" 镜 · 查看拍摄内容"));
  for(const [i,s] of shots().entries())summary.append(el("p",pad(i+1)+" · "+cloudPrompt(s)));
  update();
  const sync=projectLink()?("已关联私有电影库 · 自动同步任务进度、片段和成片。"+(resume?"已通过 "+resume.count+" 镜，预算仅计算余下镜头。":"本轮会替换项目中的旧剪辑素材。")):"本轮未关联电影库，如需跨设备续拍，请先保存到云端。";
  modal("AI 导演 · 连续拍摄",[summary,el("small",sync),notificationButton(),row(model,size),zone,
    row(field("每镜秒数",d,"duration",{min:4,max:15},update),field("每镜最多重拍",d,"retakes",{min:0,max:2},update)),
    field("同场景连续单人镜头",d,"link",{items:{no:"按分镜设置",yes:"自动沿用上一镜末帧"}},noop),
    row(price,cap),estimate,
    el("small","请按账户实际费率填写，单价和预算须同币种。按提交次数限制本轮 H3 用量，非平台账单硬上限。首帧和接续镜头会上传参考画面。仅片段过短、近乎全黑全白或静止时按额度重拍。"),
    label,el("small","保持页面打开。已提交的任务可能计费，停止后不会再提交下一镜。全部通过后在浏览器内合成。")
  ],"确认付费拍摄",async()=>{
    const token=input.value.trim();
    if(!/^[!-~]{8,4096}$/.test(token))throw Error("请填写 MiniMax API Key");
    const config=Object.freeze({...d});
    const q=quote(config,count);
    if(!window.MediaRecorder||!window.AudioContext||!HTMLCanvasElement.prototype.captureStream)
      throw Error("此浏览器不支持合成，请换用支持 MediaRecorder 的浏览器");
    const plans=await prepareShots(config);
    const signature=await planSignature(config,plans);
    const prefix=[];
    if(resume){
      if(signature!==resume.signature||saved.files.length!==resume.count)
        throw Error("分镜、参考图或拍摄参数与进度不符，请恢复原设置或重置续拍进度。");
      for(const file of saved.files){
        const take=await inspectTake(file,config.duration);
        if(take.reason)throw Error("已保存片段不可用，请核对项目。");
        prefix.push(take);
      }
    }
    if(JSON.stringify(config)!==JSON.stringify(d)||input.value.trim()!==token)
      throw Error("拍摄配置发生变化，请重新确认。");
    apiKey=token;region=config.region;input.value="";draft.duration=config.duration;persist();
    setTimeout(()=>runFilm(config,plans,q,token,signature,prefix),0);
  });
}
async function runFilm(config,plans,amount,token,signature,prefix){
  stop();
  const project=script(),story=structuredClone(project);
  const status=el("small"),charge=el("small"),progress=el("progress"),log=el("div",undefined,"runLog");
  progress.max=plans.length;progress.value=prefix.length;
  const controller=new AbortController();
  const stopNext=button("停止后续提交",()=>{
    controller.abort();stopNext.disabled=true;status.textContent="正在停止，已提交任务仍可在记录中查询。";
  });
  modal("导演进度",[status,progress,charge,stopNext,log]);
  $("#close").hidden=true;
  const prevent=e=>e.preventDefault();
  dialog.addEventListener("cancel",prevent);
  const check=()=>{
    if(controller.signal.aborted||apiKey!==token)throw Error("已停止后续提交。");
    if(document.hidden)throw Error("页面已切到后台，已停止后续提交。");
  };
  const cut={files:prefix.map(t=>t.file)};
  const linked=!!projectLink();
  async function checkpoint(pending){
    if(!linked)return;
    cut.resume={signature,region,model,resolution,link:config.link,count:cut.files.length,pending};
    const old=cloudCuts.get(project);
    cloudCuts.set(project,cut);
    try{await syncProject();}
    catch(e){
      if(old&&old!==cut)cloudCuts.set(project,old);
      throw e;
    }
    if(old&&old!==cut&&old.url)URL.revokeObjectURL(old.url);
  }
  const note=text=>log.prepend(el("small",text));
  const {region,model,duration,resolution,ratio}=config;
  async function shoot(plan,image,entry){
    const shot=entry.index+1,tag="第 "+shot+" 镜 · 第 "+entry.attempt+" 次";
    charge.textContent="已请求 "+entry.sent+" / "+amount.limit+" 次 · 估算用量 "+(entry.estimate/10000).toFixed(4);
    status.textContent=tag+" · 正在提交";
    await checkpoint("uncertain");
    if(controller.signal.aborted||document.hidden)await checkpoint(null);
    check();
    const result=await h3("create",{region,model,duration,resolution,ratio,prompt:plan.prompt,image},token);
    if(!result.id)throw Error("提交状态未知，请核对平台记录。");
    const task={id:result.id,region,shot,title:story.title,status:"queued"};
    tasks.unshift(task);saveTasks();note(tag+" · "+result.id);
    await checkpoint(task.id);
    for(let n=0;n<220;n++){
      check();
      if(n)await new Promise(resolve=>setTimeout(resolve,5500));
      check();
      await refresh(task,token);
      if(task.status==="succeeded")break;
      if(!["queued","running"].includes(task.status))throw Error("生成未完成，已停止，请查看制作记录。");
      status.textContent=tag+" · "+(task.status==="queued"?"排队中":"生成中");
    }
    if(task.status!=="succeeded")throw Error("等待超时，已停止。请在制作记录中继续查询。");
    check();status.textContent=tag+" · 检查视频";
    const file=await readTaskClip(region,task.id,token,shot,controller.signal);
    check();
    const take=await inspectTake(file,duration);
    note(tag+" · "+(take.reason||"检查通过"));
    if(!take.reason){
      cut.files.push(file);progress.value=shot;
      if(shot===1){
        const prior=cloudCuts.get(project);
        if(prior?.url)URL.revokeObjectURL(prior.url);
        cloudCuts.set(project,cut);
      }
    }
    await checkpoint(null);
    return take;
  }
  try{
    await direct(config,plans,{shoot,check,prefix});
    check();stopNext.textContent="停止合成";
    const options={...postDefaults,...postSettings.get(project)};
    const blob=await recordCut(cut.files,options,story,controller.signal,text=>{status.textContent=text;});
    check();
    cut.blob=blob;
    cut.url=URL.createObjectURL(blob);cut.title=story.title;cut.ext=blob.type.includes("mp4")?"mp4":"webm";
    await checkpoint(null);notifyFilm(story.title);
    status.textContent="已完成 · "+plans.length+" 镜。关闭进度窗口后可预览和下载。";
  }catch(e){
    status.textContent=controller.signal.aborted?"已停止。已提交任务可在制作记录中查询。":e.message;
  }finally{
    dialog.removeEventListener("cancel",prevent);$("#close").hidden=false;stopNext.remove();
    if(cut.files.length||cut.resume)tab="post";
    render();
  }
}
