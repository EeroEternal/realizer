"use strict";
// All selected clips, the audio graph and the export stay inside this tab.
const cloudCuts=new WeakMap();
function cloudPost(config){
  const project=script();
  if(!cloudCuts.has(project))cloudCuts.set(project,{files:[]});
  const cut=cloudCuts.get(project);
  if(cut.resume)checkpointControls(cut);
  const input=el("input");input.disabled=!!cut.resume;input.type="file";input.accept="video/*";input.multiple=true;
  input.onchange=()=>{
    if(input.files.length){cut.files=Array.from(input.files);editor();}
  };
  const label=el("label","按分镜顺序选择本机视频");label.append(input);
  fields.append(label,el("small","可选择下载的 H3 片段。音轨来自所选视频，字幕使用对应分镜的台词和起点。请在前台保持页面打开。"));
  cut.files.forEach((file,i)=>{
    fields.append(row(el("small",pad(i+1)+" · "+file.name),button("上移",()=>{
      [cut.files[i-1],cut.files[i]]=[file,cut.files[i-1]];editor();
    },!i||!!cut.resume),button("移除",()=>{cut.files.splice(i,1);editor();},!!cut.resume)));
  });
  const exportButton=button("合成并下载短片",async()=>{
    const clips=cut.files.slice(),opts={...config},story=structuredClone(project);
    const status=el("small","读取视频…");
    const controller=new AbortController();
    const cancel=button("停止合成",()=>controller.abort());
    modal("正在浏览器内合成",[status,cancel]);
    const stop=()=>controller.abort();
    dialog.addEventListener("close",stop,{once:true});
    try{
      const blob=await recordCut(clips,opts,story,controller.signal,text=>{status.textContent=text;});
      if(controller.signal.aborted)return;
      if(cut.url)URL.revokeObjectURL(cut.url);
      cut.blob=blob;
      cut.url=URL.createObjectURL(blob);
      cut.ext=blob.type.includes("mp4")?"mp4":"webm";
      cut.title=story.title;dialog.close();notifyFilm(story.title);
      if(script()===project&&tab==="post"){
        editor();$("#cutDownload").click();
      }
    }catch(e){
      if(controller.signal.aborted){dialog.close();return;}
      status.textContent=e.message;cancel.remove();
    }finally{dialog.removeEventListener("close",stop);}
  },!cut.files.length||cut.files.length>32);
  exportButton.className="accent";fields.append(exportButton,notificationButton());
  if(cut.files.length>32)fields.append(el("small","一次最多合成 32 镜"));
  if(cut.url){
    const a=el("a","下载上次合成 · "+cut.ext.toUpperCase());
    a.href=cut.url;a.id="cutDownload";a.download=cut.title+"."+cut.ext;
    fields.append(row(button("预览合成",()=>play(cut.url)),a));
  }
}
function drawCut(ctx,v,story,opts,index,last,closer){
  const {width:w,height:h}=ctx.canvas, t=v.currentTime, remaining=v.duration-t;
  const scale=Math.max(w/v.videoWidth,h/v.videoHeight)*closer;
  const x=v.videoWidth*scale,y=v.videoHeight*scale;
  ctx.filter={original:"none",amber:"sepia(16%) contrast(1.04)",cool:"saturate(0.82) hue-rotate(12deg) contrast(1.06)",mono:"grayscale(100%) contrast(1.08)"}[opts.grade];
  ctx.drawImage(v,(w-x)/2,(h-y)/2,x,y);ctx.filter="none";
  function tint(color,alpha){
    if(alpha<=0)return;
    ctx.globalAlpha=Math.min(1,alpha);ctx.fillStyle=color;ctx.fillRect(0,0,w,h);ctx.globalAlpha=1;
  }
  if(opts.transition!=="cut")tint(opts.transition,1-Math.min(index?t:10,last?10:remaining)/.27);
  if(opts.titles)tint("black",1-Math.min(!index?t:10,last?remaining:10)/.42);
  function words(text,align,dx,dy,size,alpha){
    ctx.save();ctx.textAlign=align;ctx.font="500 "+size+"px sans-serif";
    ctx.globalAlpha=Math.max(0,Math.min(1,alpha));
    ctx.fillStyle="#fff4da";ctx.shadowColor="#080808";ctx.shadowBlur=6;ctx.shadowOffsetY=2;
    ctx.fillText(text,dx,dy,w*.86);ctx.restore();
  }
  if(opts.titles){
    const span=last&&!index?Math.min(v.duration*.45,2.4):2.4;
    if(!index&&t<span)words(story.title,"left",w*.07,h*.18,h*.066,Math.min(t,span-t)/.32);
    if(last&&remaining<span)words(opts.credits,"right",w*.93,h*.18,h*.044,Math.min(remaining,span-remaining)/.32);
  }
  if(opts.subtitles){
    const lines=(story.shots[index]?.dialogue||[]).slice().sort((a,b)=>a.start-b.start);
    const cue=lines.find((line,i)=>t>=line.start&&t<Math.min(line.start+Math.max(1.35,line.text.length*.24),lines[i+1]?.start??Infinity));
    if(cue)words(cue.text,"center",w*.5,h*.91,h*.052,1);
  }
}
async function recordCut(files,opts,story,signal,progress){
  if(!window.MediaRecorder||!HTMLCanvasElement.prototype.captureStream||!window.AudioContext)
    throw Error("浏览器不支持录制，请使用支持 MediaRecorder 的浏览器");
  const mimeType=["video/mp4;codecs=avc1.42E01F,mp4a.40.2","video/webm;codecs=vp8,opus","video/webm","video/mp4"].find(t=>MediaRecorder.isTypeSupported(t));
  if(!mimeType)throw Error("浏览器没有可用的视频编码器");
  const audio=new AudioContext(),dest=audio.createMediaStreamDestination();
  const canvas=el("canvas"),ctx=canvas.getContext("2d",{alpha:false});
  const pieces=[];
  let recorder,stream,previous,raf;
  const clips=files.map(file=>{const v=el("video");v.playsInline=true;v.preload="auto";v.src=URL.createObjectURL(file);return v;});
  try{
    let timer;
    try{
      await Promise.race([audio.resume(),new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(Error("浏览器暂停了音频，请点剪辑页的合成按钮继续。")),6000);
      })]);
    }finally{clearTimeout(timer);}
    signal.throwIfAborted();
    await Promise.all(clips.map(v=>new Promise((resolve,reject)=>{
      const timeout=setTimeout(()=>fail("视频载入超时"),30000);
      const fail=text=>{clearTimeout(timeout);reject(Error(text));};
      v.onerror=()=>fail("无法解码所选视频");
      signal.addEventListener("abort",()=>fail("已取消"),{once:true});
      v.onloadeddata=()=>{
        clearTimeout(timeout);
        if(!v.videoWidth||!Number.isFinite(v.duration)||v.duration<=0)return fail("视频尺寸或时长无效");
        audio.createMediaElementSource(v).connect(dest);resolve();
      };
    })));
    const first=clips[0],scale=Math.min(1,1280/Math.max(first.videoWidth,first.videoHeight));
    canvas.width=Math.round(first.videoWidth*scale/2)*2;canvas.height=Math.round(first.videoHeight*scale/2)*2;
    stream=canvas.captureStream(24);stream.addTrack(dest.stream.getAudioTracks()[0]);
    recorder=new MediaRecorder(stream,{mimeType,videoBitsPerSecond:5000000});
    recorder.ondataavailable=e=>{if(e.data.size)pieces.push(e.data);};
    const stopped=new Promise(resolve=>{recorder.onstop=resolve;});
    for(const [i,v] of clips.entries()){
      signal.throwIfAborted();
      const lens=story.shots[i]?.lens_mm??50,size=lens<35?0:lens<80?1:2;
      const zoom=opts.framing==="auto"&&size===previous?(size===2?1.06:1.13):1;
      previous=zoom===1?size:null;
      progress("正在合成第 "+(i+1)+" / "+files.length+" 镜");
      v.playbackRate={original:1,calm:.94,brisk:1.12}[opts.pace];
      const paint=()=>drawCut(ctx,v,story,opts,i,i===clips.length-1,zoom);
      paint();
      if(!i)recorder.start(1000);
      await new Promise((resolve,reject)=>{
        const fail=()=>reject(Error("视频播放或录制中断"));
        signal.addEventListener("abort",fail,{once:true});
        v.onended=resolve;v.onerror=fail;recorder.onerror=fail;
        function step(){paint();if(!v.ended)raf=requestAnimationFrame(step);}
        v.play().then(step,fail);
      });
      cancelAnimationFrame(raf);
    }
    recorder.stop();await stopped;
    if(!pieces.length)throw Error("未生成视频数据");
    return new Blob(pieces,{type:mimeType.split(";")[0]});
  }finally{
    cancelAnimationFrame(raf);
    if(recorder?.state==="recording")recorder.stop();
    stream?.getTracks().forEach(t=>t.stop());
    for(const v of clips){v.pause();URL.revokeObjectURL(v.src);v.removeAttribute("src");v.load();}
    await audio.close();
  }
}
