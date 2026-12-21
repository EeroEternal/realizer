"use strict";
const cloudMode=document.documentElement.dataset.cloud==="h3";
const $ = s => document.querySelector(s);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const button = (text, action, disabled=false) => {
  const node = el("button",text);
  node.type="button"; node.onclick=action; node.disabled=disabled;
  return node;
};
const pad = n => String(n).padStart(2,"0");
const dialog = $("dialog"), video=$("video"), fields=$("#fields");
const base="/api/studio/", key="realizer-studio-v28";
const historyList=JSON.parse(localStorage.getItem(key+"-history")||"[]");
let reviewSource=null,dubSource=null;
let draft, demo, selected=0, tab="shot", job=null, info=null, timer, busy=false;
const script=()=>draft.script, shots=()=>script().shots;
const active=()=>info && ["running","queued"].includes(info.status);
const stateName={selected:"已入选",rejected:"未入选",alternate:"备选",reviewing:"审片中",submitted:"生成中",submitting:"提交中",failed:"失败",uncertain:"结果未知"};
async function api(path,body){
  const r=await fetch(base+path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await r.json();
  if(!r.ok)throw Error(Array.isArray(data.detail)?data.detail.map(e=>e.loc.join(".")+" "+e.msg).join("\n"):data.detail||"请求失败");
  return data;
}
function persist(){
  try{
    localStorage.setItem(key,JSON.stringify({draft,job,selected,reviewSource,dubSource}));
    $("#saveState").textContent="已保存到本机";
  }catch{$("#saveState").textContent="本机存储不可用";}
}
function stop(){
  video.pause(); video.removeAttribute("src"); video.load(); video.hidden=true;$("#poster").hidden=false;
}
function detach(){
  reviewSource=null;dubSource=null;clearTimeout(timer);job=null;info=null;stop();
}
function edit(onlyRefs=false){
  const source=info?.status==="complete"?job:reviewSource;
  const audioSource=info?.status==="complete"?job:dubSource;
  if(job)detach();
  reviewSource=onlyRefs===true?source:null;
  dubSource=onlyRefs==="sound"?audioSource:null;
  persist(); list(); update();
}
function play(url){
  $("#poster").hidden=true; video.hidden=false; video.src=url; video.play().catch(()=>{});
}
function showShot(i){
  selected=i;stop();persist();render();
  const takes=info?.shots[i]?.takes||[];
  const winner=takes.findIndex(t=>t.status==="selected");
  if(winner>=0)play(base+"jobs/"+job+"/clips/"+(i+1)+"/"+(winner+1));
}
function row(...nodes){const n=el("div",undefined,"row");n.append(...nodes);return n;}
function field(label,obj,k,options={},change=edit){
  const n=el("label",label),input=el(options.items?"select":options.rows?"textarea":"input");
  if(options.items)for(const [id,text] of Object.entries(options.items))input.add(new Option(text,id));
  if(options.rows)input.rows=options.rows;
  if(options.max)Object.assign(input,{type:"number",min:options.min??1,max:options.max});
  input.value=obj[k]===null&&options.items?.null?"null":obj[k]??"";
  input.required=true;
  input.oninput=()=>{obj[k]=options.max?Number(input.value):input.value;change();};
  n.append(input);return n;
}
function art(n,s){
  if(cloudMode && s.board){
    cloudArt(n,s);
    return;
  }
  if(s.board){
    n.style.backgroundImage="url("+base+"boards/"+encodeURIComponent(s.board)+")";
    n.style.backgroundPosition="center";
    n.style.backgroundSize=n.id==="poster"?"contain":"cover";
    if(n.id==="poster")n.querySelector("span").textContent=s.use_board?"视频首帧":"分镜预览";
    return;
  }
  const index=demo.shots.findIndex(t=>t.action===s.action && t.scene===s.scene);
  n.style.backgroundImage=index<0?"linear-gradient(145deg,#344346,#182229 70%,#4b3328)":"url(/studio/umbrella.png)";
  n.style.backgroundPosition=(index%2?"100%":"0%")+" "+(index>1?"100%":"0%");
  n.style.backgroundSize=n.id==="poster"?"201% 201%":"auto 203%";
  if(n.id==="poster")n.querySelector("span").textContent=index<0?"待拍摄 · "+s.lens_mm+" mm":"分镜示意";
}
function list(){
  const container=$("#shots"); container.replaceChildren();
  $("#stats").textContent=shots().length+" 镜 · "+shots().length*draft.duration+" s";
  $("#add").disabled=shots().length>=32;
  shots().forEach((s,i)=>{
    const b=button("",()=>showShot(i)); b.className="shot"+(i===selected?" active":"");
    const thumb=el("div",undefined,"thumb"),desc=el("div");art(thumb,s);
    thumb.append(el("span",pad(i+1)));
    desc.append(el("b",script().scenes[s.scene]?.title||"未指定"),el("small",s.lens_mm+" mm　"+draft.duration+" s"+(info?.shots[i]?.selected?"　✓":"")));
    b.append(thumb,desc);container.append(b);
  });
  $("#summary").textContent=script().logline;
}
function update(){
  const shot=shots()[selected],current=info?.shots[selected],complete=info?.status==="complete";
  $("#monitorLabel").textContent="SHOT "+pad(selected+1)+" / "+pad(shots().length)+"　"+script().scenes[shot.scene].title;
  $("#mode").textContent=info?.dub_of?"原片配音":info?.review_of?"原片复审":draft.provider==="mock"?"模拟制作":"FastH3";
  $("#time").textContent=pad(selected*draft.duration)+" s　/　"+pad(shots().length*draft.duration)+" s";
  $("#prev").disabled=!selected;$("#next").disabled=selected===shots().length-1;
  $("#review").hidden=!complete&&!reviewSource;
  $("#pin").hidden=!complete;
  $("#finish").hidden=!info?.can_finish;
  $("#watch").disabled=!complete;$("#redo").disabled=!complete;
  $("#download").hidden=!complete;
  if(complete)$("#download").href=base+"jobs/"+job+"/master?download=true";
  $("#settings").disabled=$("#autoFilm").disabled=!!active();
  $("#anchor").checked=!!shot.use_board;
  $("#anchor").disabled=!shot.board||shot.transition!=="cut";
  $("#anchor").parentElement.title=shot.transition==="cut"?"生成或导入后可选":"接续镜头使用前镜末帧";
  $("#removeBoard").hidden=!shot.board;
  $("#boardDownload").hidden=!shot.board;
  if(shot.board)$("#boardDownload").href=base+"boards/"+shot.board;
  art($("#poster"),shot);
  const progress=info?.stage||"制作中";
  const count=info?.shots.length?" · 已选 "+info.shots.filter(s=>s.selected).length+" / "+shots().length+" 镜":"";
  $("#status").textContent=info?.status==="failed" ? (info.stage||"制作")+"失败 · "+(info.error||"请检查服务后重试") : (active()?progress+count:
    complete?"已完成 · "+(draft.provider==="mock"?"模拟片为测试图案":"FastH3")+(current?.reused?" · 沿用上版素材":""):shot.movement+"　·　"+shot.lighting);
  const area=$("#takes"); area.replaceChildren();
  if(cloudMode){cloudUpdate();return;}
  const stems=$("#stems");stems.replaceChildren();stems.hidden=!info?.sound;
  if(info?.sound){
    const addFile=(file,label)=>{
      const a=el("a",label);a.href=base+"jobs/"+job+"/audio/"+file;a.download=file;stems.append(a);
    };
    if(info.sound.effects)addFile("effects.wav","音效 WAV");
    const count=info.sound.lip_frames?.[selected+1];
    if(count!==undefined)area.append(el("small",count?"嘴部动画 · "+count+" 帧":"本镜保留原始嘴部画面"));
    if(info.sound.music!=="off")addFile("score.wav","配乐 WAV");
    if(info.sound.lines.length){
      addFile("dialogue.wav","对白 WAV");addFile("dialogue.srt","字幕 SRT");
    }
    const status={manual:"手动起点",near_zero:"时差较小",adjusted:"已调整起点",inconclusive:"口型证据不足，保留起点"};
    for(const line of info.sound.lines.filter(c=>c.shot===selected+1)){
      area.append(el("small",line.actor+" · "+line.start.toFixed(2)+" s · "+line.text+" · "+status[line.timing.status]));
    }
  }
  if(draft.vision && shot.cast.length){
    for(const name of shot.cast){
      if(draft.references?.portraits?.[name]){
        area.append(el("small",name+" · 固定演员图"+(shot.cast.length===1&&draft.min_identity!=null?" · 最低 "+draft.min_identity+" 分":"")));
        continue;
      }
      const first=shots().findIndex(b=>b.cast.length===1&&b.cast[0]===name);
      if(first<0||first>selected)continue;
      const ref=first===selected?name+" · 首次单人出镜，选片后用作参考":name+" · 参考第 "+pad(first+1)+" 镜";
      area.append(el("small",ref+(first<selected && shot.cast.length===1 && draft.min_identity!=null?
        " · 最低 "+draft.min_identity+" 分":"")));
    }
  }
  if(!current?.takes.length)area.append(el("small","拍摄后可在这里对比候选、查看评分和换片。"));
  current?.takes.forEach((t,i)=>{
    const line=el("div",undefined,"candidate");
    line.append(button("▷　"+pad(i+1),()=>play(base+"jobs/"+job+"/clips/"+(selected+1)+"/"+(i+1)),!t.ready),
      el("b",stateName[t.status]||t.status),el("small",t.score!=null?t.score+" 分":"…"),el("div","","spacer"));
    if(t.review_model)line.append(el("small","审片模型 "+t.review_model));
    if(t.scores?.identity!=null)line.append(el("small","角色一致性 "+t.scores.identity));
    for(const [k,label] of [["costume","服装"],["setting","场景"]]){
      if(t.scores?.[k]!=null)line.append(el("small",label+" "+t.scores[k]));
    }
    if(complete && t.status==="alternate")line.append(button("改用此片",()=>revise(i+1)));
    if(t.error||t.notes?.length)line.append(el("small",t.error||t.notes.join(" · "),"note"));
    area.append(line);
  });
}
function render(){
  $("#title").value=script().title;list();update();editor();
}
function refs(){
  return draft.references??={portraits:{},costumes:{},scenes:{}};
}
function removeRef(kind,name){
  const r=refs();delete r[kind][name];
  if(!Object.keys(r.costumes).length)r.min_costume=null;
  if(!Object.keys(r.scenes).length)r.min_setting=null;
}
function setRef(kind,name,id){
  const r=refs();r[kind]={...r[kind],[name]:id};
}
function reference(kind,name,label){
  const id=refs()[kind][name],box=el("div",undefined,"reference");
  const pick=el("input");pick.hidden=true;pick.type="file";pick.accept="image/jpeg,image/png";
  pick.onchange=async()=>{
    const file=pick.files[0];if(!file)return;pick.value="";
    modal(label,[el("div",file.name),el("small","仅供本地视觉审片。设为首帧后才会用于视频生成。")],"保存参考",async()=>{
      setRef(kind,name,await uploadImage(file));edit(true);editor();
    });
  };
  box.append(row(el("small",label),button(id?"替换":"上传",()=>pick.click())),pick);
  if(id){
    const img=el("img");img.src=base+"boards/"+id;img.alt=label;
    const shot=shots()[selected],applies=kind==="scenes"?shot.scene===name:shot.cast.includes(name);
    const actions=row(button("清除",()=>{removeRef(kind,name);edit(true);editor();}));
    if(applies&&kind!=="costumes"&&shot.transition==="cut"){
      actions.append(button("设为本镜首帧",()=>{
        modal("使用参考图拍摄",[el("small","会替换本镜分镜图。FastH3 将收到整张原图，后续更换审片参考不会改变这个首帧。")],"确定",()=>{
          shot.board=id;shot.use_board=true;stop();edit();
        });
      }));
    }
    box.append(img,actions);
  }
  return box;
}
$("#pin").onclick=()=>{
  const shot=shots()[selected],options=[];
  function option(kind,name,label){
    const c=el("input"),n=el("label",label,"chip");c.type="checkbox";n.prepend(c);
    options.push({c,n,kind,name});
  }
  if(shot.cast.length===1){
    option("portraits",shot.cast[0],shot.cast[0]+" · 演员");
    option("costumes",shot.cast[0],shot.cast[0]+" · 服装");
  }
  option("scenes",shot.scene,script().scenes[shot.scene].title+" · 场景");
  modal("固定第 "+pad(selected+1)+" 镜末帧",[el("small","为新草稿指定审片参考。勾选的类别将替换已有参考，原影片保留在制作记录中。"),...options.map(o=>o.n)],"固定参考",async()=>{
    const checked=options.filter(o=>o.c.checked);
    if(!checked.length)throw Error("请选择参考类别");
    const {board}=await api("jobs/"+job+"/still/"+(selected+1),{});
    for(const o of checked)setRef(o.kind,o.name,board);
    tab=checked[0].kind==="scenes"?"scene":"cast";edit(true);render();
  });
};
let localProfiles=[];
const emotions={natural:"自然",soft:"轻声",sad:"低落",joy:"欣喜",urgent:"急切"};
const ambienceStyles={off:"无环境音",room:"室内底噪",rain:"雨声",wind:"风声"};
const effectStyles={off:"无动作音",steps:"脚步声",tick:"钟表滴答",knock:"敲门声",click:"机械咔嗒"};
const dynamics={normal:"平稳",quiet:"轻柔",rise:"渐强"};
const voiceStyles={1:"温和中音",2:"清亮中高音",3:"柔和中音",8:"轻盈高音",10:"沉稳低音",15:"自然中低音"};
const musicStyles={off:"无配乐",warm:"温暖 · 72 BPM",mystery:"悬疑 · 60 BPM",bright:"轻快 · 106 BPM"};
function soundEditor(shot){
  const sound=draft.sound??={music:"off",music_db:-16,original_db:-18,voices:{}};
  sound.voices??={};
  const scene=shot.acoustics??={ambience:"off",effect:"off",level:-10,offset:0,intensity:"normal"};
  const changed=()=>edit("sound");
  function number(label,obj,k,min,max,step=1){
    const n=field(label,obj,k,{min,max},changed),input=n.querySelector("input");
    input.type="number";input.min=min;input.max=max;input.step=step;
    input.oninput=()=>{obj[k]=Number(input.value);changed();};
    return n;
  }
  if(!cloudMode){
    const source=info?.status==="complete"?job:dubSource;
    if(source)fields.append(button("用原片重新配音",()=>{
      modal("重新配音",[el("small","沿用已入选的素材，合成全片声音及选定的嘴部动画，保存为新版本。不会调用视频生成服务。")],"开始混音",()=>start("jobs/"+source+"/dub",draft));
    }));
  }
  fields.append(field("全片配乐",sound,"music",{items:musicStyles},changed));
  fields.append(field("本镜配乐走势",scene,"intensity",{items:dynamics},changed));
  if(!cloudMode)fields.append(number("配乐增益（dB）",sound,"music_db",-45,0),
    field("对白镜头原声",sound,"original_db",{items:{"-18":"减弱 18 dB","-24":"减弱 24 dB","-30":"减弱 30 dB",0:"保留",null:"静音"}},()=>{
      sound.original_db=sound.original_db==="null"?null:Number(sound.original_db);changed();
    }));
  const fx=el("div",undefined,"group");
  fx.append(field("本镜环境",scene,"ambience",{items:ambienceStyles},changed),
    field("动作音效",scene,"effect",{items:effectStyles},changed),
    number("音效起点（秒）",scene,"offset",0,14.95,.05));
  if(!cloudMode)fx.append(number("环境与动作音增益（dB）",scene,"level",-45,0));
  fields.append(fx);
  if(!cloudMode){
    const label=el("label","全片嘴部动画 · 实验性","chip"),toggle=el("input");
    toggle.type="checkbox";toggle.checked=!!sound.animate_lips;
    toggle.onchange=()=>{sound.animate_lips=toggle.checked;changed();};
    label.prepend(toggle);fields.append(label);
  }
  fields.append(el("small",cloudMode?"云端将台词、声线风格和配乐要求写入 H3 提示词。实际声音与口型由模型生成。":"本机中文配音。每位演员的声线在全片共用。口型对齐只调整发声时间。嘴部动画根据音量调整单人正面镜头的唇部开合。"));
  const preset=name=>Number(Object.keys(voiceStyles)[Object.keys(script().actors).indexOf(name)%Object.keys(voiceStyles).length]);
  const assign=name=>{if(!Object.hasOwn(sound.voices,name))sound.voices={...sound.voices,[name]:preset(name)};};
  for(const name of shot.cast){
    const pick={id:sound.voices[name]??(shots().some(s=>s.dialogue?.some(l=>l.actor===name))?1:preset(name))};
    fields.append(field(name+" · 声线",pick,"id",{items:voiceStyles},()=>{
      sound.voices={...sound.voices,[name]:Number(pick.id)};changed();
    }));
    if(!cloudMode&&(localProfiles.length||sound.profiles?.[name])){
      const ref={id:sound.profiles?.[name]??""};
      const choices={"":"使用预设声线",...Object.fromEntries(localProfiles.map(id=>[id,id]))};
      if(ref.id&&!localProfiles.includes(ref.id))choices[ref.id]="不可用 · "+ref.id;
      fields.append(field(name+" · 已授权参考声线",ref,"id",{items:choices},()=>{
        sound.profiles={...sound.profiles,[name]:ref.id};
        if(!ref.id)delete sound.profiles[name];
        changed();
      }));
    }
  }
  const lines=shot.dialogue??=[];
  lines.forEach((line,i)=>{
    const g=el("div",undefined,"group");
    g.append(field("发言人",line,"actor",{items:Object.fromEntries(shot.cast.map(a=>[a,a]))},()=>{assign(line.actor);changed();}),
      field("台词",line,"text",{rows:2},changed),number("本镜起点（秒）",line,"start",0,14.95,.05));
    line.emotion??="natural";line.speed??=1;
    g.append(row(field("语气",line,"emotion",{items:emotions},changed),number("语速倍率",line,"speed",0.7,1.4,.01)));
    g.querySelector("textarea").maxLength=120;
    if(!cloudMode){
      const label=el("label","按口型对齐时间","chip"),c=el("input");
      c.type="checkbox";c.checked=line.align;c.onchange=()=>{line.align=c.checked;changed();};label.prepend(c);
      const audio=el("audio");audio.controls=true;audio.hidden=true;
      const listen=button("试听",async()=>{
        listen.disabled=true;
        try{
          const r=await fetch(base+"voice",{method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({voice:sound.voices[line.actor]??1,text:line.text,speed:line.speed,emotion:line.emotion,profile:sound.profiles?.[line.actor]})});
          if(!r.ok)throw Error((await r.json()).detail);
          if(audio.src)URL.revokeObjectURL(audio.src);
          audio.src=URL.createObjectURL(await r.blob());audio.hidden=false;await audio.play();
        }catch(e){message(e.message);}finally{listen.disabled=false;}
      });
      g.append(label,listen,audio);
    }
    g.append(button("移除台词",()=>{lines.splice(i,1);changed();editor();}));fields.append(g);
  });
  fields.append(button(shot.cast.length?"＋ 添加台词":"请先选择出镜演员",()=>{
    assign(shot.cast[0]);
    lines.push({actor:shot.cast[0],text:"",start:lines.length?lines.at(-1).start+2:0.3,align:false});
    changed();editor();fields.scrollTop=fields.scrollHeight;
  },!shot.cast.length||lines.length>=8));
}
const postDefaults={pace:"original",framing:"auto",transition:"black",grade:"amber",titles:true,credits:"REALIZER",subtitles:true};
const grades={original:"原色",amber:"暖琥珀",cool:"冷青",mono:"黑白"};
const paces={original:"原速",calm:"舒缓 · 0.94×",brisk:"紧凑 · 1.12×"};
const postSettings=new Map();
function postEditor(){
  const id=job, versions=info?.edits||[];
  if(!cloudMode&&info?.status!=="complete"){
    fields.append(el("small","请先完成影片制作，或从制作记录打开已完成的影片。"));
    return;
  }
  const key=id||script();
  if(!postSettings.has(key))postSettings.set(key,{...postDefaults,...versions[0]?.settings});
  const config=postSettings.get(key);
  fields.append(el("b","剪辑与后期"),
    field("节奏",config,"pace",{items:paces},noop),
    field("景别",config,"framing",{items:{auto:"相似景别交替推近",original:"保持原构图"}},noop),
    field("镜间转场",config,"transition",{items:{cut:"硬切",black:"淡至黑场",white:"淡至白场"}},noop),
    field("统一调色",config,"grade",{items:grades},noop));
  function toggle(text,k){
    const label=el("label",text,"chip"),c=el("input");
    c.type="checkbox";c.checked=config[k];c.onchange=()=>{config[k]=c.checked;};
    label.prepend(c);return label;
  }
  const credits=field("片尾署名",config,"credits",{},noop);
  credits.querySelector("input").maxLength=80;
  fields.append(row(toggle("片头片尾","titles"),toggle("烧录字幕","subtitles")),credits);
  if(cloudMode){cloudPost(config);return;}
  const pending=versions.find(v=>v.status==="running");
  const submit=button(pending?"正在导出…":"一键导出剪辑版",async()=>{
    submit.disabled=true;
    try{
      const {id:version}=await api("jobs/"+id+"/edits",{...config});
      if(job===id){
        info.edits=[{id:version,status:"running",settings:{...config}},...versions];
        if(tab==="post")editor();
      }
    }catch(e){message(e.message);submit.disabled=false;}
  },!!pending);
  submit.className="accent";
  fields.append(submit,el("small","沿用已选镜头和混音，原片不变。字幕取自对白时间线。"));
  for(const v of versions){
    const box=el("div",undefined,"group"),root=base+"jobs/"+id+"/edits/"+v.id;
    box.append(el("b",grades[v.settings.grade]+" · "+paces[v.settings.pace]+" · "+v.id.slice(0,6)));
    if(v.status==="complete"){
      const link=(file,text)=>{const a=el("a",text);a.href=root+"/"+file+"?download=true";a.download=file;return a;};
      const controls=row(button("播放 "+(v.frames/24).toFixed(2)+" s",()=>play(root+"/film.mp4")),link("film.mp4","下载 MP4"));
      if(v.lines.length)controls.append(link("dialogue.srt","字幕 SRT"));
      box.append(controls);
      const list=el("details");list.append(el("summary","剪辑表 · "+v.shots.length+" 镜"));
      for(const s of v.shots)list.append(el("small",pad(s.shot)+"　"+(s.start/24).toFixed(2)+" s · "+s.take+" · "+(s.score??"—")+" 分 · "+s.zoom+"×"));
      box.append(list);
    }else box.append(el("small",v.status==="running"?"正在合成并检查音画…":v.error||"导出失败"));
    fields.append(box);
  }
  if(pending){
    const check=async()=>{
      if(!submit.isConnected||job!==id)return;
      try{
        const result=await api("jobs/"+id+"/edits/"+pending.id);
        if(!submit.isConnected||job!==id)return;
        if(result.status==="running"){setTimeout(check,1600);return;}
        Object.assign(pending,result);editor();
      }catch(e){if(submit.isConnected){message(e.message);setTimeout(check,5000);}}
    };
    setTimeout(check,1600);
  }
}
function editor(){
  for(const a of fields.querySelectorAll("audio")){a.pause();if(a.src)URL.revokeObjectURL(a.src);}
  fields.replaceChildren();
  document.querySelectorAll("[data-tab]").forEach(n=>n.classList.toggle("active",n.dataset.tab===tab));
  const s=shots()[selected], actors=script().actors, scenes=script().scenes;
  if(tab==="post"){postEditor();return;}
  if(tab==="sound"){soundEditor(s);return;}
  if(tab==="shot"){
    const choices=Object.fromEntries(Object.entries(scenes).map(([k,v])=>[k,v.title]));
    const cast=row();
    for(const name of Object.keys(actors)){
      const n=el("label",name,"chip"),c=el("input");c.type="checkbox";c.checked=s.cast.includes(name);c.disabled=!c.checked&&s.cast.length>=8;
      c.onchange=()=>{s.cast=c.checked?[...s.cast,name]:s.cast.filter(x=>x!==name);if(!c.checked&&s.dialogue)s.dialogue=s.dialogue.filter(l=>l.actor!==name);edit();editor();};
      n.prepend(c);cast.append(n);
    }
    function move(by){shots().splice(selected,1);shots().splice(selected+by,0,s);selected+=by;edit();render();}
    fields.append(field("场景",s,"scene",{items:choices}),field("画面与动作",s,"action",{rows:3}),
      el("small","出镜演员"),cast, row(field("焦距（mm）",s,"lens_mm",{min:8,max:300}),field("衔接",s,"transition",{items:cloudMode&&s.transition==="cut"?{cut:"独立切入"}:{cut:"独立切入",continue:"接上一镜",return:"接回本场"}},()=>{if(s.transition!=="cut")s.use_board=false;edit();})),
      field("运镜",s,"movement"),field("光线",s,"lighting"),field("结尾画面",s,"outcome",{rows:2}),
      row(button("上移",()=>move(-1),!selected),button("下移",()=>move(1),selected===shots().length-1),
        button("删除镜头",()=>{shots().splice(selected,1);selected=Math.min(selected,shots().length-1);edit();render();},shots().length===1)));
  }else if(tab==="cast"){
    for(const [name,a] of Object.entries(actors)){
      const g=el("div",undefined,"group");
      g.append(row(el("b",name),button("移除",()=>{removeRef("portraits",name);removeRef("costumes",name);delete actors[name];if(draft.sound)delete draft.sound.voices[name];if(draft.sound?.profiles)delete draft.sound.profiles[name];for(const b of shots()){b.cast=b.cast.filter(x=>x!==name);if(b.dialogue)b.dialogue=b.dialogue.filter(l=>l.actor!==name);}edit();editor();})),
        field("角色外观",a,"appearance",{rows:3}),field("服装",a,"costume",{rows:2}),reference("portraits",name,"固定演员图"),reference("costumes",name,"服装参考图"));
      fields.append(g);
    }
    fields.append(button("＋ 添加演员",()=>{
      const a={name:"",appearance:"",costume:""};
      modal("添加演员",[field("姓名",a,"name",{},noop),field("外观",a,"appearance",{rows:3},noop),
        field("服装",a,"costume",{},noop)],"添加到当前镜头",()=>{
        const name=a.name.trim();if(!name||name in actors)throw Error("请使用未重复的姓名");
        actors[name]={appearance:a.appearance,costume:a.costume};s.cast.push(name);edit();editor();
      });
    },Object.keys(actors).length>=16||s.cast.length>=8));
  }else{
    for(const [id,scene] of Object.entries(scenes)){
      const g=el("div",undefined,"group");
      g.append(field("场景名称",scene,"title"),field("环境设定",scene,"setting",{rows:3}),
        reference("scenes",id,"场景参考图"),button("移除场景",()=>{removeRef("scenes",id);delete scenes[id];edit();editor();},shots().some(x=>x.scene===id)));
      fields.append(g);
    }
    fields.append(button("＋ 新场景",()=>{
      const id="s"+Date.now();scenes[id]={title:"新场景",setting:"自然光，日间"};s.scene=id;s.transition="cut";edit();editor();fields.scrollTop=fields.scrollHeight;
    },Object.keys(scenes).length>=32));
  }
}
const noop=()=>{};
function modal(title,nodes,ok,submit){
  dialog.querySelector("h2").textContent=title;$("#dialogBody").replaceChildren(...nodes);
  $("#submit").hidden=!ok;$("#submit").textContent=ok||"";$("#error").textContent="";
  $("#modal").onsubmit=async e=>{
    e.preventDefault();if(busy)return;busy=true;$("#submit").disabled=true;$("#submit").textContent="处理中…";$("#error").textContent="";
    try{await submit();dialog.close();}catch(err){$("#error").textContent=err.message;}
    finally{busy=false;$("#submit").disabled=false;$("#submit").textContent=ok;}
  };
  dialog.showModal();
}
dialog.oncancel=e=>{if(busy)e.preventDefault();};$("#close").onclick=()=>{if(!busy)dialog.close();};
function message(text){modal("提示",[el("div",text)]);}
function download(data,suffix){
  const link=el("a");link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  link.download=script().title+suffix+".json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
async function poll(id){
  if(job!==id)return;
  try{
    const result=await api("jobs/"+id);if(job!==id)return;
    if(result.automatic && result.draft && JSON.stringify(draft)!==JSON.stringify(result.draft)){
      draft=result.draft;selected=Math.min(selected,shots().length-1);
      const entry=historyList.find(h=>h.id===id);
      if(entry){entry.title=script().title;localStorage.setItem(key+"-history",JSON.stringify(historyList.slice(0,40)));}
      persist();render();
    }
    const wasActive=active();info=result;
    if(wasActive&&result.status==="complete"&&result.director_edit)tab="post";
    list();update();if(!active()&&(tab==="post"||(wasActive&&tab==="sound")))editor();
    if(active())timer=setTimeout(()=>poll(id),1400);
  }catch(err){if(job===id){$("#status").textContent=err.message;$("#settings").disabled=false;if(active())timer=setTimeout(()=>poll(id),5000);}}
}
async function start(path,payload){
  const result=await api(path,payload);
  detach();job=result.id;info={status:"queued",shots:[]};
  historyList.unshift({id:job,title:payload.idea?.slice(0,24)||script().title,time:new Date().toLocaleString()});
  localStorage.setItem(key+"-history",JSON.stringify(historyList.slice(0,40)));
  persist();render();poll(job);
}
function revise(take){
  const affected=new Set([selected]);
  const references=new Map();
  shots().forEach((s,i)=>{
    const parent=s.transition==="continue"?i-1:s.transition==="return"?shots().slice(0,i).map(t=>t.scene).lastIndexOf(s.scene):-1;
    if(affected.has(parent)||s.cast.some(name=>affected.has(references.get(name))))affected.add(i);
    if(draft.vision&&s.cast.length===1&&!draft.references?.portraits?.[s.cast[0]]&&!references.has(s.cast[0]))references.set(s.cast[0],i);
  });
  if(take)affected.delete(selected);
  const nums=[...affected].map(i=>pad(i+1)).join("、");
  modal(take?"换用候选 "+pad(take):"重拍第 "+pad(selected+1)+" 镜",[
    el("div",nums?"将重新拍摄 "+nums+"，最多生成 "+affected.size*(draft.takes+draft.retakes)+" 段。":"将复用已有片段重新剪辑。"),
    el("small","保留旧版本，可从制作记录重新打开。")],"制作新版本",()=>start("jobs/"+job+"/revise",{shot:selected+1,take}));
}
$("#finish").onclick=()=>modal("恢复审片与合成",[
  el("div","复用已选镜头和现有片段，生成新版本。不会提交新的视频生成请求。")],
  "继续",()=>start("jobs/"+job+"/finish",{}));
$("#redo").onclick=()=>revise(null);
function production(automatic,review=false){
  const d=automatic?{idea:script().logline,shots:shots().length,writer:"cpu",provider:"mock",
    duration:5,takes:1,retakes:0,vision:false,boards:true,link_solo:false,min_identity:null}:structuredClone(draft);
  if(review){d.vision=true;d.takes=1;d.retakes=0;}
  const desc=el("small"),nodes=[];
  const finish={...postDefaults,music:"warm",enabled:"yes"};
  const note=()=>{if(review){desc.textContent="仅用已入选片段进行本地视觉审片和合成，原版保留，不会生成新视频。";return;}desc.textContent=(d.provider==="mock"?"模拟制作仅生成测试图案。":"将调用配置的 FastH3 服务。")+
    "最多生成 "+(automatic?d.shots:shots().length)*(d.takes+d.retakes)+" 段。";};
  function flag(label,k){
    const n=el("label",label,"chip"),c=el("input");c.type="checkbox";c.checked=!!d[k];
    c.onchange=()=>{d[k]=c.checked;sync();};n.prepend(c);return n;
  }
  const vision=flag("本地视觉审片 · 18084","vision");
  const strict=el("label","严格检查单人镜头","chip"),check=el("input");
  check.type="checkbox";check.checked=d.min_identity!=null;strict.prepend(check);
  const threshold=field("角色一致性最低分",{score:d.min_identity??75},"score",{min:0,max:100},noop);
  const limits=[];
  if(!automatic&&d.references){
    for(const [kind,k,label] of [["costumes","min_costume","服装"],["scenes","min_setting","场景"]]){
      if(!Object.keys(d.references[kind]).length)continue;
      const opt={value:d.references[k]??75},input=field(label+"最低分",opt,"value",{min:0,max:100},noop);
      const toggle=el("label","严格检查"+label,"chip"),c=el("input");c.type="checkbox";c.checked=d.references[k]!=null;
      toggle.prepend(c);c.onchange=sync;limits.push({k,c,input,opt,toggle});
    }
  }
  function sync(){
    for(const {c,input} of limits){
      c.disabled=!d.vision;input.hidden=!d.vision||!c.checked;input.querySelector("input").disabled=input.hidden;
    }
    check.disabled=!d.vision;if(!d.vision)check.checked=false;
    threshold.hidden=!check.checked;threshold.querySelector("input").disabled=!check.checked;
    note();
  }
  check.onchange=sync;sync();
  if(automatic)nodes.push(field("故事创意",d,"idea",{rows:3},noop),
    row(field("镜头数量",d,"shots",{max:32},note),field("编剧服务",d,"writer",{items:{cpu:"CPU · 18085",local:"本地 · 18084"}},noop)),
    flag("绘制预览草图 · 18085","boards"),
    flag("同场景连续单人镜头使用前镜末帧","link_solo"),
    field("最终导出",finish,"enabled",{items:{yes:"原片与导演剪辑版",no:"只输出原片"}},noop),
    field("全片配乐",finish,"music",{items:musicStyles},noop),
    row(field("节奏",finish,"pace",{items:paces},noop),field("调色",finish,"grade",{items:grades},noop)),
    el("small","编剧完成后替换当前草稿，自动审片、混音并导出。草图只供预览。"));
  if(!review)nodes.push(field("生成服务",d,"provider",{items:{mock:"模拟制作",omni:"FastH3"}},note),
    field("每镜秒数",d,"duration",{min:5,max:14},note),
    row(field("首轮候选数",d,"takes",{max:8},note),field("最多重拍次数",d,"retakes",{min:0,max:4},note)));
  nodes.push(review?strict:row(vision,strict),threshold,...limits.flatMap(l=>[l.toggle,l.input]),desc);
  if(!automatic&&d.references&&["portraits","costumes","scenes"].some(k=>Object.keys(d.references[k]).length)){
    nodes.push(el("small","固定参考仅在启用视觉审片时参与评分。严格检查会淘汰低于门槛或无法辨认的候选。"));
  }
  modal(review?"复审原片":automatic?"一键成片":"制作影片",nodes,review?"开始复审":"开始制作",async()=>{
    for(const {k,c,opt} of limits)d.references[k]=d.vision&&c.checked?opt.value:null;
    d.min_identity=check.checked?Number(threshold.querySelector("input").value):null;
    if(automatic){
      const {enabled,music,...options}=finish;
      d.sound={music};
      d.finishing=enabled==="yes"?options:null;
    }
    await start(review?"jobs/"+(job||reviewSource)+"/review":automatic?"auto":"jobs",d);
    if(!automatic){draft=d;persist();render();}
  });
}
$("#settings").onclick=()=>production(false);
$("#review").onclick=()=>production(false,true);
$("#autoFilm").onclick=()=>production(true);
function attachBoard(shot,board){
  shot.board=board;shot.use_board=false;stop();edit();
}
$("#anchor").onchange=e=>{shots()[selected].use_board=e.target.checked;stop();edit();};
$("#removeBoard").onclick=()=>attachBoard(shots()[selected],null);
$("#importBoard").onclick=()=>$("#boardFile").click();
async function uploadImage(file){
  if(cloudMode)return cloudImage(file);
  const r=await fetch(base+"boards",{method:"POST",body:file});
  const result=await r.json();if(!r.ok)throw Error(result.detail);
  return result.board;
}
$("#boardFile").onchange=async e=>{
  const file=e.target.files[0],shot=shots()[selected];if(!file)return;
  e.target.value="";
  modal("导入分镜图",[el("div",file.name),el("small","将保存在本机，可用于独立切入镜头的首帧。")],"导入",async()=>{
    attachBoard(shot,await uploadImage(file));
  });
};
$("#compose").onclick=()=>{
  const opt={scope:"one"};
  const progress=el("small","使用本机 18085 模型绘制构图草图。替换图片后需重新勾选首帧。");
  let cancelled=false;
  const cancel=button("本镜完成后停止",()=>{cancelled=true;cancel.disabled=true;});
  cancel.hidden=true;
  modal("生成构图",[field("范围",opt,"scope",{items:{one:"当前镜头",missing:"所有没有自定义图片的镜头"}},noop),progress,cancel],"生成",async()=>{
    cancelled=false;cancel.disabled=false;cancel.hidden=opt.scope==="one";
    const choice=$("#dialogBody select");choice.disabled=true;
    try{
    for(const [i,shot] of shots().entries()){
      if(opt.scope==="one"?i!==selected:!!shot.board)continue;
      progress.textContent="正在绘制第 "+(i+1)+" 镜…";
      const result=await api("boards/generate/"+(i+1),draft);
      attachBoard(shot,result.board);
      if(cancelled)break;
    }
    }finally{cancel.hidden=true;choice.disabled=false;}
  });
};
$("#write").onclick=()=>{
  const d={idea:script().logline,writer:"cpu",shots:shots().length};
  modal("AI 编剧",[field("故事创意",d,"idea",{rows:5},noop),field("镜头数量",d,"shots",{max:32},noop),
    field("编剧服务",d,"writer",{items:{cpu:"工作站 CPU · 18085",local:"本地模型 · 18084"}},noop),
    el("small","生成成功后替换当前草稿。需要保留原稿时，请先保存草稿。")],"生成分镜",async()=>{
      const next=await api("write",d);detach();draft.script=next;delete draft.references;delete draft.sound;selected=0;tab="shot";persist();render();
    });
};
async function openJob(id){
  const result=await api("jobs/"+id);
  detach();job=id;info=result;draft=result.draft||draft;selected=0;tab="shot";
  persist();render();if(active())poll(id);
}
$("#history").onclick=()=>{
  const nodes=historyList.map(item=>button(item.title+" · "+item.time,async()=>{
    try{await openJob(item.id);dialog.close();}
    catch(e){$("#error").textContent=e.message;}
  }));
  modal("制作记录",nodes.length?nodes:[el("small","此浏览器尚无制作记录。")]);
};
$("#title").oninput=e=>{script().title=e.target.value;edit();};
$("#add").onclick=()=>{
  shots().splice(selected+1,0,{...structuredClone(shots()[selected]),cast:[...shots()[selected].cast],board:null,use_board:false,dialogue:[],action:"新镜头",outcome:"描述结尾画面",transition:"cut"});
  selected++;tab="shot";edit();render();$("#shots").children[selected].scrollIntoView({block:"nearest"});
};
$("#save").onclick=()=>download(draft,".draft");
$("#open").onclick=()=>$("#file").click();
$("#file").onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{const raw=JSON.parse(await f.text());const d=cloudMode?cloudDraft(raw):await api("draft",raw);detach();draft=d;selected=0;tab="shot";persist();render();}
  catch(err){message("请打开工作室保存的草稿。"+err.message);}finally{e.target.value="";}
};
$("#project").onclick=async()=>{try{download(await api("project",draft),".project");}catch(e){message(e.message);}};
$("#prev").onclick=()=>showShot(selected-1);
$("#next").onclick=()=>showShot(selected+1);
$("#watch").onclick=()=>play(base+"jobs/"+job+"/master");
document.querySelectorAll("[data-tab]").forEach(n=>n.onclick=()=>{tab=n.dataset.tab;editor();});
async function init(){
  demo=cloudMode?cloudDemo:await (await fetch("/studio/demo.json")).json();
  const stored=JSON.parse(localStorage.getItem(key)||"null");
  draft=stored?.draft||{script:structuredClone(demo),duration:5,takes:1,retakes:0,provider:"mock",vision:false};
  dubSource=stored?.dubSource||null;reviewSource=stored?.reviewSource||null;selected=stored?.selected||0;job=stored?.job;render();if(job)poll(job);
  if(cloudMode)return;
  localProfiles=await api("voices").catch(()=>[]);
  if(tab==="sound")editor();
  const linked=new URLSearchParams(location.search).get("job");
  if(linked && /^[a-f0-9]{32}$/.test(linked) && linked!==job){
    const result=await api("jobs/"+linked);
    modal("打开制作记录",[el("div",result.draft?.script.title||result.stage||"制作任务"),
      el("small","打开后将替换当前本机草稿。")],"打开",async()=>{
        await openJob(linked);
        if(!historyList.some(h=>h.id===linked)){
          historyList.unshift({id:linked,title:script().title,time:new Date().toLocaleString()});
          localStorage.setItem(key+"-history",JSON.stringify(historyList.slice(0,40)));
        }
        history.replaceState(null,"","/studio");
      });
  }
}
if(!cloudMode)init().catch(e=>message(e.message));
