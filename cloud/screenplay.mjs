// Keep the text call independent of the separately confirmed video budget.
export function writerRequest({idea,shots,duration}){
  if(typeof idea!=="string"||!idea.trim()||idea.length>1800||
      !Number.isInteger(shots)||shots<1||shots>12||
      !Number.isInteger(duration)||duration<4||duration>15)return null;
  return {model:"MiniMax-M3.1-Flash",reasoning_effort:"low",max_tokens:6000,messages:[
    {role:"system",content:`你是原创短片导演。只输出一个 JSON 对象。按用户指定镜数写起承转合清楚的故事，每镜一个可拍摄动作，演员外貌、衣服和场景保持一致。用中文书写，禁止 Markdown、网址和文件路径。格式如下
{"title":"片名","logline":"梗概","actors":[{"name":"人物名","appearance":"年龄和外貌","costume":"服装"}],"scenes":[{"title":"场景名","setting":"地点细节"}],"shots":[{"scene":1,"cast":["人物名"],"action":"可见动作","lighting":"光线","lens_mm":50,"movement":"运镜","outcome":"结尾姿势与道具","speaker":"人物名","line":"短台词"}]}
scene 使用从 1 开始的场景编号。cast 使用已定义的姓名，可为空。speaker 和 line 无对白时填空字符串。对白不超过 12 字。景别有变化，焦距取 24、35、50 或 85。不要给出任何生成参数。`},
    {role:"user",content:JSON.stringify({idea:idea.trim(),shots,duration})}
  ]};
}

export function screenplay(answer,count){
  if(typeof answer!=="string")throw Error();
  const story=JSON.parse(answer.replace(/<think>[\s\S]*?<\/think>/gi,"").trim().replace(/^```(?:json)?/i,"").replace(/```$/,""));
  const text=(s,n=500)=>{
    if(typeof s!=="string"||!s.trim()||s.length>n)throw Error();
    return s.trim();
  };
  if(!Array.isArray(story.actors)||story.actors.length>12||!Array.isArray(story.scenes)||
    !story.scenes.length||story.scenes.length>count||!Array.isArray(story.shots)||story.shots.length!==count)throw Error();
  const actors=Object.create(null),scenes={};
  for(const a of story.actors){
    const name=text(a.name,48);
    if(Object.hasOwn(actors,name)||Object.hasOwn(Object.prototype,name))throw Error();
    actors[name]={appearance:text(a.appearance),costume:text(a.costume)};
  }
  story.scenes.forEach((s,i)=>{scenes["s"+(i+1)]={title:text(s.title,100),setting:text(s.setting)};});
  const shots=story.shots.map(s=>{
    const scene="s"+s.scene;
    if(!Number.isInteger(s.scene)||!Object.hasOwn(scenes,scene)||!Array.isArray(s.cast)||
      s.cast.length>8||!s.cast.every(a=>typeof a==="string"&&Object.hasOwn(actors,a))||
      !Number.isFinite(s.lens_mm)||s.lens_mm<8||s.lens_mm>300)throw Error();
    const dialogue=[];
    if(s.line){
      if(!s.cast.includes(s.speaker))throw Error();
      dialogue.push({actor:s.speaker,text:text(s.line,24),start:0.35,emotion:"natural",speed:1,align:false});
    }
    return {scene,cast:[...new Set(s.cast)],action:text(s.action),outcome:text(s.outcome),
      lighting:text(s.lighting),movement:text(s.movement),lens_mm:s.lens_mm,transition:"cut",dialogue};
  });
  return {title:text(story.title,100),logline:text(story.logline),actors,scenes,shots};
}
