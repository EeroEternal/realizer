import test from "node:test";
import assert from "node:assert/strict";
import {handle,payload} from "./worker.mjs";

const origin="https://realizer.cloud";
const config={model:"MiniMax-H3",duration:5,resolution:"768P",ratio:"16:9",region:"global",prompt:"A watchmaker"};
function request(path,data,override={}){
  const body=JSON.stringify(data);
  return new Request(origin+"/api/h3/"+path,{method:"POST",body,headers:{
    Origin:origin,"Content-Type":"application/json","Content-Length":String(Buffer.byteLength(body)),
    Authorization:"Bearer demo-key-only",...override
  }});
}
test("only forwards the selected model and input to MiniMax",async()=>{
  const response=await handle(request("create",{...config,apiKey:"ignored",url:"https://example.com"}),async(url,opts)=>{
    assert.equal(url,"https://api.minimax.io/v2/video_generation");
    assert.equal(opts.headers.Authorization,"Bearer demo-key-only");
    assert.equal(opts.redirect,"error");
    assert.deepEqual(JSON.parse(opts.body),payload(config));
    return Response.json({task_id:"abc123",extra:"private"});
  });
  assert.deepEqual(await response.json(),{id:"abc123"});
  assert.equal(response.headers.get("Cache-Control"),"no-store");
});
test("China endpoint and a user-supplied first frame",async()=>{
  const data={...config,region:"cn",image:"data:image/png;base64,iVBORw=="};
  const response=await handle(request("create",data),async(url,opts)=>{
    assert.equal(url,"https://api.minimax.cn/v2/video_generation");
    assert.equal(JSON.parse(opts.body).ratio,"adaptive");
    assert.equal(JSON.parse(opts.body).content[1].role,"first_frame");
    return Response.json({task_id:"id"});
  });
  assert.equal(response.status,200);
});
test("validates requests without sending to a provider",async()=>{
  let sent=0;
  for(const input of [request("query",{region:"cn",id:"../foo"}),request("create",config,{Origin:"https://example.com"}),
    request("create",config,{Authorization:""}),request("create",{...config,duration:50}),
    request("create",{...config,image:"https://example.com/asset"}),request("create",{...config,region:"unknown"})]){
    const response=await handle(input,async()=>sent++);
    assert.ok(response.status>=400);
  }
  assert.equal(sent,0);
});
test("query supports both H3 task response formats",async()=>{
  const task={status:"succeeded",content:{url:"https://example.com/movie.mp4"}};
  for(const data of [task,{task}]){
    const response=await handle(request("query",{region:"global",id:"abc-123"}),async(url,opts)=>{
      assert.equal(opts.method,"GET");
      assert.equal(url,"https://api.minimax.io/v2/query/video_generation/abc-123");
      return Response.json(data);
    });
    assert.deepEqual(await response.json(),{status:"succeeded",url:task.content.url});
  }
});
test("does not retry a billed create or echo provider details",async()=>{
  let count=0;
  const response=await handle(request("create",config),async()=>{count++;throw Error("demo-key-only");});
  assert.equal(count,1);
  assert.equal(response.status,502);
  assert.doesNotMatch(await response.text(),/demo-key-only/);
});

test("director writer returns only editable screenplay fields",async()=>{
  const script={title:"归来",logline:"雨停了",actors:[{name:"小雨",appearance:"短发",costume:"白衣"}],
    scenes:[{title:"小巷",setting:"雨后"}],shots:[{scene:1,action:"打开伞",outcome:"微笑",lighting:"黄昏",
    movement:"固定",cast:["小雨"],lens_mm:50,speaker:"小雨",line:"回家了。",board:"untrusted"}]};
  const req={region:"global",idea:"回家",shots:1,duration:5};
  const send=async(url,opts)=>{
    assert.equal(url,"https://api.minimax.io/v1/chat/completions");
    assert.equal(JSON.parse(opts.body).model,"MiniMax-M3.1-Flash");
    return Response.json({choices:[{message:{content:JSON.stringify(script)}}]});
  };
  const result=await (await handle(request("write",req),send)).json();
  assert.equal(result.script.shots[0].dialogue[0].actor,"小雨");
  assert.equal(result.script.shots[0].board,undefined);
  script.shots[0].cast=["other"];
  assert.equal((await handle(request("write",req),send)).status,502);
  assert.equal((await handle(request("write",{...req,shots:40}),send)).status,400);
});

test("asset is resolved from the completed task, without forwarding credentials",async()=>{
  const data={region:"cn",id:"job-1",url:"https://example.com/file"};
  let calls=0;
  const send=async(url,opts)=>{
    calls++;
    if(calls===1){
      assert.equal(url,"https://api.minimax.cn/v2/query/video_generation/job-1");
      return Response.json({status:"succeeded",content:{url:"https://cdn.minimaxi.com/video.mp4"}});
    }
    assert.equal(url,"https://cdn.minimaxi.com/video.mp4");
    assert.equal(opts.headers,undefined);
    assert.equal(opts.redirect,"error");
    return new Response("mp4",{headers:{"content-type":"video/mp4"}});
  };
  assert.equal(await (await handle(request("asset",data),send)).text(),"mp4");
  assert.equal(calls,2);
  const unlisted=await handle(request("asset",data),async()=>Response.json({
    status:"succeeded",content:{url:"https://example.com/file"}}));
  assert.equal(unlisted.status,422);
});

test("camera directions compile into text, references use H3 roles in stable order",()=>{
  const actor="data:image/png;base64,AAAA", location="data:image/jpeg;base64,BBBB";
  const shot=payload({...config,actor,location,movement:"track",lens_mm:35});
  assert.equal(shot.ratio,"16:9");
  assert.match(shot.content[0].text,/侧向平行跟拍.*\n35mm.*\n参考图1用于人物.*\n参考图2用于场景/);
  assert.deepEqual(shot.content.slice(1).map(x=>[x.role,x.image_url.url]),
    [["reference_image",actor],["reference_image",location]]);
  assert.match(payload({...config,location}).content[0].text,/参考图1用于场景/);
  for(const extra of [{actor,image:actor},{location,last_image:actor},{actor:"https://invalid"},
    {movement:"invalid"},{lens_mm:0},{prompt:"a".repeat(7000),movement:"push"}])
    assert.equal(payload({...config,...extra}),null);
});
test("frame constraints retain adaptive aspect and do not alter the base prompt",()=>{
  const image="data:image/png;base64,AAAA";
  const shot=payload({...config,image,last_image:image});
  assert.equal(shot.ratio,"adaptive");
  assert.equal(shot.content[0].text,config.prompt);
  assert.deepEqual(shot.content.slice(1).map(x=>x.role),["first_frame","last_frame"]);
});

test("profile images follow the primary actor and precede the scene",()=>{
  const actor="data:image/png;base64,AAAA", angle="data:image/jpeg;base64,BBBB";
  const shot=payload({...config,actor,angles:[angle,angle],identity:"短发",location:actor});
  assert.equal(shot.content.length,5);
  assert.match(shot.content[0].text,/参考图4用于场景.*\n人物设定：短发/);
  assert.deepEqual(shot.content.slice(1).map(c=>c.image_url.url),[actor,angle,angle,actor]);
  for(const extra of [{angles:[angle]},{actor,angles:[angle,angle,angle]},
    {actor,angles:[null]},{actor,angles:[angle],image:actor},{identity:"x"}])
    assert.equal(payload({...config,...extra}),null);
});

test("review accepts only inline sheets and cannot submit or reshoot video", async()=>{
  const sheet="data:image/jpeg;base64,AAAA";
  const resp=await handle(request("review",{region:"global",sheet}),async(url,opts)=>{
    assert.equal(url,"https://api.minimax.io/v1/chat/completions");
    assert.deepEqual(JSON.parse(opts.body).messages[1].content[1].image_url,{url:sheet});
    return Response.json({choices:[{message:{content:"<think>hidden</think>画面清楚"}}]});
  });
  assert.deepEqual(await resp.json(),{review:"画面清楚"});
  const blocked=await handle(request("review",{region:"global",sheet:"https://example.com"}),()=>assert.fail());
  assert.equal(blocked.status,400);
});

const p2Env = {
  P2_ORIGIN_URL: "https://origin.example.test",
  P2_ORIGIN_SECRET: "origin-secret-123",
  ACCESS_KEY: "simple-access-key",
  GEMINI_API_KEY: "gemini-secret-xyz",
  GEMINI_MODEL: "gemini-4-neon",
};

function p2Request(path, data, override = {}) {
  const body = JSON.stringify(data);
  return new Request(origin + "/api/h3/" + path, {
    method: "POST",
    body,
    headers: {
      Origin: origin,
      "Content-Type": "application/json",
      "Content-Length": String(Buffer.byteLength(body)),
      "X-Realizer-Key": "simple-access-key",
      ...override,
    },
  });
}

test("p2 mode health reports FastH3-P2 and gemini-4-neon without MiniMax key", async () => {
  const resp = await handle(new Request(origin + "/api/health"), async () => assert.fail(), p2Env);
  assert.equal(resp.status, 200);
  assert.deepEqual(await resp.json(), {
    service: "Realizer",
    provider: "FastH3-P2",
    llm: "gemini-4-neon",
    mode: "p2",
    access_key_required: true,
    gemini_configured: true,
  });
});

test("p2 mode enforces simple access key and routes video create/query/media to p2 origin", async () => {
  const denied = await handle(
    p2Request("create", { prompt: "Rainy alley", duration: 5 }, { "X-Realizer-Key": "wrong" }),
    async () => assert.fail(),
    p2Env,
  );
  assert.equal(denied.status, 401);

  const tid = "p2_" + "a".repeat(32);
  const created = await handle(
    p2Request("create", { prompt: "Rainy alley", duration: 5, resolution: "768P", ratio: "16:9" }),
    async (url, opts) => {
      assert.equal(url, "https://origin.example.test/v2/video_generation");
      assert.equal(opts.headers["X-Origin-Token"], "origin-secret-123");
      const sent = JSON.parse(opts.body);
      assert.equal(sent.content[0].text, "Rainy alley");
      return Response.json({ task_id: tid, status: "queued" });
    },
    p2Env,
  );
  assert.equal(created.status, 200);
  assert.deepEqual(await created.json(), { id: tid });

  const queried = await handle(
    p2Request("query", { id: tid }),
    async (url, opts) => {
      assert.equal(url, `https://origin.example.test/v2/query/video_generation/${tid}`);
      assert.equal(opts.headers["X-Origin-Token"], "origin-secret-123");
      return Response.json({ status: "succeeded", content: { url: `/api/p2/media/${tid}.mp4` } });
    },
    p2Env,
  );
  assert.deepEqual(await queried.json(), {
    status: "succeeded",
    url: `${origin}/api/p2/media/${tid}.mp4`,
  });

  const media = await handle(
    new Request(`${origin}/api/p2/media/${tid}.mp4`, { headers: { Range: "bytes=0-10" } }),
    async (url, opts) => {
      assert.equal(url, `https://origin.example.test/media/${tid}.mp4`);
      assert.equal(opts.headers["X-Origin-Token"], "origin-secret-123");
      assert.equal(opts.headers.Range, "bytes=0-10");
      return new Response("0123456789a", {
        status: 206,
        headers: { "Content-Range": "bytes 0-10/100", "Content-Length": "11" },
      });
    },
    p2Env,
  );
  assert.equal(media.status, 206);
  assert.equal(media.headers.get("Content-Range"), "bytes 0-10/100");
  assert.equal(await media.text(), "0123456789a");
});

test("p2 mode routes screenplay write and visual review to Gemini 4 Neon", async () => {
  const script = {
    title: "雨夜",
    logline: "重逢",
    actors: [{ name: "阿明", appearance: "短发青年", costume: "深蓝雨衣" }],
    scenes: [{ title: "车站", setting: "雨夜站台" }],
    shots: [{
      scene: 1,
      action: "抬头望向进站列车",
      outcome: "收起雨伞微笑",
      lighting: "冷蓝霓虹",
      movement: "缓慢推进",
      cast: ["阿明"],
      lens_mm: 50,
      speaker: "阿明",
      line: "终于到了。",
    }],
  };
  const writeResp = await handle(
    p2Request("write", { idea: "雨夜车站重逢", shots: 1, duration: 5 }),
    async (url, opts) => {
      assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent");
      assert.equal(opts.headers["x-goog-api-key"], "gemini-secret-xyz");
      return Response.json({
        candidates: [{
          content: {
            parts: [
              { thought: true, text: "thinking..." },
              { text: JSON.stringify(script) },
            ],
          },
        }],
      });
    },
    p2Env,
  );
  assert.equal(writeResp.status, 200);
  const parsed = await writeResp.json();
  assert.equal(parsed.script.title, "雨夜");
  assert.equal(parsed.script.shots[0].dialogue[0].actor, "阿明");

  const sheet = "data:image/jpeg;base64,AAAA";
  const revResp = await handle(
    p2Request("review", { sheet }),
    async (url, opts) => {
      assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent");
      assert.equal(opts.headers["x-goog-api-key"], "gemini-secret-xyz");
      const sent = JSON.parse(opts.body);
      assert.equal(sent.contents[0].parts[1].inlineData.data, "AAAA");
      return Response.json({
        candidates: [{ content: { parts: [{ text: "第2格构图略偏左，建议补拍。" }] } }],
      });
    },
    p2Env,
  );
  assert.equal(revResp.status, 200);
  assert.deepEqual(await revResp.json(), { review: "第2格构图略偏左，建议补拍。" });

  const sampleResp = await handle(
    p2Request("sample", { kind: "portrait" }),
    async (url, opts) => {
      assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent");
      assert.equal(opts.headers["x-goog-api-key"], "gemini-secret-xyz");
      return Response.json({
        candidates: [{
          content: {
            parts: [{
              text: JSON.stringify({
                title: "灯塔黄昏",
                prompt: "海边木屋窗前，女孩拆开泛黄信纸，轻声说：“好久不见。”柔和落日照亮侧脸。",
                duration: 5,
                ratio: "16:9",
                movement: "locked",
                lens: 85,
              }),
            }],
          },
        }],
      });
    },
    p2Env,
  );
  assert.equal(sampleResp.status, 200);
  const sampleBody = await sampleResp.json();
  assert.equal(sampleBody.sample.title, "灯塔黄昏");
  assert.equal(sampleBody.sample.ratio, "9:16");
  assert.equal(sampleBody.sample.lens, "85");
});

import {galleryItem} from "./worker.mjs";
test("regional gallery playback always preserves the original for download",()=>{
  const prefix="https://media.example/showcase";
  const v={file:"clip.mp4",title:"Example"};
  const entry={play:"mobile.mp4",thumb:"small.webp",seconds:72};
  const cn=galleryItem(v,prefix,"CN",entry);
  const eu=galleryItem(v,prefix,"DE",entry);
  assert.equal(cn.playback,prefix+"/mobile.mp4");
  assert.equal(eu.playback,"/api/showcase/media/mobile.mp4");
  assert.equal(eu.alternate,cn.playback);
  assert.equal(cn.alternate,eu.playback);
  assert.equal(cn.url,prefix+"/clip.mp4");
  assert.equal(eu.url,cn.url);
  assert.equal(eu.thumbnail,"/thumbs/small.webp");
  assert.equal(galleryItem(v,prefix,"CN",{...entry,smallOriginal:true}).playback,cn.url);
  assert.equal(galleryItem(v,prefix,"CN").playback,undefined);
});
