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
