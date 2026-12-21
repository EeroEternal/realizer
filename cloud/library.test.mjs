import test from "node:test";
import assert from "node:assert/strict";
import {createHash,randomBytes,randomUUID} from "node:crypto";
import {library} from "./library.mjs";

function setup(){
  const store=new Map();
  const bucket={
    head:key=>store.get(key),
    get(key,{range}={}){
      const item=store.get(key);
      if(!item)return null;
      return {...item,body:range?item.data.slice(range.offset,range.offset+range.length):item.data,
        json:()=>JSON.parse(item.data.toString())};
    },
    async put(key,body,options={}){
      const old=store.get(key);
      if(options.onlyIf?.etagDoesNotMatch&&old)return null;
      if(options.onlyIf?.etagMatches&&old?.etag!==options.onlyIf.etagMatches)return null;
      const data=Buffer.from(await new Response(body).arrayBuffer());
      const item={key,etag:randomUUID(),size:data.length,data,uploaded:new Date(),...options};
      store.set(key,item);return item;
    },
    list({prefix}){return {objects:[...store.values()].filter(o=>o.key?.startsWith(prefix))};},
    delete:key=>store.delete(key)
  };
  const account=()=>{
    const key="rz_"+randomBytes(32).toString("base64url");
    store.set("access/"+createHash("sha256").update(key).digest("hex"),{active:true});
    return key;
  };
  const origin="https://realizer.cloud";
  const request=(path,key,method="GET",data,extra={})=>{
    const body=typeof data==="string"?data:JSON.stringify(data);
    return library(new Request(origin+(path.startsWith("/")?path:"/api/library/"+path),{
      method,body,headers:{Origin:origin,"X-Realizer-Library":key||"",
        "Content-Length":String(Buffer.byteLength(body||"")),"Content-Type":"application/json",...extra}
    }),bucket);
  };
  const snapshot={draft:{script:{title:"灯",actors:{},scenes:{room:{}},shots:[{}]}},
    clips:[],movie:null,boards:{},revision:null};
  return {request,account,snapshot};
}

test("private libraries isolate projects and reject stale device saves",async()=>{
  const {request,account,snapshot}=setup(),first=account(),second=account();
  const path="projects/"+randomUUID();
  assert.equal((await request("projects")).status,401);
  assert.equal((await request(path,first,"PUT",snapshot,{Origin:"https://example.com"})).status,403);
  const saved=await (await request(path,first,"PUT",snapshot)).json();
  assert.ok(saved.revision);
  assert.equal((await request(path,second)).status,404);
  assert.equal((await (await request("projects",second)).json()).items.length,0);
  assert.equal((await request(path,first,"PUT",snapshot)).status,409);
  const edit={...snapshot,...saved};
  assert.equal((await request(path,first,"PUT",{...edit,apiKey:"not-a-key"})).status,400);
  assert.equal((await request(path,first,"PUT",edit)).status,200);
  assert.equal((await request(path,first,"PUT",edit)).status,409);
});

test("sharing exposes a single movie and supports range playback, rotation and revocation",async()=>{
  const {request,account,snapshot}=setup(),first=account(),second=account();
  const movie=randomUUID(),media="media/"+movie,path="projects/"+randomUUID();
  assert.equal((await request(media,first,"PUT","0123456789",{"Content-Type":"video/mp4"})).status,200);
  assert.equal((await request(media,second)).status,404);
  await request(path,first,"PUT",{...snapshot,movie});
  const share=path+"/share";
  assert.equal((await request(share,second,"POST")).status,404);
  const link=async()=>"/s/"+(await (await request(share,first,"POST")).json()).link.token;
  const url=await link();
  const r=await request(url,null,"GET",undefined,{Range:"bytes=1-4"});
  assert.equal(r.status,206);
  assert.equal(r.headers.get("Content-Range"),"bytes 1-4/10");
  assert.equal(await r.text(),"1234");
  assert.equal((await request(url,null,"GET",undefined,{Range:"bytes=100-"})).status,416);
  const next=await link();
  assert.equal((await request(url)).status,404);
  assert.equal((await request(next)).status,200);
  await request(share,first,"DELETE");
  assert.equal((await request(next)).status,404);
});
