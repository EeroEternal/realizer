import {library} from "./library.mjs";
import {writerRequest,screenplay} from "./screenplay.mjs";
// Per-request credentials. No shared API key, task store, or caller-selected upstream URLs.
const hosts = new Map([["global","https://api.minimax.io"],["cn","https://api.minimax.cn"]]);
const taskId = /^[A-Za-z0-9_-]{1,160}$/;
const reply = (body,status=200) => Response.json(body,{status,headers:{"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}});
const fail = (message,status=400)=>reply({detail:message},status);

export function payload(input){
  const {prompt,model,resolution,duration,ratio,image,last_image}=input;
  if(typeof prompt!=="string" || !prompt.trim() || prompt.length>7000 ||
    !["MiniMax-H3","MiniMax-H3-Highspeed"].includes(model) ||
    !["480P","768P"].includes(resolution) || !["16:9","9:16","1:1"].includes(ratio) ||
    !Number.isInteger(duration)|| duration<4||duration>15) return null;
  const content=[{type:"text",text:prompt.trim()}];
  const validImg = (v) => typeof v==="string" && v.length<=11200000 && /^data:image\/(jpeg|png);base64,[A-Za-z0-9+/]+=*$/.test(v);
  if(image!=null){
    if(!validImg(image))return null;
    content.push({type:"image_url",image_url:{url:image},role:"first_frame"});
  }
  if(last_image!=null){
    if(!validImg(last_image))return null;
    content.push({type:"image_url",image_url:{url:last_image},role:"last_frame"});
  }
  return {model,content,resolution,duration,ratio:(image||last_image)?"adaptive":ratio};
}

export async function handle(request,send=fetch){
  const url=new URL(request.url);
  if(url.pathname==="/api/health")return reply({service:"Realizer",provider:"MiniMax-H3",mode:"byok"});
  const create=url.pathname==="/api/h3/create";
  const write=url.pathname==="/api/h3/write",asset=url.pathname==="/api/h3/asset";
  if(!create && !write && !asset && url.pathname!=="/api/h3/query")return fail("Not found",404);
  if(request.method!=="POST")return fail("POST required",405);
  if(request.headers.get("Origin")!==url.origin)return fail("Invalid origin",403);
  const auth=request.headers.get("Authorization")||"";
  if(!/^Bearer [!-~]{8,4096}$/.test(auth))return fail("请输入 MiniMax API Key",401);
  if(!request.headers.get("Content-Type")?.startsWith("application/json"))return fail("JSON required",415);
  const size=Number(request.headers.get("Content-Length"));
  if(size<1||size>(create?22600000:write?12000:1024))return fail("请求大小无效",413);
  const data=await request.json().catch(()=>null);
  const host=hosts.get(data?.region);
  if(!host)return fail("请选择 API 区域");
  const body=create?payload(data):write?writerRequest(data):null;
  if((create||write)?!body:typeof data.id!=="string"||!taskId.test(data.id))return fail("请检查提示词、图片或任务编号");
  try{
    const endpoint=write?"/v1/chat/completions":create?"/v2/video_generation":"/v2/query/video_generation/"+data.id;
    const response=await send(host+endpoint,{
      method:body?"POST":"GET",redirect:"error",
      headers:{Authorization:auth,"Content-Type":"application/json"},
      body:body?JSON.stringify(body):undefined
    });
    const result=await response.json().catch(()=>null);
    if(!response.ok || result?.base_resp?.status_code){
      const code=Number(result?.base_resp?.status_code)||response.status;
      return fail("MiniMax 请求失败 ("+code+")，请核对密钥、区域、额度与 H3 权限。",502);
    }
    if(write){
      try{return reply({script:screenplay(result?.choices?.[0]?.message?.content,data.shots)});}
      catch{return fail("编剧结果格式不完整。已停止，未生成视频。",502);}
    }
    if(create){
      const id=String(result?.task_id??"");
      if(!taskId.test(id))throw Error();
      return reply({id});
    }
    const task=result?.task??result;
    const status=task?.status;
    if(!["queued","running","succeeded","failed","cancelled","expired"].includes(status))throw Error();
    if(status!=="succeeded")return reply({status});
    const video=new URL(task.content.url);
    if(video.protocol!=="https:"||video.username||video.password)throw Error();
    if(asset){
      // Resolve only the provider's completed task. Never forward a key to media storage.
      const trusted=["minimax.io","minimax.cn","minimaxi.com","hailuoai.video"];
      if(video.port||!trusted.some(domain=>video.hostname===domain||video.hostname.endsWith("."+domain)))
        return fail("请从制作记录手动下载该片段",422);
      const file=await send(video.href,{method:"GET",redirect:"error",credentials:"omit"});
      const type=file.headers.get("content-type")?.split(";")[0];
      if(!file.ok||!["video/mp4","application/octet-stream"].includes(type)||
        Number(file.headers.get("content-length"))>100*1024*1024)return fail("片段无法读取",502);
      return new Response(file.body,{headers:{"Content-Type":"video/mp4","Cache-Control":"no-store",
        "X-Content-Type-Options":"nosniff","Content-Disposition":"attachment; filename=shot.mp4"}});
    }
    return reply({status,url:video.href});
  }catch{
    return fail(write?"编剧请求结果未知，请核对平台记录。":create?"提交状态未知，请先到 MiniMax 确认，避免重复扣费。":"暂时无法查询，请稍后重试。",502);
  }
}

const showcaseFile = /^[A-Za-z0-9._-]{1,120}\.(mp4|jpg)$/;
const CHUNK_BYTES = 2 * 1024 * 1024;

async function showcase(request, bucket, ctx, baseUrl = "") {
  const url = new URL(request.url);
  if (url.pathname === "/api/showcase" && request.method === "GET") {
    const prefix = baseUrl ? baseUrl.replace(/\/+$/, "") : "/api/showcase/media";
    let data = null;
    if (baseUrl) {
      const resp = await fetch(`${prefix}/index.json`).catch(() => null);
      if (resp && resp.ok) {
        data = await resp.json().catch(() => null);
      }
    }
    if (!data && bucket) {
      const obj = await bucket.get("showcase/index.json");
      if (obj) data = await obj.json().catch(() => null);
    }
    const videos = Array.isArray(data?.videos)
      ? data.videos.map((v) => ({
          ...v,
          url: `${prefix}/${encodeURIComponent(v.file)}`,
          poster: `${prefix}/${encodeURIComponent(v.file.replace(/\.mp4$/, ".jpg"))}`,
        }))
      : [];
    return reply({ videos });
  }
  if (!bucket) return fail("Showcase storage not configured", 503);
  const match = url.pathname.match(/^\/api\/showcase\/media\/([^/]+)$/);
  if (match && (request.method === "GET" || request.method === "HEAD")) {
    const name = decodeURIComponent(match[1]);
    if (!showcaseFile.test(name)) return fail("Not found", 404);
    const key = `showcase/${name}`;
    const isVideo = name.endsWith(".mp4");
    const range = request.headers.get("Range");

    const cache = typeof caches !== "undefined" ? caches.default : null;
    const cacheKey = cache && request.method === "GET"
      ? new Request(`${url.origin}${url.pathname}${range ? `?range=${encodeURIComponent(range)}` : ""}`)
      : null;
    if (cache && cacheKey) {
      const hit = await cache.match(cacheKey);
      if (hit) {
        if (range && hit.headers.get("Content-Range")) {
          return new Response(hit.body, { status: 206, headers: hit.headers });
        }
        return hit;
      }
    }

    const head = await bucket.head(key);
    if (!head) return fail("Not found", 404);
    const contentType = isVideo ? "video/mp4" : "image/jpeg";
    const headers = {
      "Content-Type": contentType,
      "Accept-Ranges": "bytes",
      "Cache-Control": "public, max-age=86400, immutable",
      "X-Content-Type-Options": "nosniff",
    };
    let offset = 0;
    let end = head.size - 1;
    let status = 200;
    if (range) {
      const m = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (m && (m[1] || m[2])) {
        offset = m[1] ? Number(m[1]) : Math.max(0, head.size - Number(m[2]));
        if (m[1] && m[2]) {
          end = Math.min(end, Number(m[2]));
        } else if (isVideo) {
          end = Math.min(end, offset + CHUNK_BYTES - 1);
        }
      } else {
        offset = head.size;
      }
      if (offset > end) {
        return new Response(null, {
          status: 416,
          headers: { "Content-Range": `bytes */${head.size}` },
        });
      }
      headers["Content-Range"] = `bytes ${offset}-${end}/${head.size}`;
      status = 206;
    }
    const length = end - offset + 1;
    headers["Content-Length"] = String(length);
    const data =
      request.method === "HEAD"
        ? null
        : await bucket.get(key, { range: { offset, length } });
    const response = new Response(data?.body ?? null, { status, headers });
    if (cache && cacheKey && status === 200 && length <= 10 * 1024 * 1024) {
      ctx?.waitUntil?.(cache.put(cacheKey, response.clone()));
    } else if (cache && cacheKey && status === 206 && length <= CHUNK_BYTES) {
      const cacheable = new Response(response.clone().body, { status: 200, headers });
      ctx?.waitUntil?.(cache.put(cacheKey, cacheable));
    }
    return response;
  }
  return fail("Not found", 404);
}

export default {fetch(request,env,ctx){
  const url=new URL(request.url);
  if(url.pathname==="/api/showcase"||url.pathname.startsWith("/api/showcase/"))return showcase(request,env.FILMS,ctx,env.SHOWCASE_BASE_URL||"");
  if(url.pathname.startsWith("/api/library/")||url.pathname.startsWith("/s/"))return library(request,env.FILMS);
  if(url.pathname.startsWith("/api/"))return handle(request);
  return env.ASSETS.fetch(request);
}};
