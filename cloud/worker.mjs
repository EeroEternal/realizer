import streams from "./streams.json" with {type:"json"};
import {compileShot} from "./shot.mjs";
import {library} from "./library.mjs";
import {
  writerRequest,
  screenplay,
  reviewRequest,
  geminiWriterRequest,
  geminiReviewRequest,
  geminiSampleRequest,
  parseSample,
  parseSampleBatch,
  geminiText,
} from "./screenplay.mjs";

const hosts = new Map([["global","https://api.minimax.io"],["cn","https://api.minimax.cn"]]);
const taskId = /^[A-Za-z0-9_-]{1,160}$/;
const p2TaskId = /^p2_[0-9a-f]{32}$/;
const reply = (body,status=200) => Response.json(body,{status,headers:{"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}});
const fail = (message,status=400)=>reply({detail:message},status);

function safeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  const len = Math.max(ab.length, bb.length);
  let diff = ab.length ^ bb.length;
  for (let i = 0; i < len; i += 1) {
    diff |= (ab[i] ?? 0) ^ (bb[i] ?? 0);
  }
  return diff === 0;
}

function extractAccessKey(request) {
  const direct = request.headers.get("X-Realizer-Key");
  if (direct) return direct.trim();
  const auth = request.headers.get("Authorization") || "";
  if (auth.startsWith("Bearer ")) return auth.slice(7).trim();
  return "";
}

export function payload(input){
  const {model,resolution,duration,ratio}=input;
  if (
    !["MiniMax-H3","MiniMax-H3-Highspeed"].includes(model) ||
    !["480P","768P"].includes(resolution) || !["16:9","9:16","1:1"].includes(ratio) ||
    !Number.isInteger(duration)|| duration<4||duration>15) return null;
  const shot = compileShot(input);
  if (!shot) return null;
  return {model,content:shot.content,resolution,duration,ratio:shot.frames?"adaptive":ratio};
}

async function handleP2Mode(request, send, env) {
  const url = new URL(request.url);
  const p2Origin = String(env.P2_ORIGIN_URL || "").replace(/\/+$/, "");
  const p2Secret = String(env.P2_ORIGIN_SECRET || "");
  const geminiModel = String(env.GEMINI_MODEL || "gemini-4-neon").trim() || "gemini-4-neon";

  if (url.pathname === "/api/health") {
    return reply({
      service: "Realizer",
      provider: "FastH3-P2",
      llm: geminiModel,
      mode: "p2",
      access_key_required: Boolean(env.ACCESS_KEY),
      gemini_configured: Boolean(env.GEMINI_API_KEY),
    });
  }

  const mediaMatch = url.pathname.match(/^\/api\/p2\/media\/([^/]+)\.mp4$/);
  if (mediaMatch && (request.method === "GET" || request.method === "HEAD")) {
    const id = decodeURIComponent(mediaMatch[1]);
    if (!p2TaskId.test(id)) return fail("Not found", 404);
    if (!p2Secret) return fail("P2 服务未配置鉴权密钥", 503);
    const headers = { "X-Origin-Token": p2Secret };
    const range = request.headers.get("Range");
    if (range) headers.Range = range;
    try {
      const upstream = await send(`${p2Origin}/media/${id}.mp4`, {
        method: request.method,
        redirect: "error",
        headers,
      });
      if (!upstream.ok && upstream.status !== 206) {
        return fail("视频不存在或已过期", upstream.status === 404 ? 404 : 502);
      }
      const outHeaders = new Headers({
        "Content-Type": "video/mp4",
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
      });
      for (const h of ["content-length", "content-range"]) {
        const v = upstream.headers.get(h);
        if (v) outHeaders.set(h, v);
      }
      return new Response(request.method === "HEAD" ? null : upstream.body, {
        status: upstream.status,
        headers: outHeaders,
      });
    } catch (err) {
      console.error("p2 media error:", String(err));
      return fail("无法从 p2 GPU 节点读取视频", 502);
    }
  }

  const create = url.pathname === "/api/h3/create";
  const review = url.pathname === "/api/h3/review";
  const write = url.pathname === "/api/h3/write";
  const sample = url.pathname === "/api/h3/sample";
  const asset = url.pathname === "/api/h3/asset";
  const query = url.pathname === "/api/h3/query";
  if (!create && !review && !write && !sample && !asset && !query) return fail("Not found", 404);
  if (request.method !== "POST") return fail("POST required", 405);
  if (request.headers.get("Origin") !== url.origin) return fail("Invalid origin", 403);

  if (env.ACCESS_KEY) {
    const provided = extractAccessKey(request);
    if (!provided || !safeEqual(provided, String(env.ACCESS_KEY))) {
      return fail("请输入正确的访问密钥（Access Key）", 401);
    }
  }

  if (!request.headers.get("Content-Type")?.startsWith("application/json")) return fail("JSON required", 415);
  const size = Number(request.headers.get("Content-Length"));
  if (size < 1 || size > (create ? 33000000 : review ? 3300000 : write ? 12000 : 1024)) {
    return fail("请求大小无效", 413);
  }
  const data = await request.json().catch(() => null);
  if (!data || typeof data !== "object") return fail("请求体无效", 400);

  if (write || review || sample) {
    const geminiKey = String(env.GEMINI_API_KEY || "").trim();
    if (!geminiKey) return fail("服务端尚未配置 GEMINI_API_KEY", 503);
    const sampleSpec = sample ? geminiSampleRequest(data) : null;
    const body = sample
      ? sampleSpec.body
      : write
        ? geminiWriterRequest({ ...data, duration: data.duration ?? 5 })
        : geminiReviewRequest(data);
    if (!body) return fail("请检查编剧创意或评审画面", 400);
    try {
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(geminiModel)}:generateContent`;
      const response = await send(endpoint, {
        method: "POST",
        redirect: "error",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": geminiKey,
        },
        body: JSON.stringify(body),
      });
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        return fail(`Gemini (${geminiModel}) 请求失败 (${response.status})`, 502);
      }
      const text = geminiText(result);
      if (!text) return fail(review ? "评审结果不完整" : sample ? "随机灵感生成为空" : "编剧结果为空", 502);
      if (sample) {
        try {
          if (sampleSpec.batch) {
            return reply({ samples: parseSampleBatch(text) });
          }
          return reply({ sample: parseSample(text, sampleSpec.kind) });
        } catch {
          return fail("随机灵感格式不完整，请再试一次。", 502);
        }
      }
      if (review) return reply({ review: text.slice(0, 1500) });
      try {
        return reply({ script: screenplay(text, data.shots) });
      } catch {
        return fail("编剧结果格式不完整。已停止，未生成视频。", 502);
      }
    } catch {
      return fail(review ? "Gemini 评审请求失败，请稍后重试。" : sample ? "随机灵感请求失败，请稍后重试。" : "Gemini 编剧请求失败，请稍后重试。", 502);
    }
  }

  if (!p2Secret) return fail("P2 服务未配置鉴权密钥", 503);

  if (create) {
    const normalized = {
      ...data,
      model: data.model || "MiniMax-H3-Highspeed",
      resolution: data.resolution || "768P",
      duration: data.duration ?? 5,
      ratio: data.ratio || "16:9",
    };
    const body = payload(normalized);
    if (!body) return fail("请检查提示词、图片或视频参数");
    try {
      const response = await send(`${p2Origin}/v2/video_generation`, {
        method: "POST",
        redirect: "error",
        headers: {
          "Content-Type": "application/json",
          "X-Origin-Token": p2Secret,
        },
        body: JSON.stringify(body),
      });
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        const detail = typeof result?.detail === "string" ? result.detail : `p2 GPU 服务异常 (${response.status})`;
        return fail(detail, response.status === 429 ? 429 : 502);
      }
      const id = String(result?.task_id ?? "");
      if (!p2TaskId.test(id)) throw Error();
      return reply({ id });
    } catch (err) {
      console.error("p2 create error:", String(err));
      return fail("无法连接视频生成服务，请稍后重试。", 502);
    }
  }

  if (typeof data.id !== "string" || !p2TaskId.test(data.id)) {
    return fail("请检查任务编号");
  }

  if (asset) {
    try {
      const file = await send(`${p2Origin}/media/${data.id}.mp4`, {
        method: "GET",
        redirect: "error",
        headers: { "X-Origin-Token": p2Secret },
      });
      if (!file.ok) return fail("片段无法读取", file.status === 404 ? 404 : 502);
      return new Response(file.body, {
        headers: {
          "Content-Type": "video/mp4",
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
          "Content-Disposition": "attachment; filename=shot.mp4",
        },
      });
    } catch {
      return fail("片段无法读取", 502);
    }
  }

  try {
    const response = await send(`${p2Origin}/v2/query/video_generation/${data.id}`, {
      method: "GET",
      redirect: "error",
      headers: { "X-Origin-Token": p2Secret },
    });
    const result = await response.json().catch(() => null);
    if (!response.ok || !result) return fail(`p2 查询失败 (${response.status})`, 502);
    const status = result.status;
    if (!["queued", "running", "succeeded", "failed", "cancelled", "expired"].includes(status)) {
      throw Error();
    }
    if (status !== "succeeded") return reply({ status });
    return reply({ status, url: `${url.origin}/api/p2/media/${data.id}.mp4` });
  } catch (err) {
    console.error("p2 query error:", String(err));
    return fail("暂时无法查询 p2 任务状态，请稍后重试。", 502);
  }
}

export async function handle(request,send=fetch,env={}){
  if (env?.P2_ORIGIN_URL) {
    return handleP2Mode(request, send, env);
  }
  const url=new URL(request.url);
  if(url.pathname==="/api/health")return reply({service:"Realizer",provider:"MiniMax-H3",mode:"byok"});
  const create=url.pathname==="/api/h3/create";
  const review=url.pathname==="/api/h3/review";
  const write=url.pathname==="/api/h3/write",asset=url.pathname==="/api/h3/asset";
  if(!create && !review && !write && !asset && url.pathname!=="/api/h3/query")return fail("Not found",404);
  if(request.method!=="POST")return fail("POST required",405);
  if(request.headers.get("Origin")!==url.origin)return fail("Invalid origin",403);
  const auth=request.headers.get("Authorization")||"";
  if(!/^Bearer [!-~]{8,4096}$/.test(auth))return fail("请输入 MiniMax API Key",401);
  if(!request.headers.get("Content-Type")?.startsWith("application/json"))return fail("JSON required",415);
  const size=Number(request.headers.get("Content-Length"));
  if(size<1||size>(create?33000000:review?3300000:write?12000:1024))return fail("请求大小无效",413);
  const data=await request.json().catch(()=>null);
  const host=hosts.get(data?.region);
  if(!host)return fail("请选择 API 区域");
  const body=create?payload(data):write?writerRequest(data):review?reviewRequest(data):null;
  if((create||write||review)?!body:typeof data.id!=="string"||!taskId.test(data.id))return fail("请检查提示词、图片或任务编号");
  try{
    const endpoint=(write||review)?"/v1/chat/completions":create?"/v2/video_generation":"/v2/query/video_generation/"+data.id;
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
    if (review) {
      const text = result?.choices?.[0]?.message?.content;
      if (typeof text !== "string" || !text.trim()) return fail("评审结果不完整",502);
      return reply({review:text.replace(/<think>[^]*?<\/think>/gi,"").trim().slice(0,1500)});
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
    return fail(review?"评审状态未知，请核对平台记录。":write?"编剧请求结果未知，请核对平台记录。":create?"提交状态未知，请先到 MiniMax 确认，避免重复扣费。":"暂时无法查询，请稍后重试。",502);
  }
}

const showcaseFile = /^[A-Za-z0-9._-]{1,120}\.(mp4|jpg)$/;
const CHUNK_BYTES = 2 * 1024 * 1024;

export function galleryItem(v, prefix, country, rendition = streams[v.file]) {
  const url = prefix + "/" + encodeURIComponent(v.file);
  const poster = prefix + "/" + encodeURIComponent(v.file.replace(/\.mp4$/, ".jpg"));
  if (!rendition) return {...v, url, poster};
  const edge = "/api/showcase/media/" + rendition.play;
  const cos = rendition.smallOriginal ? url : prefix + "/" + rendition.play;
  const mainland = country === "CN";
  return {...v, url, poster, thumbnail:"/thumbs/" + rendition.thumb,
    playback:mainland ? cos : edge, alternate:mainland ? edge : cos,
    duration_s:v.duration_s || rendition.seconds};
}

async function catalog(prefix, ctx) {
  // Cache only the source metadata. Select playback region separately on every request.
  const cache = typeof caches !== "undefined" ? caches.default : null;
  const key = new Request(prefix + "/index.json");
  const hit = await cache?.match(key);
  if (hit) return hit.json();
  const resp = await fetch(key, {signal:AbortSignal.timeout(5000)}).catch(() => null);
  if (!resp?.ok) return null;
  const data = await resp.json().catch(() => null);
  if (!Array.isArray(data?.videos)) return null;
  if (cache && ctx) ctx.waitUntil(cache.put(key, Response.json(data, {
    headers:{"Cache-Control":"public, max-age=45"}
  })));
  return data;
}

async function showcase(request, bucket, ctx, baseUrl = "") {
  const url = new URL(request.url);
  if (url.pathname === "/api/showcase" && request.method === "GET") {
    const prefix = baseUrl ? baseUrl.replace(/\/+$/, "") : "/api/showcase/media";
    let data = baseUrl ? await catalog(prefix, ctx) : null;
    if (!data && bucket) {
      const obj = await bucket.get("showcase/index.json");
      if (obj) data = await obj.json().catch(() => null);
    }
    if (!Array.isArray(data?.videos)) return fail("片单暂时不可用",503);
    const videos = data.videos.map(v => galleryItem(v,prefix,request.cf?.country));
    return Response.json({videos},{headers:{"Cache-Control":"private, max-age=20"}});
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
  if(url.pathname.startsWith("/api/"))return handle(request,(u,o)=>fetch(u,o),env);
  if (url.pathname.startsWith("/studio/")) {
    url.pathname = "/studio";
    return env.ASSETS.fetch(new Request(url, request));
  }
  return env.ASSETS.fetch(request);
}};
