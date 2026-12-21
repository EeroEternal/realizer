// Private R2 grants are provisioned offline. No identity, media paths or storage URLs from clients.
const uuid=/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
const types=new Set(["video/mp4","video/webm","image/jpeg","image/png"]);
const noCache={"Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","X-Robots-Tag":"noindex, nofollow"};
const json=(value,status=200)=>Response.json(value,{status,headers:noCache});
const error=(detail,status=400)=>json({detail},status);
const missing=()=>error("项目或链接不可用",404);
const conflict=()=>error("其他设备已保存新版本，请先重新打开项目或另存副本。",409);
const digest=async s=>Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(s))),b=>b.toString(16).padStart(2,"0")).join("");
const mediaId=id=>typeof id==="string"&&uuid.test(id);
const sizeOf=req=>Number(req.headers.get("Content-Length"));
const load=async(bucket,path)=>(await bucket.get(path))?.json();
const current=async(bucket,key)=>{
  const entry=await load(bucket,key);
  return entry?.expires>Date.now()?entry:null;
};

async function media(bucket,path,request,publicLink=false){
  const head=await bucket.head(path);
  if(!head)return missing();
  const type=head.httpMetadata?.contentType;
  if(!types.has(type)||(publicLink&&!type.startsWith("video/")))return missing();
  const headers={...noCache,"Content-Type":type,"Accept-Ranges":"bytes",
    "Content-Security-Policy":"default-src 'none'; media-src 'self'; frame-ancestors 'none'; sandbox allow-same-origin"};
  let offset=0,end=head.size-1;
  const range=request.headers.get("Range");
  if(range){
    const m=/^bytes=(\d*)-(\d*)$/.exec(range);
    if(m&&(m[1]||m[2])){
      offset=m[1]?Number(m[1]):Math.max(0,head.size-Number(m[2]));
      if(m[1]&&m[2])end=Math.min(end,Number(m[2]));
    }else offset=head.size;
    if(offset>end)return new Response(null,{status:416,headers:{...noCache,"Content-Range":"bytes */"+head.size}});
    headers["Content-Range"]="bytes "+offset+"-"+end+"/"+head.size;
  }
  const length=end-offset+1;
  headers["Content-Length"]=String(length);
  const data=request.method==="HEAD"?null:await bucket.get(path,{range:{offset,length}});
  return new Response(data?.body??null,{status:range?206:200,headers});
}
function validSnapshot(data){
  const s=data?.draft?.script;
  if(!s||typeof s.title!=="string"||!s.title.trim()||s.title.length>100||!Array.isArray(s.shots)||
    !s.shots.length||s.shots.length>32||!s.actors||!s.scenes)return false;
  if(!Array.isArray(data.clips)||data.clips.length>32||!data.clips.every(mediaId)||
    (data.movie!==null&&!mediaId(data.movie))||!data.boards||Object.keys(data.boards).length>32||
    !Object.entries(data.boards).every(([k,v])=>uuid.test(k)&&uuid.test(v)))return false;
  if(data.resume&&(data.resume.count!==data.clips.length||!/^[a-f0-9]{64}$/.test(data.resume.signature)||data.clips.length>s.shots.length||
    !["global","cn"].includes(data.resume.region)||!["MiniMax-H3","MiniMax-H3-Highspeed"].includes(data.resume.model)||
    !["480P","768P"].includes(data.resume.resolution)||!["yes","no"].includes(data.resume.link)||
    !(data.resume.pending==null||/^[\w-]{1,160}$/.test(data.resume.pending))))return false;
  // Never store provider credentials, signed download URLs, or local login state.
  const unsafe=o=>o&&typeof o==="object"&&Object.entries(o).some(([k,v])=>
    /^(?:api[_-]?key|authorization|token|password|secret|libraryKey|url|credential)$/i.test(k)||unsafe(v));
  return !unsafe(data);
}
async function route(request,bucket){
  const {pathname,origin}=new URL(request.url);
  const method=request.method;
  const get=method==="GET"||method==="HEAD";
  if(!bucket)return error("电影库尚未配置",503);
  if(pathname.startsWith("/s/")){
    const token=pathname.slice(3);
    if(!get||!uuid.test(token))return missing();
    const item=await current(bucket,"shares/"+token);
    if(!item||!(await bucket.head("access/"+item.owner)))return missing();
    const link=await current(bucket,"links/"+item.owner+"/"+item.project);
    if(link?.token!==token)return missing();
    return media(bucket,item.path,request,true);
  }
  if(!get&&request.headers.get("Origin")!==origin)return error("请求来源无效",403);
  const key=request.headers.get("X-Realizer-Library")||"";
  if(!/^rz_[A-Za-z0-9_-]{43}$/.test(key))return error("请输入个人电影库登录码",401);
  const owner=await digest(key);
  if(!await bucket.head("access/"+owner))return error("登录码无效或已停用",401);
  const index="projects/"+owner+"/",files="media/"+owner+"/";
  const [, , ,kind,id,action,extra]=pathname.split("/");
  if(extra!==undefined)return missing();
  if(kind==="projects"&&!id&&method==="GET"){
    const items=[];
    let cursor;
    do{
      const page=await bucket.list({prefix:index,include:["customMetadata"],cursor,limit:200});
      for(const o of page.objects)items.push({id:o.key.slice(index.length),...o.customMetadata,updated:o.uploaded.getTime()});
      cursor=page.truncated?page.cursor:null;
    }while(cursor);
    return json({items:items.sort((a,b)=>b.updated-a.updated)});
  }
  if(!uuid.test(id))return missing();
  if(kind==="media"&&!action){
    const path=files+id;
    if(get)return media(bucket,path,request);
    if(method!=="PUT")return missing();
    const type=request.headers.get("Content-Type"),size=sizeOf(request);
    if(!types.has(type)||!Number.isInteger(size)||size<1||size>(type.startsWith("image/")?8:95)*1048576)
      return error("仅支持最大 8 MiB 图片或 95 MiB MP4、WebM 视频",413);
    const saved=await bucket.put(path,request.body,{httpMetadata:{contentType:type},onlyIf:{etagDoesNotMatch:"*"}});
    return saved?json({id}):conflict();
  }
  if(kind!=="projects")return missing();
  const path=index+id,linkPath="links/"+owner+"/"+id;
  if(!action&&method==="PUT"){
    if(!(sizeOf(request)>0&&sizeOf(request)<=524288))return error("项目数据过大",413);
    const data=await request.json().catch(()=>null);
    if(!validSnapshot(data))return error("项目中含无效字段或不允许同步的凭据");
    const {draft,boards,clips,movie,resume,post}=data;
    const revision=crypto.randomUUID();
    const old=await bucket.head(path);
    if((old?.customMetadata.revision??null)!==data.revision)return conflict();
    const saved=await bucket.put(path,JSON.stringify({draft,boards,clips,movie,resume,post,revision}),{
      onlyIf:old?{etagMatches:old.etag}:{etagDoesNotMatch:"*"},
      customMetadata:{revision,title:draft.script.title,shots:String(draft.script.shots.length),
        clips:String(clips.length),movie:movie?"yes":"no"}
    });
    return saved?json({revision}):conflict();
  }
  const item=await load(bucket,path);
  if(!item)return missing();
  if(!action&&method==="GET")return json(item);
  if(action==="share"){
    const link=await current(bucket,linkPath);
    if(method==="DELETE"){
      await bucket.delete(linkPath);
      if(link)await bucket.delete("shares/"+link.token);
      return json({revoked:true});
    }
    if(method==="GET")return json({link});
    if(method==="POST"&&item.movie){
      const file=files+item.movie;
      if(!(await bucket.head(file))?.httpMetadata?.contentType?.startsWith("video/"))return missing();
      const next={token:crypto.randomUUID(),expires:Date.now()+7*86400000};
      await bucket.put("shares/"+next.token,JSON.stringify({owner,project:id,path:file,expires:next.expires}));
      await bucket.put(linkPath,JSON.stringify(next));
      if(link)await bucket.delete("shares/"+link.token);
      return json({link:next});
    }
  }
  return missing();
}
export async function library(request,bucket){
  try{return await route(request,bucket);}
  catch{return error("电影库暂时不可用，请检查网络后重试",503);}
}
