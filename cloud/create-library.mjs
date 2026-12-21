// Run on the account owner's machine. The generated login code never goes to stdout.
import {randomBytes,createHash} from "node:crypto";
import {mkdir,readFile,writeFile} from "node:fs/promises";
import {homedir} from "node:os";
import {join} from "node:path";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
const [name,mode]=process.argv.slice(2);
if(!/^[a-zA-Z0-9_-]{1,32}$/.test(name||"")||!["--local","--remote"].includes(mode))
  throw Error("Usage: node cloud/create-library.mjs NAME --local|--remote");
const dir=join(homedir(),".config","realizer",mode.slice(2));
await mkdir(dir,{recursive:true,mode:0o700});
const file=join(dir,name+".txt");
try{await writeFile(file,"rz_"+randomBytes(32).toString("base64url")+"\n",{flag:"wx",mode:0o600});}
catch(e){if(e.code!=="EEXIST")throw e;}
const key=(await readFile(file,"utf8")).trim();
if(!/^rz_[A-Za-z0-9_-]{43}$/.test(key))throw Error("Invalid file");
const id=createHash("sha256").update(key).digest("hex");
const command=process.env.WRANGLER_JS?[process.execPath,process.env.WRANGLER_JS]:["npx","wrangler@4"];
const [bin,...args]=command;
const result=spawnSync(bin,[...args,"r2","object","put","realizer-private-films/access/"+id,mode,"--pipe","--config",fileURLToPath(new URL("wrangler.jsonc",import.meta.url))],{input:"1",encoding:"utf8"});
if(result.status!==0){console.error("Could not provision library. Check Wrangler R2 access.");process.exit(1);}
console.log("Personal library provisioned. Local code file",file);
