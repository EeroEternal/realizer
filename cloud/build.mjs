import {cp, mkdir, readFile, writeFile, rm} from "node:fs/promises";
import {fileURLToPath} from "node:url";
process.chdir(fileURLToPath(new URL(".",import.meta.url)));
await rm("public",{recursive:true,force:true});
await mkdir("public/studio",{recursive:true});
for (const name of ["studio.css","studio.js","umbrella.png","demo.json"]) {
  await cp("studio/"+name,"public/studio/"+name);
}
const page=(await readFile("studio/studio.html","utf8"))
  .replace("<header>", "<header inert>")
  .replace("<main>", "<main inert>")
  .replace("<head>",'<head><link rel="icon" href="/logo.svg">\n<link rel="stylesheet" href="/cloud.css">')
  .replace("<html ",'<html data-cloud="h3" ')
  .replace("</body>",'<script src="/cloud.js" defer></script></body>');
await writeFile("public/index.html",page);
for(const file of ["cloud.css","_headers","logo.svg"])await cp(file,"public/"+file);

const demo=JSON.parse(await readFile("studio/demo.json","utf8"));
const queue=(await readFile("queue.mjs","utf8")).replace(/^export /gm,"");
const client=[queue,...await Promise.all(["edit.js","vault.js","director.js","cloud.js"].map(f=>readFile(f,"utf8")))].join("\n");
await writeFile("public/cloud.js", '"use strict";\nconst cloudDemo='+JSON.stringify(demo)+';\n'+client);
