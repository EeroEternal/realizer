import { cp, mkdir, readFile, writeFile, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
await rm("public", { recursive: true, force: true });
await mkdir("public", { recursive: true });

for (const name of ["studio.css", "studio.js"]) {
  await cp("../web/" + name, "public/" + name);
}
await cp("cloud_adapter.js", "public/cloud_adapter.js");

const page = (await readFile("../web/studio.html", "utf8"))
  .replace("<html ", '<html data-cloud="h3" ')
  .replace(
    "<head>",
    '<head>\n    <link rel="icon" href="/logo.svg" />\n    <link rel="stylesheet" href="/cloud.css" />',
  )
  .replace(
    '<script src="/studio.js',
    '<script src="/cloud_adapter.js" defer></script>\n    <script src="/studio.js',
  );

await writeFile("public/index.html", page);
await writeFile("public/studio.html", page);

for (const file of ["cloud.css", "_headers", "logo.svg"]) {
  await cp(file, "public/" + file);
}
