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
    '<head>\n    <link rel="icon" href="/logo.svg" />\n    <link rel="stylesheet" href="/cloud.css?v=20261226c" />',
  )
  .replace(
    '<script src="/studio.js',
    '<script src="/cloud_adapter.js?v=20261227e" defer></script>\n    <script src="/studio.js',
  );

await cp("gallery.html", "public/index.html");
await writeFile("public/studio.html", page);

for (const file of ["gallery.css", "gallery.js", "continuity.js", "cinema.js", "cloud.css", "_headers", "logo.svg"]) {
  await cp(file, "public/" + file);
}

// Local thumbnails are optional. The gallery falls back to the original posters.
await cp("../data/showcase-thumbs", "public/thumbs", { recursive: true }).catch(err => {
  if (err.code !== "ENOENT") throw err;
});
