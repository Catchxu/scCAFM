// Bundles the site into one self-contained page, dist/index.html.
import { build } from "esbuild";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";

const result = await build({
  entryPoints: ["src/night.js"],
  bundle: true,
  minify: true,
  write: false,
  outdir: "out",
  format: "iife",
  target: "es2022",
  loader: { ".woff2": "dataurl", ".bin": "binary", ".json": "json" },
});
const text = (extension) => result.outputFiles.find((f) => f.path.endsWith(extension)).text;
const html = await readFile("src/night.html", "utf8");
const pictures = {};
for (const [, path] of html.matchAll(/src="\.\.\/(lanterns\/[^"]+)"/g)) pictures[path] = (await readFile(path)).toString("base64");
const page = html
  .replace(/src="\.\.\/(lanterns\/[^"]+)"/g, (_, path) => `src="data:image/webp;base64,${pictures[path]}"`)
  .replace("<!-- styles -->", () => `<style>${text(".css")}</style>`)
  .replace("<!-- script -->", () => `<script>${text(".js").replaceAll("</script", "<\\/script")}</script>`);

await mkdir("dist", { recursive: true });
await writeFile("dist/index.html", page);
await copyFile("preview.jpg", "dist/preview.jpg");
console.log("dist/index.html", (page.length / 1e6).toFixed(2), "MB");

if (process.argv.includes("--serve")) {
  const pages = { "/scCAFM/": ["index.html", "text/html; charset=utf-8"], "/scCAFM/preview.jpg": ["preview.jpg", "image/jpeg"] };
  createServer(async (req, res) => {
    const found = pages[new URL(req.url, "http://x").pathname];
    if (!found) return res.writeHead(302, { location: "/scCAFM/" }).end();
    res.writeHead(200, { "content-type": found[1], "cache-control": "no-store" });
    res.end(await readFile(`dist/${found[0]}`));
  }).listen(4321, () => console.log("http://localhost:4321/scCAFM/"));
}
