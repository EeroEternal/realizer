# Realizer on Cloudflare Workers

The home page at `https://realizer.cloud/` shows the video gallery and a creation dialog. Open the camera and character settings to import a [portable actor profile](higgsfield-realizer.md) and select it from the local library. The browser stores the photos locally until a generation request uses them. Studio is available at `/studio/`.

The production Worker uses the FastH3 gateway when P2_ORIGIN_URL is configured. Set P2_ORIGIN_URL and P2_ORIGIN_SECRET through Cloudflare, and GEMINI_API_KEY for screenplay assistance. The Worker preserves deployment variables on updates. Keep credentials and private origin details out of Git and the static assets. Optional ACCESS_KEY restricts generation requests. Without a gateway, the Worker uses the MiniMax BYOK configuration.

The single-shot dialog creates one shot per confirmation. The [AI director](director.md) also supports a separately confirmed screenplay request and a budgeted multi-shot batch. The screenplay uses the [MiniMax OpenAI-compatible text endpoint](https://platform.minimax.io/docs/api-reference/text-openai-api). The director can request a new take after a completed clip fails a technical check, within the confirmed submission limit. An ambiguous submission stops the queue. If a submission times out, check your MiniMax account before submitting again. Each accepted generation may incur charges on the creator's account.

The Python app, its SQLite store, FFmpeg timeline export, GPU rendering and local AI review remain on the workstation. No local video directories, API keys or private drafts are published. For the full local workflow, see [the Studio guide](web-studio.md).

The [personal movie library](library.md) uses a private R2 bucket bound as FILMS. Provision the bucket before deployment and issue separate library codes for each creator. Only projects explicitly saved or linked to the library sync to R2.

## Build and verify

Run these commands at the repository root with Node.js and Wrangler 4.

```bash
node cloud/build.mjs
node --test cloud/*.test.mjs
npx wrangler@4 deploy --dry-run --config cloud/wrangler.jsonc
npx wrangler@4 dev --local --config cloud/wrangler.jsonc
```

The build regenerates cloud/public using an explicit asset list. Edit web/ or cloud/ source files, then rebuild. Keep the assets directory scoped to that generated folder.

## Publish

Sign in with a Cloudflare account that manages realizer.cloud and can publish Workers and custom domains. Check that the apex has no conflicting records. The Worker configuration disables workers.dev and preview URLs.

```bash
npx wrangler@4 login
npx wrangler@4 whoami
node cloud/build.mjs
npx wrangler@4 deploy --config cloud/wrangler.jsonc
curl -fsS https://realizer.cloud/api/health
```

Verify that health reports FastH3-P2 and p2 for gateway deployments, or MiniMax-H3 and byok for the direct configuration.

## V3.3 声音

在「声音」中填写演员台词、语气、语速、声线、环境音、动作音效和配乐走势，生成本镜前检查 H3 提示词。云端逐镜生成，无法保证跨镜音色一致。固定说话人、原片重新配音和分轨下载见[本地声音指南](sound.md)。

## V3.4 浏览器合成

「剪辑」支持在当前标签页内排列和合成本机视频，详见[剪辑与后期](editing.md)。
