# Golden 30

Paste a video link and get its best 30 seconds as an MP4.

## Run on this PC

Run `python start.py`. The app opens at http://127.0.0.1:3000.

## Public URL (local tunnel)

The app is also reachable at:
https://maharshi2212golden30.loca.lt

Run the tunnel with:
`npx localtunnel --port 3000 --subdomain maharshi2212golden30`

## Deploy free on Back4App Containers (Docker, GitHub)

1. Make a free Back4App account: https://www.back4app.com/
2. Open the Back4App dashboard and create a **Container** app.
3. Connect your GitHub account and choose the repository `golden-30`.
4. Set the container port to `8080` and the health check path to `/api/health`.
5. Add these environment variables in the Back4App dashboard:
   - `HOST` = `0.0.0.0`
   - `DATA_DIR` = `/app/data`
   - `OPEN_BROWSER` = `0`
   - `WHISPER_MODEL` = `tiny`
   - `RENDER_WORKERS` = `1`
   - `RELEASE_WHISPER` = `1`
   - `CLIP_HEIGHT` = `1080`
   - `YTDLP_COOKIES_B64` = your YouTube cookies in base64 (optional, for YouTube links)
6. Deploy. Back4App builds the `Dockerfile` and gives you a public URL.

- The free server uses Whisper `tiny`. Add a `GROQ_API_KEY` for fast transcription. Free key: https://console.groq.com/keys.
- Files in `data/` are temporary and are lost when the server restarts.

## Notes

- One video takes up to the limit set by `MAX_VIDEO_MINUTES` (default 300).
