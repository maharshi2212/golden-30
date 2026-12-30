# Golden 30

Paste a video link and get its best 30 seconds as an MP4.

## Run on this PC

Run `python start.py`. The app opens at http://127.0.0.1:3000.

## Deploy free on Render (uses GitHub)

1. Make a GitHub account and a classic token with the `repo` scope:
   https://github.com/settings/tokens
2. Make a Render account and an API key:
   https://dashboard.render.com/u/settings#api-keys
3. Run:
   `python deploy_render.py --github-token ghp_... --render-key rnd_...`

The script makes a public GitHub repo `golden-30`, pushes this folder (without
`data/` and `.env`), makes a free Render web service from `render.yaml`
(Docker), and prints your site URL.

- On the free server the app uses Whisper `tiny`. Add a `GROQ_API_KEY` in the
  Render dashboard for fast transcription and AI ranking. Free key:
  https://console.groq.com/keys.
- Render sleeps the free service after 15 minutes without visits. The first
  visit wakes it, and this takes about one minute.
- The free server has 512 MB memory. Very long or 4K videos may fail there.

## Notes

- Files in `data/` are temporary and are lost when the server restarts.
- One video takes up to the limit set by `MAX_VIDEO_MINUTES` (default 300).
