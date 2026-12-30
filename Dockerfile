# Golden 30 - Docker image for free hosting (Back4App, Docker)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    DATA_DIR=/app/data \
    OPEN_BROWSER=0 \
    WHISPER_MODEL=tiny \
    RELEASE_WHISPER=1 \
    RENDER_WORKERS=1 \
    CLIP_HEIGHT=1080

WORKDIR /app

# ffmpeg is bundled by imageio-ffmpeg for cutting clips. The system packages
# add ffprobe, which yt-dlp needs to fetch only the selected video parts.
# nodejs is the JavaScript runtime yt-dlp needs for YouTube extraction.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg nodejs \
    && (command -v node >/dev/null || ln -sf "$(command -v nodejs)" /usr/local/bin/node) \
    && node --version \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py start.py ./
COPY clipforge ./clipforge
COPY static ./static

# Run the container as a non-root user (id 1000).
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data/jobs \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
