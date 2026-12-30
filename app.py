"""Golden 30 web server: paste a link, get its best 30 seconds.

Run with:  python app.py
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from clipforge import __version__
from clipforge.config import Settings
from clipforge.errors import ClipError
from clipforge.jobs import JobManager
from clipforge.media import get_ffmpeg, normalize_url
from clipforge.pipeline import process_job
from clipforge.utils import slugify

log = logging.getLogger("golden30")

CSP = (
    "default-src 'self'; "
    "img-src 'self' data:; "
    "media-src 'self' blob:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def _api_error(message: str, code: str, status: int):
    return jsonify({"error": {"message": message, "code": code}}), status


class _RateLimiter:
    """Small in-memory sliding-window limiter keyed by client address."""

    def __init__(self, max_keys: int = 4096):
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}
        self._max_keys = max_keys

    def allow(self, key: str, limit: int, window: float) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = [stamp for stamp in self._hits.get(key, []) if now - stamp < window]
            if len(hits) >= limit:
                self._hits[key] = hits
                return False
            hits.append(now)
            self._hits[key] = hits
            if len(self._hits) > self._max_keys:
                for old_key in list(self._hits):
                    bucket = self._hits[old_key]
                    if not bucket or now - bucket[-1] >= window:
                        self._hits.pop(old_key, None)
                    if len(self._hits) <= self._max_keys:
                        break
        return True


def _host_only(value: str) -> str:
    """Lowercase hostname from a Host header value or URL, without port."""
    raw = (value or "").strip().lower()
    if "://" in raw:
        raw = urllib.parse.urlsplit(raw).netloc
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.rsplit(":", 1)[0] if raw.count(":") == 1 else raw


def _error_response(exc: ClipError):
    return _api_error(exc.message, exc.code, exc.status)


def create_app(settings: Settings | None = None, *, start_workers: bool = True) -> Flask:
    settings = settings or Settings.from_env()
    static_dir = settings.base_dir / "static"
    app = Flask(__name__, static_folder=str(static_dir), static_url_path="/static")
    app.config.update(
        MAX_CONTENT_LENGTH=32 * 1024,
        SEND_FILE_MAX_AGE_DEFAULT=0,
        JSON_SORT_KEYS=False,
        SETTINGS=settings,
    )

    manager = JobManager(settings)
    executor: ThreadPoolExecutor | None = None
    if start_workers:
        executor = ThreadPoolExecutor(max_workers=settings.max_workers, thread_name_prefix="golden30")
        atexit.register(executor.shutdown, wait=False, cancel_futures=True)
    app.extensions["golden30_manager"] = manager
    app.extensions["golden30_executor"] = executor
    limiter = _RateLimiter()
    allowed_hosts = {host.lower() for host in settings.allowed_hosts}

    def _client_ip() -> str:
        return request.remote_addr or "unknown"

    # -- request guards ------------------------------------------------------

    @app.before_request
    def guard_request():
        # Optional host allowlist (set ALLOWED_HOSTS to lock the site to your
        # own domain names). Empty means any Host header is accepted.
        if allowed_hosts:
            host = _host_only(request.headers.get("Host", ""))
            if host and host not in allowed_hosts:
                return _api_error("This site only answers on its own address.", "bad_host", 400)

        # Block cross-site state changes: browsers send Origin/Referer, and we
        # require them to match this site for POST/PUT/PATCH/DELETE requests.
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            source = request.headers.get("Origin") or request.headers.get("Referer")
            if source and source != "null":
                same = _host_only(source) == _host_only(request.headers.get("Host", ""))
                if same and allowed_hosts:
                    same = _host_only(source) in allowed_hosts
                if not same:
                    return _api_error("This request came from another site and was blocked.", "cross_site_blocked", 403)
            elif source == "null":
                return _api_error("This request came from another site and was blocked.", "cross_site_blocked", 403)

        # Rate limit every API call per client address.
        if request.path.startswith("/api/"):
            jsonip = _client_ip()
            if request.path == "/api/health":
                return None
            if not limiter.allow(f"api:{jsonip}", settings.rate_limit_api, 60.0):
                response = jsonify({"error": {"message": "Too many requests. Wait a minute and try again.", "code": "rate_limited"}})
                response.status_code = 429
                response.headers["Retry-After"] = "60"
                return response
        return None

    # -- headers -------------------------------------------------------------

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
        if request.is_secure:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # -- pages ---------------------------------------------------------------

    @app.get("/")
    def index():
        return send_from_directory(static_dir, "index.html", max_age=0)

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(static_dir, "favicon.svg", mimetype="image/svg+xml", max_age=3600)

    @app.get("/api/health")
    def health():
        try:
            get_ffmpeg()
            ffmpeg_ok = True
        except ClipError:
            ffmpeg_ok = False
        transcriber = settings.effective_transcriber
        selector = settings.effective_selector
        return jsonify(
            {
                "ok": ffmpeg_ok,
                "version": __version__,
                "engine": {
                    "transcriber": transcriber,
                    "selector": selector,
                    "localTranscription": transcriber != "groq",
                    "aiRanking": selector == "llm",
                },
                "limits": {
                    "clipSeconds": int(settings.clip_seconds),
                    "clipCount": settings.clip_count,
                    "maxVideoMinutes": settings.max_video_minutes,
                },
            }
        )

    # -- jobs ----------------------------------------------------------------

    @app.post("/api/clips")
    def create_clip():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _api_error("Send a JSON body with a video URL.", "bad_request", 400)
        fmt = str(payload.get("format") or "original").strip().lower()
        if fmt not in {"original", "vertical"}:
            return _api_error("Choose either the original frame or a vertical 9:16 frame.", "bad_format", 400)
        raw_count = payload.get("clipCount")
        if raw_count is None or raw_count == "":
            clip_count = settings.clip_count
        else:
            try:
                clip_count = int(raw_count)
            except (TypeError, ValueError):
                return _api_error("Choose between 1 and 20 clips.", "bad_clip_count", 400)
            if isinstance(raw_count, bool) or clip_count < 1 or clip_count > 20:
                return _api_error("Choose between 1 and 20 clips.", "bad_clip_count", 400)
        try:
            url = normalize_url(payload.get("url"))
        except ClipError as exc:
            return _error_response(exc)

        if not limiter.allow(f"clip:{_client_ip()}", settings.rate_limit_clips, float(settings.rate_limit_window_seconds)):
            response = jsonify({
                "error": {
                    "message": "You've made a lot of clips in a short time. Wait a few minutes and try again.",
                    "code": "rate_limited",
                }
            })
            response.status_code = 429
            response.headers["Retry-After"] = str(settings.rate_limit_window_seconds)
            return response
        if manager.active_count() >= settings.max_active_jobs:
            return _api_error("The server is busy with other clips. Wait a moment and try again.", "server_busy", 429)

        job = manager.create_job(url, fmt, clip_count)
        worker = app.extensions.get("golden30_executor")
        if worker is None:
            manager.fail(job["id"], message="Background workers are disabled on this server.", code="workers_disabled")
            return _api_error("Background workers are disabled on this server.", "workers_disabled", 503)
        try:
            worker.submit(process_job, manager, job["id"], settings)
        except RuntimeError:
            manager.fail(job["id"], message="The server is shutting down. Try again in a moment.", code="shutting_down")
            return _api_error("The server is shutting down. Try again in a moment.", "shutting_down", 503)
        return jsonify({"job": job}), 202

    @app.get("/api/clips/<job_id>")
    def get_clip(job_id: str):
        try:
            return jsonify({"job": manager.get_public(job_id)})
        except ClipError as exc:
            return _error_response(exc)

    def _require_done(job_id: str) -> dict:
        job = manager.get(job_id)
        if job is None:
            raise ClipError("That clip no longer exists. It may have been cleaned up.", code="not_found", status=404)
        if job.get("status") != "done" or not job.get("clip"):
            raise ClipError("This clip isn't ready yet.", code="not_ready", status=409)
        return job

    def _clip_target(job_id: str, number: int, kind: str):
        """Return (job, clip payload, file path) for clip `number` (1-based)."""
        job = _require_done(job_id)
        if number == 1:
            clip = job.get("clip")
            if not isinstance(clip, dict):
                raise ClipError("That clip isn't part of this job.", code="not_found", status=404)
            clip_stem, poster_stem = "clip", "poster"
        else:
            alternatives = job.get("alternatives") or []
            position = number - 2
            if position < 0 or position >= len(alternatives) or not isinstance(alternatives[position], dict):
                raise ClipError("That clip isn't part of this job.", code="not_found", status=404)
            clip = alternatives[position]
            clip_stem, poster_stem = f"clip-{number}", f"poster-{number}"
        path = manager.job_dir(job_id) / (f"{clip_stem}.mp4" if kind == "video" else f"{poster_stem}.jpg")
        if not path.is_file():
            if kind == "video":
                raise ClipError("This clip's video file is missing. Try making the clip again.", code="file_missing", status=404)
            raise ClipError("This clip has no poster image.", code="file_missing", status=404)
        return job, clip, path

    @app.get("/api/clips/<job_id>/clips/<int:number>/video")
    def clip_video(job_id: str, number: int):
        try:
            _job, _clip, path = _clip_target(job_id, number, "video")
        except ClipError as exc:
            return _error_response(exc)
        return send_file(path, mimetype="video/mp4", conditional=True, etag=True, max_age=3600)

    @app.get("/api/clips/<job_id>/clips/<int:number>/poster")
    def clip_poster(job_id: str, number: int):
        try:
            _job, _clip, path = _clip_target(job_id, number, "poster")
        except ClipError as exc:
            return _error_response(exc)
        return send_file(path, mimetype="image/jpeg", conditional=True, etag=True, max_age=3600)

    @app.get("/api/clips/<job_id>/clips/<int:number>/download")
    def clip_download(job_id: str, number: int):
        try:
            job, clip, path = _clip_target(job_id, number, "video")
        except ClipError as exc:
            return _error_response(exc)
        source_title = (job.get("source") or {}).get("title") or "video"
        suffix = "-vertical" if clip.get("vertical") else ""
        label = "clip" if clip.get("isFullVideo") else "30s"
        position = "" if number == 1 else f"-{number}"
        download_name = f"{slugify(source_title, 56)}{suffix}-{label}{position}.mp4"
        return send_file(path, mimetype="video/mp4", as_attachment=True, download_name=download_name, conditional=True, max_age=0)

    # Older jobs stored links without a clip number; these point at clip 1.
    @app.get("/api/clips/<job_id>/video")
    def primary_video(job_id: str):
        return clip_video(job_id, 1)

    @app.get("/api/clips/<job_id>/poster")
    def primary_poster(job_id: str):
        return clip_poster(job_id, 1)

    @app.get("/api/clips/<job_id>/download")
    def primary_download(job_id: str):
        return clip_download(job_id, 1)

    @app.delete("/api/clips/<job_id>")
    def delete_clip(job_id: str):
        try:
            manager.delete_job(job_id)
        except ClipError as exc:
            return _error_response(exc)
        return jsonify({"ok": True})

    # -- errors --------------------------------------------------------------

    @app.errorhandler(404)
    def not_found(_exc):
        if request.path.startswith("/api/"):
            return _api_error("That API route doesn't exist.", "not_found", 404)
        return send_from_directory(static_dir, "index.html", max_age=0), 404

    @app.errorhandler(405)
    def method_not_allowed(_exc):
        if request.path.startswith("/api/"):
            return _api_error("That method isn't allowed on this route.", "method_not_allowed", 405)
        return "Method not allowed", 405

    @app.errorhandler(413)
    def too_large(_exc):
        return _api_error("That request was too large.", "too_large", 413)

    @app.errorhandler(Exception)
    def unexpected_error(exc):
        if isinstance(exc, HTTPException):
            return exc
        log.exception("Unhandled error on %s %s", request.method, request.path)
        if request.path.startswith("/api/"):
            return _api_error("Something unexpected went wrong. Please try again.", "server_error", 500)
        return "Something went wrong.", 500

    return app


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    settings = Settings.from_env()
    app = create_app(settings)
    display_host = "127.0.0.1" if settings.host in {"0.0.0.0", "::"} else settings.host
    url = f"http://{display_host}:{settings.port}"

    transcriber = settings.effective_transcriber
    selector = settings.effective_selector
    transcriber_label = {
        "groq": f"Groq ({settings.groq_whisper_model})",
        "local": f"local Whisper ({settings.whisper_model}, runs on this computer)",
        "off": "off (audio energy only)",
    }.get(transcriber, transcriber)
    selector_label = (
        f"AI ({settings.effective_llm_model})" if selector == "llm" else "on-device highlight scorer"
    )

    print()
    print("  GOLDEN 30  |  one link, one moment, thirty seconds")
    print("  " + "-" * 56)
    print(f"  Open:          {url}")
    print(f"  Listening:     {settings.port}  |  transcription: {transcriber_label}")
    print(f"  Highlighting:  {selector_label}")
    print(f"  Limits:        {settings.max_video_minutes} min per video  |  files kept {settings.cleanup_hours}h")
    if settings.host not in {"127.0.0.1", "localhost", "::1"}:
        print("  Note:          bound beyond localhost - this server has no login. Only share it on a network you trust.")
    print("  Stop:          Ctrl+C")
    print()

    if settings.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    try:
        app.run(host=settings.host, port=settings.port, debug=False, use_reloader=False, threaded=True)
    except OSError as exc:
        print()
        print(f"  Could not start on {display_host}:{settings.port}: {exc}")
        print(f"  Is another app using port {settings.port}? Set a different PORT in .env (for example PORT=3010) and try again.")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
