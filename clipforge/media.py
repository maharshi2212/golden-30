"""Media plumbing: fetch, listen, measure and cut.

Everything here works with a bundled ffmpeg binary (no system install needed),
yt-dlp for fetching and faster-whisper for optional local transcription.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import imageio_ffmpeg
import requests
import yt_dlp
from yt_dlp.utils import DownloadError, download_range_func

from .config import Settings
from .errors import ClipError, TranscriptionError
from .selector import EnergyProfile, Segment
from .utils import clamp, human_duration, truncate_text

log = logging.getLogger(__name__)

ProgressCallback = Callable[[float], None]
StatusCallback = Callable[[str], None]

_PRIVATE_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".lan")
_VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".flv", ".ts", ".3gp", ".avi"}
_AUDIO_SUFFIXES = {".m4a", ".opus", ".ogg", ".mp3", ".aac", ".weba"}
_WHISPER_MODELS: dict[tuple[str, str, str], object] = {}
_WHISPER_LOCK = threading.Lock()

_GROQ_CHUNK_SECONDS = 600
_GROQ_CHUNK_ATTEMPTS = 3


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------


def normalize_url(raw: str) -> str:
    """Validate a user-supplied URL and reject local/private targets.

    Only public http(s) targets are allowed. yt-dlp performs the actual
    network access; this guards against obvious SSRF tricks on a local server.
    """
    if not isinstance(raw, str):
        raise ClipError("Paste a video link first.", code="invalid_url")
    value = raw.strip()
    if not value:
        raise ClipError("Paste a video link first.", code="invalid_url")
    if len(value) > 2048:
        raise ClipError("That link is too long. Try the shorter share link for the video.", code="invalid_url")

    if value.startswith("//"):
        value = "https:" + value
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        if re.match(r"^[\w-]+(?:\.[\w-]+)+(?::\d+)?(?:[/?#]|$)", value):
            value = "https://" + value
        else:
            raise ClipError("That doesn't look like a video link. Paste a full URL starting with https://", code="invalid_url")

    try:
        parsed = urllib.parse.urlsplit(value)
    except ValueError as exc:
        raise ClipError("That link isn't valid. Check it and try again.", code="invalid_url") from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ClipError("Only http:// and https:// links are supported.", code="invalid_url")
    if not parsed.hostname:
        raise ClipError("That link is missing a website address.", code="invalid_url")
    if parsed.username or parsed.password:
        raise ClipError("Links with a username or password in them aren't supported.", code="invalid_url")

    host = parsed.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(_PRIVATE_SUFFIXES):
        raise ClipError("Golden 30 only works with public video links, not local network addresses.", code="invalid_url")

    def _reject_private() -> None:
        raise ClipError("Golden 30 only works with public video links, not local network addresses.", code="invalid_url")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not literal.is_global:
            _reject_private()
    else:
        # Best-effort DNS check: if every address a hostname resolves to is
        # private, refuse it. Unresolvable hosts are left for yt-dlp to report.
        try:
            results = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            resolved = []
            for result in results:
                try:
                    resolved.append(ipaddress.ip_address(result[4][0]))
                except ValueError:
                    continue
            if resolved and all(not address.is_global for address in resolved):
                _reject_private()
        except OSError:
            pass

    return value


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------


def get_ffmpeg() -> str:
    """Path to the bundled ffmpeg executable."""
    try:
        path = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on installation
        raise ClipError(
            "ffmpeg isn't available. Run the setup script again to finish installing dependencies.",
            code="ffmpeg_missing",
            status=500,
            detail=str(exc),
        ) from exc
    if not path or not Path(path).exists():
        raise ClipError(
            "ffmpeg isn't available. Run the setup script again to finish installing dependencies.",
            code="ffmpeg_missing",
            status=500,
        )
    return path


def probe_duration(ffmpeg: str, path: Path) -> float | None:
    """Read a media file's duration from ffmpeg's banner output."""
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=40,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _find_source_file(job_dir: Path, suffixes: set[str]) -> Path | None:
    candidates = [
        path
        for path in job_dir.glob("source.*")
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_size)


def _find_downloaded_file(job_dir: Path) -> Path | None:
    return _find_source_file(job_dir, _VIDEO_SUFFIXES)


def _js_runtime_options() -> dict:
    """Let yt-dlp use an installed JavaScript runtime to solve YouTube challenges.

    yt-dlp 2026 only enables Deno by default. Most machines have Node.js instead,
    and recent YouTube extraction is much more reliable with one of the two.
    """
    runtimes: dict[str, dict] = {}
    for name in ("deno", "node"):
        if shutil.which(name):
            runtimes[name] = {}
    if not runtimes:
        return {}
    # The official EJS challenge-solver script (fetched and cached by yt-dlp)
    # removes the "n challenge solving failed" warnings and the intermittent
    # 403s that come with them. yt-dlp degrades gracefully if GitHub is blocked.
    return {"js_runtimes": runtimes, "remote_components": {"ejs:github"}}


def _is_youtube_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in {"youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"} or host.endswith(".youtube.com")


# YouTube player clients tried in order when one is stopped by a bot check.
# Datacenter IPs (cloud hosts) often get "Sign in to confirm you're not a bot"
# from the default web client; the app clients below usually still work.
_YOUTUBE_CLIENT_FALLBACKS: tuple[str | None, ...] = (
    None,
    "android_vr",
    "tv",
    "web_safari",
    "ios",
    "mweb",
    "web_embedded",
    "android",
)


def _client_options(client: str | None) -> dict:
    if not client:
        return {}
    return {"extractor_args": {"youtube": {"player_client": [client]}}}


def _is_bot_check_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return (
        "sign in to confirm" in low
        or "not a bot" in low
        or "confirm you’re not a bot" in low
        or "confirm you're not a bot" in low
    )


def _is_transient_download_error(exc: Exception) -> bool:
    low = str(exc).lower()
    if "sign in to confirm" in low or "not a bot" in low or "max-filesize" in low:
        return False
    needles = (
        "http error 403", "http error 429", "http error 500", "http error 502", "http error 503",
        "http error 504", "timed out", "timeout", "connection reset", "temporarily unavailable",
    )
    return any(needle in low for needle in needles)


def _remove_source_files(job_dir: Path) -> None:
    for stale in job_dir.glob("source.*"):
        try:
            if stale.is_file():
                stale.unlink()
        except OSError:
            pass


def _friendly_download_error(exc: Exception, url: str, settings: Settings) -> ClipError:
    text = str(exc)
    low = text.lower()

    def err(message: str, code: str, status: int = 422) -> ClipError:
        return ClipError(message, code=code, status=status, detail=text[:1200])

    if "sign in to confirm" in low or "not a bot" in low or "confirm you’re not a bot" in low or "confirm you're not a bot" in low:
        return err(
            "YouTube asked for a sign-in check on this download. Wait a minute and try again, or try another public link.",
            "bot_check",
        )
    if "private video" in low:
        return err("This video is private, so Golden 30 can't fetch it. Try a public link.", "private_video")
    if "age" in low and ("restricted" in low or "confirm your age" in low or "inappropriate" in low):
        return err("This video is age-restricted, so Golden 30 can't fetch it without a signed-in session.", "age_restricted")
    if "members-only" in low or "members only" in low or "join this channel" in low:
        return err("This video is only available to channel members, so it can't be fetched.", "members_only")
    if "live event" in low or "will begin" in low or "premieres in" in low or "is_upcoming" in low:
        return err("This is an upcoming or live broadcast. Try again once the video has finished.", "not_ready")
    if "unsupported url" in low:
        return err(
            "That link isn't a video page or direct video file Golden 30 can read. Try a YouTube link or a direct .mp4/.mov/.webm URL.",
            "unsupported_url",
        )
    if "requested format is not available" in low:
        return err("Golden 30 couldn't find a downloadable video format for this link. Try another link.", "format_unavailable")
    if "file is larger than max-filesize" in low or "max-filesize" in low:
        return err(
            f"This video is larger than the {settings.max_download_mb} MB download limit. Try a shorter video.",
            "too_large",
        )
    if "http error 404" in low or "status code 404" in low:
        return err("That video couldn't be found (404). Check the link and try again.", "not_found")
    if "http error 403" in low or "status code 403" in low:
        return err(
            "The site refused the download (403). If this is YouTube, make sure Node.js is installed and try again; "
            "otherwise the link may be expired or region-locked.",
            "forbidden",
        )
    if "timed out" in low or "timeout" in low:
        return err("The download timed out. Check your connection and try again.", "timeout", 504)
    if "unable to download webpage" in low or "urlopen error" in low or "connection" in low or "name or service not known" in low:
        return err("Golden 30 couldn't reach that link. Check the URL and your internet connection, then try again.", "network_error", 502)
    return err(
        "Golden 30 couldn't fetch that video. Make sure the link is public and points to a video, then try again.",
        "download_failed",
    )


class _YdlLogger:
    """Send yt-dlp's own chatter to our logger instead of stdout/stderr."""

    def debug(self, message: str) -> None:
        log.debug("yt-dlp: %s", message)

    def info(self, message: str) -> None:
        log.debug("yt-dlp: %s", message)

    def warning(self, message: str) -> None:
        log.info("yt-dlp warning: %s", message)

    def error(self, message: str) -> None:
        log.info("yt-dlp error: %s", message)


def _video_format(settings: Settings) -> str:
    """Format list for full or partial video downloads (best picture up to 4K + m4a audio)."""
    h = settings.max_video_height
    return (
        f"bv*[height<={h}]+ba[ext=m4a]/"
        f"bv*[height<={h}]+ba/"
        f"bv*[width<={h}]+ba[ext=m4a]/"
        f"bv*[width<={h}]+ba/"
        f"b[height<={h}][ext=mp4]/"
        f"b[height<={h}]/"
        f"bv*+ba/b"
    )


def _extract_metadata(url: str, settings: Settings, ffmpeg: str) -> tuple[dict, dict]:
    """Read the link's metadata without downloading. Returns (meta, shared options)."""
    common = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 25,
        "extractor_retries": 2,
        "ffmpeg_location": ffmpeg,
        "logger": _YdlLogger(),
        **_js_runtime_options(),
    }
    if settings.cookies_file and Path(settings.cookies_file).is_file():
        common["cookiefile"] = settings.cookies_file

    clients = _YOUTUBE_CLIENT_FALLBACKS if _is_youtube_url(url) and "cookiefile" not in common else (None,)
    meta = None
    last_exc: Exception | None = None
    for client in clients:
        attempt_opts = {**common, **_client_options(client)}
        try:
            with yt_dlp.YoutubeDL(attempt_opts) as ydl:
                meta = ydl.extract_info(url, download=False)
            if client:
                log.info("YouTube client %s worked for %s", client, url)
                common.update(_client_options(client))
                if isinstance(meta, dict):
                    meta["_g30_client"] = client
            break
        except Exception as exc:  # DownloadError or network error
            last_exc = exc
            if client != clients[-1] and _is_bot_check_error(exc):
                log.info("YouTube client %s hit a bot check, trying next", client or "default")
                continue
            raise _friendly_download_error(exc, url, settings) from exc
    if meta is None and last_exc is not None:
        raise _friendly_download_error(last_exc, url, settings) from last_exc

    if not isinstance(meta, dict):
        raise ClipError("That link didn't return a video Golden 30 can work with.", code="no_video")

    if meta.get("_type") in {"playlist", "multi_video"}:
        entries = list(meta.get("entries") or [])
        entries = [entry for entry in entries if isinstance(entry, dict)]
        if not entries:
            raise ClipError("That link doesn't contain a playable video.", code="no_video")
        meta = entries[0]

    live_status = str(meta.get("live_status") or "").lower()
    if meta.get("is_live") or live_status in {"is_live", "is_upcoming"}:
        raise ClipError(
            "This is a live or upcoming broadcast. Golden 30 needs a finished video.",
            code="not_ready",
            status=422,
        )

    duration = float(meta.get("duration") or 0.0)
    if duration and duration > settings.max_duration_seconds:
        raise ClipError(
            f"This video is {human_duration(duration)} long. Golden 30 currently handles videos up to "
            f"{settings.max_video_minutes} minutes. Try a shorter link.",
            code="too_long",
            status=422,
        )
    return meta, common


def download_video(
    url: str,
    job_dir: Path,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
) -> tuple[Path, dict]:
    """Fetch the video and return (file path, clean source metadata)."""
    job_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg()
    meta, common = _extract_metadata(url, settings, ffmpeg)
    duration = float(meta.get("duration") or 0.0)
    _remove_source_files(job_dir)

    state = {"last_fraction": -1.0, "last_time": 0.0}

    def hook(status: dict) -> None:
        if not on_progress or status.get("status") != "downloading":
            return
        total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
        if not total:
            return
        fraction = clamp(float(status.get("downloaded_bytes") or 0) / float(total), 0.0, 1.0)
        now = time.monotonic()
        if fraction - state["last_fraction"] >= 0.01 or now - state["last_time"] >= 0.7 or fraction >= 1.0:
            state["last_fraction"] = fraction
            state["last_time"] = now
            on_progress(fraction)

    download_opts = {
        **common,
        "skip_download": False,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # Fetch the best picture up to the 4K cap so clips come out in 4K.
        # The width-based fallbacks pick up portrait sources (e.g. 2160x3840).
        "format": _video_format(settings),
        "merge_output_format": "mp4",
        "outtmpl": str(job_dir / "source.%(ext)s"),
        "ffmpeg_location": ffmpeg,
        "overwrites": True,
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": 4,
        "max_filesize": settings.max_download_bytes,
        "windowsfilenames": True,
        "restrictfilenames": True,
        "progress_hooks": [hook],
        "logger": _YdlLogger(),
    }
    if settings.cookies_file and Path(settings.cookies_file).is_file():
        download_opts["cookiefile"] = settings.cookies_file

    final = None
    for attempt in range(3):
        if attempt > 0:
            _remove_source_files(job_dir)
            time.sleep(1.2 * attempt)
        try:
            with yt_dlp.YoutubeDL(download_opts) as ydl:
                final = ydl.extract_info(url, download=True)
            break
        except DownloadError as exc:
            if attempt < 2 and _is_transient_download_error(exc):
                log.warning("Transient download error (attempt %d/3), retrying: %s", attempt + 1, str(exc)[:200])
                continue
            raise _friendly_download_error(exc, url, settings) from exc
        except Exception as exc:
            raise _friendly_download_error(exc, url, settings) from exc
    if final is None:
        raise ClipError("Golden 30 couldn't fetch that video. Please try again.", code="download_failed", status=502)

    path = _find_downloaded_file(job_dir)
    if not path:
        raise ClipError(
            "The download finished but no video file was found. Try again, or try a different link.",
            code="no_file",
            status=502,
        )
    if on_progress:
        on_progress(1.0)

    info = final if isinstance(final, dict) else meta
    if info.get("_type") in {"playlist", "multi_video"}:
        info = meta
    duration = duration or float(info.get("duration") or 0.0) or float(probe_duration(ffmpeg, path) or 0.0)
    if duration > settings.max_duration_seconds + 1:
        raise ClipError(
            f"This video is {human_duration(duration)} long. Golden 30 currently handles videos up to "
            f"{settings.max_video_minutes} minutes. Try a shorter link.",
            code="too_long",
            status=422,
        )

    source = {
        "title": truncate_text(str(info.get("title") or meta.get("title") or "Untitled video"), 160),
        "uploader": truncate_text(str(info.get("uploader") or info.get("channel") or meta.get("uploader") or ""), 100),
        "duration": round(duration, 2),
        "webpageUrl": str(meta.get("webpage_url") or url),
    }
    return path, source


def download_audio(
    url: str,
    job_dir: Path,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
) -> tuple[Path, dict, bool, dict]:
    """Fetch only the sound track, which is small and quick.

    Returns (path, source, has_video, meta). When the link has no sound-only
    stream (a direct .mp4 link, for example) the whole file is fetched and
    has_video is True, so the caller can cut straight from it. `meta` is the
    link's metadata, reused later to fetch just the chosen video parts.
    """
    job_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg()
    meta, common = _extract_metadata(url, settings, ffmpeg)
    duration = float(meta.get("duration") or 0.0)
    _remove_source_files(job_dir)

    state = {"last_fraction": -1.0, "last_time": 0.0}

    def hook(status: dict) -> None:
        if not on_progress or status.get("status") != "downloading":
            return
        total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
        if not total:
            return
        fraction = clamp(float(status.get("downloaded_bytes") or 0) / float(total), 0.0, 1.0)
        now = time.monotonic()
        if fraction - state["last_fraction"] >= 0.01 or now - state["last_time"] >= 0.7 or fraction >= 1.0:
            state["last_fraction"] = fraction
            state["last_time"] = now
            on_progress(fraction)

    audio_opts = {
        **common,
        "skip_download": False,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # A light m4a track is plenty for speech recognition and downloads
        # in seconds even for hour-long videos.
        "format": "ba[ext=m4a][abr<=64]/ba[ext=m4a]/ba",
        "outtmpl": str(job_dir / "source.%(ext)s"),
        "ffmpeg_location": ffmpeg,
        "overwrites": True,
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": 4,
        "max_filesize": settings.max_download_bytes,
        "windowsfilenames": True,
        "restrictfilenames": True,
        "progress_hooks": [hook],
        "logger": _YdlLogger(),
    }
    if settings.cookies_file and Path(settings.cookies_file).is_file():
        audio_opts["cookiefile"] = settings.cookies_file

    try:
        with yt_dlp.YoutubeDL(audio_opts) as ydl:
            final = ydl.extract_info(url, download=True)
    except DownloadError as exc:
        if "requested format is not available" in str(exc).lower():
            log.info("No audio-only stream for %s; fetching the whole file instead.", url)
            _remove_source_files(job_dir)
            video_path, source = download_video(url, job_dir, settings, on_progress)
            return video_path, source, True, meta
        raise _friendly_download_error(exc, url, settings) from exc
    except Exception as exc:
        raise _friendly_download_error(exc, url, settings) from exc

    path = _find_source_file(job_dir, _AUDIO_SUFFIXES | _VIDEO_SUFFIXES)
    if not path:
        raise ClipError(
            "The download finished but no media file was found. Try again, or try a different link.",
            code="no_file",
            status=502,
        )
    if on_progress:
        on_progress(1.0)

    info = final if isinstance(final, dict) else meta
    if info.get("_type") in {"playlist", "multi_video"}:
        info = meta
    requested = (info.get("requested_downloads") or [{}])[0] if isinstance(info, dict) else {}
    has_video = str(requested.get("vcodec") or "none").lower() not in {"none", ""} or path.suffix.lower() in _VIDEO_SUFFIXES
    duration = duration or float(info.get("duration") or 0.0) or float(probe_duration(ffmpeg, path) or 0.0)
    source = {
        "title": truncate_text(str(info.get("title") or meta.get("title") or "Untitled video"), 160),
        "uploader": truncate_text(str(info.get("uploader") or info.get("channel") or meta.get("uploader") or ""), 100),
        "duration": round(max(0.0, duration), 2),
        "webpageUrl": str(meta.get("webpage_url") or url),
    }
    return path, source, has_video, meta


def _find_ffmpeg_tools_dir() -> str | None:
    """Folder that holds real ffmpeg and ffprobe binaries, or None.

    yt-dlp needs both tools to fetch only a part of a video. The bundled
    imageio-ffmpeg build has ffmpeg only, so look for a system pair.
    """
    candidates: list[Path] = []
    for name in ("ffmpeg", "ffprobe"):
        found = shutil.which(name)
        if not found:
            continue
        path = Path(found)
        if path.suffix.lower() in {".cmd", ".bat"}:
            # A small wrapper script (some app launchers do this): read the
            # real binary path from it.
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            match = re.search(r"[A-Za-z]:[\\/][^\r\n\"']*?[\\/]ffmpeg\.exe", text, re.IGNORECASE)
            if match:
                candidates.append(Path(match.group(0)).parent)
        else:
            candidates.append(path.parent)
    suffix = ".exe" if os.name == "nt" else ""
    for folder in candidates:
        if (folder / f"ffmpeg{suffix}").is_file() and (folder / f"ffprobe{suffix}").is_file():
            return str(folder)
    return None


def download_sections(
    url: str,
    job_dir: Path,
    ranges: list[tuple[float, float]],
    settings: Settings,
    *,
    info: dict | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[tuple[Path, float]]:
    """Fetch only the requested time ranges of the video, a few at a time.

    Returns a list of (file path, range start) pairs, one per range, so the
    rest of the video never has to be downloaded. Pass `info` (the link's
    metadata from an earlier yt-dlp call) to skip extracting the link again.
    """
    tools_dir = _find_ffmpeg_tools_dir()
    if tools_dir is None:
        raise ClipError(
            "Fetching only parts of a video needs ffmpeg and ffprobe on this computer.",
            code="sections_unavailable",
            status=500,
        )
    ffmpeg = get_ffmpeg()
    source_info = info if isinstance(info, dict) and info.get("formats") else None
    if source_info is None:
        source_info, _common = _extract_metadata(url, settings, ffmpeg)
    chosen_extractor_args = {}
    if isinstance(info, dict) and info.get("_g30_client"):
        # Reuse the YouTube client that worked during metadata extraction.
        chosen_extractor_args = _client_options(info["_g30_client"])

    total = max(1, len(ranges))
    for index in range(len(ranges)):
        for stale in job_dir.glob(f"section-{index + 1}.*"):
            try:
                if stale.is_file():
                    stale.unlink()
            except OSError:
                pass

    def fetch(index: int) -> tuple[Path, float]:
        start, end = ranges[index]
        number = index + 1
        opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "noprogress": True,
            "socket_timeout": 25,
            "extractor_retries": 2,
            "ffmpeg_location": tools_dir,
            "format": _video_format(settings),
            "merge_output_format": "mp4",
            "outtmpl": str(job_dir / f"section-{number}.%(ext)s"),
            "download_ranges": download_range_func(None, [(float(start), float(end))]),
            "force_keyframes_at_cuts": False,
            "overwrites": True,
            "retries": 3,
            "fragment_retries": 3,
            "windowsfilenames": True,
            "restrictfilenames": True,
            "logger": _YdlLogger(),
            **_js_runtime_options(),
            **chosen_extractor_args,
        }
        if settings.cookies_file and Path(settings.cookies_file).is_file():
            opts["cookiefile"] = settings.cookies_file
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.process_ie_result(copy.deepcopy(source_info), download=True)
        except Exception as exc:
            detail = str(exc)[:600]
            log.warning("Section %d (%s-%ss) failed: %s", number, start, end, detail)
            raise ClipError(
                "Golden 30 couldn't fetch this part of the video.",
                code="section_failed",
                status=502,
                detail=detail,
            ) from exc
        candidates = [
            path
            for path in job_dir.glob(f"section-{number}.*")
            if path.is_file() and path.suffix.lower() in (_VIDEO_SUFFIXES | _AUDIO_SUFFIXES)
        ]
        if not candidates:
            raise ClipError(
                "Golden 30 couldn't fetch this part of the video.",
                code="section_failed",
                status=502,
                detail="no section file after download",
            )
        return max(candidates, key=lambda path: path.stat().st_size), float(start)

    results: list[tuple[Path, float]] = [None] * len(ranges)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=max(1, min(3, total))) as pool:
        futures = {pool.submit(fetch, index): index for index in range(len(ranges))}
        done_count = 0
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            done_count += 1
            if on_progress:
                on_progress(done_count / total)
    return results


# ---------------------------------------------------------------------------
# Audio + transcription
# ---------------------------------------------------------------------------


def extract_audio(ffmpeg: str, video_path: Path, out_wav: Path) -> Path | None:
    """Extract 16 kHz mono PCM audio. Returns None when the video has no audio."""
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(out_wav),
            ],
            capture_output=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired as exc:
        raise ClipError("Pulling the audio out of this video took too long. Try a shorter video.", code="audio_timeout", status=504) from exc
    except OSError as exc:
        raise ClipError("Something went wrong reading this video's audio.", code="audio_failed", status=500, detail=str(exc)) from exc
    if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size < 4096:
        log.info("No usable audio in %s: %s", video_path.name, (proc.stderr or b"")[-500:])
        return None
    return out_wav


def extract_energy_profile(ffmpeg: str, wav_path: Path) -> EnergyProfile | None:
    """Compute one normalised loudness sample per second for highlight scoring."""
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(wav_path),
                "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
            ],
            capture_output=True,
            timeout=240,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.info("Energy analysis skipped: %s", exc)
        return None
    raw = proc.stdout or b""
    samples_per_second = 8000
    if proc.returncode != 0 or len(raw) < samples_per_second * 2:
        return None
    try:
        import numpy as np

        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        seconds = samples.size // samples_per_second
        if seconds < 1:
            return None
        frames = samples[: seconds * samples_per_second].reshape(seconds, samples_per_second)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        low, high = np.percentile(rms, [10, 90])
        if high - low < 0.012:
            return EnergyProfile(tuple(0.0 for _ in range(seconds)), 1.0, False)
        normalised = np.clip((rms - low) / (high - low), 0.0, 1.0)
        return EnergyProfile(tuple(round(float(value), 4) for value in normalised), 1.0, True)
    except Exception as exc:  # pragma: no cover - defensive around numpy
        log.info("Energy analysis failed: %s", exc)
        return None


def transcribe_local(
    wav_path: Path,
    duration: float,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
    on_status: StatusCallback | None = None,
    windows: list[tuple[float, float]] | None = None,
) -> tuple[list[Segment], str | None]:
    """Transcribe with faster-whisper on this machine.

    When `windows` is given, only those (start, end) seconds are listened to,
    which keeps long videos fast.
    """
    key = (settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
    model = _WHISPER_MODELS.get(key)
    if model is None:
        if on_status:
            on_status(f"Loading the {settings.whisper_model} speech model (the first run downloads it)…")
        with _WHISPER_LOCK:
            model = _WHISPER_MODELS.get(key)
            if model is None:
                try:
                    from faster_whisper import WhisperModel
                except Exception as exc:  # pragma: no cover - depends on installation
                    raise TranscriptionError(
                        "Local transcription isn't installed. Re-run the setup script, or add a GROQ_API_KEY to .env.",
                        code="local_transcriber_missing",
                        detail=str(exc),
                    ) from exc
                try:
                    model = WhisperModel(
                        settings.whisper_model,
                        device=settings.whisper_device,
                        compute_type=settings.whisper_compute_type,
                    )
                except Exception as exc:
                    raise TranscriptionError(
                        "Golden 30 couldn't load the local speech model. Check your connection and try again, "
                        "or add a GROQ_API_KEY to .env for cloud transcription.",
                        code="whisper_load_failed",
                        detail=str(exc),
                    ) from exc
                _WHISPER_MODELS[key] = model
        if on_status:
            on_status("Listening for the words that matter…")

    segments: list[Segment] = []
    language: str | None = None
    try:
        # We already have 16 kHz mono PCM from ffmpeg, so hand faster-whisper a
        # float32 array directly. This skips its PyAV-based file decoder (which
        # has had breaking API changes between PyAV releases) and is faster.
        import numpy as np
        import wave

        with wave.open(str(wav_path), "rb") as wav_file:
            if wav_file.getnchannels() != 1 or wav_file.getframerate() != 16000 or wav_file.getsampwidth() != 2:
                raise TranscriptionError(
                    "The extracted audio wasn't in the expected format. Try the link again.",
                    code="audio_format",
                )
            pcm = wav_file.readframes(wav_file.getnframes())
        audio_array = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio_array.size == 0:
            raise TranscriptionError("The extracted audio was empty.", code="audio_empty")

        total_seconds = audio_array.size / 16000.0
        pieces: list[tuple[float, float]] = [(0.0, total_seconds)]
        if windows:
            selected = [
                (max(0.0, float(start)), min(total_seconds, float(end)))
                for start, end in windows
                if float(end) > float(start) + 0.2
            ]
            if selected:
                pieces = selected
        piece_count = len(pieces)
        for piece_index, (piece_start, piece_end) in enumerate(pieces):
            first = int(piece_start * 16000)
            last = min(audio_array.size, int(piece_end * 16000))
            piece = audio_array[first:last].copy()
            if piece.size < 1600:
                if on_progress:
                    on_progress(clamp((piece_index + 1) / piece_count, 0.0, 1.0))
                continue
            # Greedy decoding (beam_size=1) is about twice as fast as the
            # default beam search and picks the same moments in practice.
            segment_iter, info = model.transcribe(
                piece,
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                condition_on_previous_text=False,
            )
            if language is None:
                language = getattr(info, "language", None)
            piece_len = max(0.1, piece_end - piece_start)
            for segment in segment_iter:
                text = re.sub(r"\s+", " ", (segment.text or "")).strip()
                if text:
                    segments.append(
                        Segment(
                            round(piece_start + float(segment.start), 3),
                            round(piece_start + float(segment.end), 3),
                            text,
                        )
                    )
                if on_progress:
                    done = (piece_index + clamp(float(segment.end) / piece_len, 0.0, 1.0)) / piece_count
                    on_progress(clamp(done, 0.0, 1.0))
            if on_progress:
                on_progress(clamp((piece_index + 1) / piece_count, 0.0, 1.0))
    except Exception as exc:
        raise TranscriptionError(
            "Local transcription failed on this video. Try again, or add a GROQ_API_KEY to .env for cloud transcription.",
            code="local_transcription_failed",
            detail=str(exc),
        ) from exc
    if on_progress:
        on_progress(1.0)
    return segments, language


def release_whisper_models() -> None:
    """Unload cached Whisper models so their memory can be reused."""
    import gc

    with _WHISPER_LOCK:
        _WHISPER_MODELS.clear()
    gc.collect()


def transcribe_groq(
    ffmpeg: str,
    wav_path: Path,
    duration: float,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
    on_status: StatusCallback | None = None,
) -> tuple[list[Segment], str | None]:
    """Transcribe with Groq's Whisper endpoint, chunked to stay under upload limits."""
    endpoint = settings.groq_base_url.rstrip("/") + "/audio/transcriptions"
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    total_duration = max(1.0, float(duration))
    chunk_len = float(_GROQ_CHUNK_SECONDS)
    chunk_count = max(1, int(math.ceil(total_duration / chunk_len)))
    segments: list[Segment] = []
    language: str | None = None
    work_dir = wav_path.parent

    try:
        for index in range(chunk_count):
            offset = index * chunk_len
            remaining = total_duration - offset
            if remaining <= 0.25:
                break
            this_len = min(chunk_len, remaining)
            if on_status:
                if chunk_count > 1:
                    on_status(f"Transcribing with Groq ({index + 1} of {chunk_count})…")
                else:
                    on_status("Transcribing with Groq…")
            chunk_path = work_dir / f"groq_chunk_{index:03d}.mp3"
            try:
                cut = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-ss", f"{offset:.3f}", "-t", f"{this_len:.3f}", "-i", str(wav_path),
                        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(chunk_path),
                    ],
                    capture_output=True,
                    timeout=300,
                )
            except subprocess.TimeoutExpired as exc:
                raise TranscriptionError("Preparing audio for Groq took too long.", code="audio_chunk_timeout", detail=str(exc)) from exc
            if cut.returncode != 0 or not chunk_path.exists():
                raise TranscriptionError(
                    "Golden 30 couldn't prepare the audio for Groq.",
                    code="audio_chunk_failed",
                    detail=(cut.stderr or b"")[-500:].decode("utf-8", "replace"),
                )

            data = None
            last_error = ""
            for attempt in range(_GROQ_CHUNK_ATTEMPTS):
                try:
                    with chunk_path.open("rb") as handle:
                        response = requests.post(
                            endpoint,
                            headers=headers,
                            files={"file": ("audio.mp3", handle, "audio/mpeg")},
                            data={
                                "model": settings.groq_whisper_model,
                                "response_format": "verbose_json",
                                "temperature": "0",
                                "timestamp_granularities[]": "segment",
                            },
                            timeout=(15, 420),
                        )
                except requests.RequestException as exc:
                    last_error = str(exc)
                    if attempt + 1 < _GROQ_CHUNK_ATTEMPTS:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise TranscriptionError(
                        "Golden 30 couldn't reach Groq for transcription.", code="groq_unreachable", detail=last_error
                    ) from exc

                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise TranscriptionError(
                            "Groq returned an unexpected transcription response.",
                            code="groq_bad_response",
                            detail=response.text[:500],
                        ) from exc
                    break

                last_error = f"HTTP {response.status_code}: {response.text[:600]}"
                if response.status_code in {429, 500, 502, 503, 504} and attempt + 1 < _GROQ_CHUNK_ATTEMPTS:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else 3.0 * (attempt + 1)
                    except ValueError:
                        delay = 3.0 * (attempt + 1)
                    time.sleep(clamp(delay, 1.0, 15.0))
                    continue
                break

            if data is None:
                status = None
                match = re.search(r"HTTP (\d{3})", last_error)
                if match:
                    status = int(match.group(1))
                if status in {401, 403}:
                    message = "Groq rejected the API key. Check GROQ_API_KEY in .env, or set TRANSCRIBER=local."
                    code = "groq_auth"
                elif status == 413:
                    message = "The audio was too large for Groq's transcription endpoint."
                    code = "groq_too_large"
                elif status == 429:
                    message = "Groq's rate limit was reached. Wait a moment and try again, or use local transcription."
                    code = "groq_rate_limit"
                elif status and status >= 500:
                    message = "Groq's transcription service is temporarily unavailable."
                    code = "groq_unavailable"
                else:
                    message = "Groq couldn't transcribe this audio."
                    code = "groq_failed"
                raise TranscriptionError(message, code=code, detail=last_error)

            chunk_duration = float(data.get("duration") or this_len) if isinstance(data, dict) else this_len
            if language is None and isinstance(data, dict):
                raw_language = data.get("language")
                if isinstance(raw_language, str) and raw_language.strip():
                    language = raw_language.strip()
            raw_segments = data.get("segments") if isinstance(data, dict) else None
            added = 0
            if isinstance(raw_segments, list):
                for item in raw_segments:
                    if not isinstance(item, dict):
                        continue
                    text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
                    if not text:
                        continue
                    try:
                        seg_start = offset + float(item.get("start") or 0.0)
                        seg_end = offset + float(item.get("end") or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if seg_end <= seg_start:
                        seg_end = seg_start + 0.5
                    segments.append(Segment(seg_start, seg_end, text))
                    added += 1
            if added == 0 and isinstance(data, dict):
                text = re.sub(r"\s+", " ", str(data.get("text") or "")).strip()
                if text:
                    segments.append(Segment(offset, min(total_duration, offset + chunk_duration), text))
            if on_progress:
                on_progress(clamp((index + 1) / chunk_count, 0.0, 1.0))
            try:
                chunk_path.unlink()
            except OSError:
                pass
    finally:
        for chunk_path in work_dir.glob("groq_chunk_*.mp3"):
            try:
                chunk_path.unlink()
            except OSError:
                pass

    return segments, language


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass
class RenderResult:
    clip_path: Path
    poster_path: Path | None
    duration: float


def render_clip(
    ffmpeg: str,
    video_path: Path,
    out_path: Path,
    start: float,
    duration: float,
    *,
    vertical: bool = False,
    poster_path: Path | None = None,
    height: int = 2160,
) -> RenderResult:
    """Cut a frame-accurate, re-encoded MP4 and a poster frame.

    Files are written to temporary names first and only swapped into place once
    ffmpeg succeeds, so a failed re-cut never breaks the clip already on screen.
    """
    if duration <= 0.2:
        raise ClipError("That moment is too short to cut. Try another link.", code="clip_too_short", status=422)
    start = max(0.0, float(start))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_clip = out_path.with_name(out_path.stem + ".next" + out_path.suffix)

    # Clips are delivered in 4K by default: 2160 tall for the original frame,
    # 2160x3840 for the vertical 9:16 frame. CLIP_HEIGHT lowers this.
    height = max(360, min(2160, int(height)))
    if vertical:
        v_height = max(640, int(round(height * 16 / 9 / 2)) * 2)
        video_filter = (
            f"scale={height}:{v_height}:force_original_aspect_ratio=increase,"
            f"crop={height}:{v_height},setsar=1"
        )
    else:
        video_filter = f"scale=-2:{height},setsar=1"

    def build_command(encoder_args: list[str]) -> list[str]:
        return [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{start:.3f}", "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", video_filter,
            *encoder_args, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ac", "2",
            "-movflags", "+faststart", "-avoid_negative_ts", "make_zero",
            str(tmp_clip),
        ]

    software_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    if height < 2160:
        software_args += ["-threads", "2"]
    fast_args = _hardware_video_args(ffmpeg)
    encoder_options = [fast_args, software_args] if fast_args else [software_args]
    detail = ""
    rendered = False
    for index, encoder_args in enumerate(encoder_options):
        if index > 0 or tmp_clip.exists():
            _safe_unlink(tmp_clip)
        try:
            proc = subprocess.run(build_command(encoder_args), capture_output=True, timeout=600)
        except subprocess.TimeoutExpired as exc:
            _safe_unlink(tmp_clip)
            raise ClipError("Cutting this clip took too long. Try a shorter or lower-resolution video.", code="render_timeout", status=504) from exc
        except OSError as exc:
            _safe_unlink(tmp_clip)
            raise ClipError("Something went wrong while cutting the clip.", code="render_failed", status=500, detail=str(exc)) from exc
        if proc.returncode == 0 and tmp_clip.exists() and tmp_clip.stat().st_size >= 1024:
            rendered = True
            break
        detail = (proc.stderr or b"")[-1200:].decode("utf-8", "replace")
        if encoder_args is not software_args:
            # A hardware encoder can fail when the graphics driver is busy.
            # Fall back to the software encoder instead of failing the clip.
            log.warning("Hardware render failed, retrying in software: %s", detail[-300:])
            _safe_unlink(tmp_clip)
            continue
        break

    if not rendered:
        _safe_unlink(tmp_clip)
        log.error("ffmpeg render failed: %s", detail)
        raise ClipError(
            "Golden 30 couldn't cut this clip. The video may use an unsupported format. Try another link.",
            code="render_failed",
            status=500,
            detail=detail,
        )

    actual = float(probe_duration(ffmpeg, tmp_clip) or duration)
    tmp_clip.replace(out_path)

    final_poster: Path | None = None
    if poster_path is not None:
        tmp_poster = poster_path.with_name(poster_path.stem + ".next" + poster_path.suffix)
        poster_at = min(max(0.0, actual * 0.12), max(0.0, actual - 0.5), 1.5)
        try:
            poster_proc = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-ss", f"{poster_at:.3f}", "-i", str(out_path),
                    "-frames:v", "1", "-update", "1", "-q:v", "2", str(tmp_poster),
                ],
                capture_output=True,
                timeout=60,
            )
            if poster_proc.returncode == 0 and tmp_poster.exists() and tmp_poster.stat().st_size > 512:
                tmp_poster.replace(poster_path)
                final_poster = poster_path
            else:
                _safe_unlink(tmp_poster)
        except (OSError, subprocess.TimeoutExpired):
            _safe_unlink(tmp_poster)

    return RenderResult(clip_path=out_path, poster_path=final_poster, duration=actual)


_HARDWARE_ENCODERS: dict[str, list[str]] = {}
_HARDWARE_ENCODER_LOCK = threading.Lock()


def _hardware_video_args(ffmpeg: str) -> list[str]:
    """Return video encoder args for a working hardware encoder, or [].

    Encoding 4K in software is slow. Intel Quick Sync, NVIDIA NVENC and AMD
    AMF are several times faster when the machine has one. Each one is probed
    once per process with a tiny test file, and the result is cached.
    """
    cached = _HARDWARE_ENCODERS.get(ffmpeg)
    if cached is not None:
        return cached
    with _HARDWARE_ENCODER_LOCK:
        cached = _HARDWARE_ENCODERS.get(ffmpeg)
        if cached is not None:
            return cached
        candidates = (
            ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "25"],
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22"],
            ["-c:v", "h264_amf", "-quality", "speed"],
        )
        chosen: list[str] = []
        probe = Path(tempfile.gettempdir()) / f"golden30_encoder_probe_{os.getpid()}.mp4"
        try:
            for args in candidates:
                try:
                    _safe_unlink(probe)
                    proc = subprocess.run(
                        [
                            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=0.3",
                            "-pix_fmt", "yuv420p", *args, str(probe),
                        ],
                        capture_output=True,
                        timeout=20,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    continue
                if proc.returncode == 0 and probe.exists() and probe.stat().st_size > 1024:
                    chosen = list(args)
                    break
        finally:
            _safe_unlink(probe)
        _HARDWARE_ENCODERS[ffmpeg] = chosen
        if chosen:
            log.info("Using hardware video encoder: %s", chosen[1])
        return chosen


def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def remove_job_files(job_dir: Path) -> None:
    shutil.rmtree(job_dir, ignore_errors=True)


def read_media_error_detail(exc: Exception) -> str:
    """Best-effort compact detail for logs."""
    return str(exc)[:600]
