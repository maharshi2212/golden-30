"""End-to-end orchestration for one clip job."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import Settings
from .errors import ClipError, TranscriptionError
from .jobs import JobManager
from .media import (
    download_audio,
    download_sections,
    download_video,
    extract_audio,
    extract_energy_profile,
    get_ffmpeg,
    probe_duration,
    release_whisper_models,
    render_clip,
    transcribe_groq,
    transcribe_local,
)
from .selector import select_moments, shortlist_windows
from .utils import truncate_text

log = logging.getLogger(__name__)

# Videos longer than this are not transcribed in full on this machine: only
# the strongest shortlisted windows are listened to, so a long video still
# finishes in about a minute.
_FULL_TRANSCRIBE_SECONDS = 900.0
# Extra seconds fetched before and after each pickup window.
_SECTION_PAD = 2.0


def _clip_payload(
    job_id: str,
    number: int,
    pick: dict,
    *,
    vertical: bool,
    actual_duration: float,
    has_poster: bool,
    is_full_video: bool,
) -> dict:
    base = f"/api/clips/{job_id}/clips/{number}"
    return {
        "number": number,
        "start": round(float(pick["start"]), 2),
        "end": round(float(pick["end"]), 2),
        "duration": round(float(actual_duration), 2),
        "title": truncate_text(str(pick.get("title") or "A golden moment"), 64),
        "hook": pick.get("hook"),
        "reason": truncate_text(str(pick.get("reason") or ""), 280),
        "score": int(pick.get("score") or 0),
        "excerpt": pick.get("excerpt"),
        "url": f"{base}/video",
        "downloadUrl": f"{base}/download",
        "posterUrl": f"{base}/poster" if has_poster else None,
        "vertical": vertical,
        "isFullVideo": is_full_video,
    }


def _unique_notes(*groups: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for group in groups:
        for note in group or []:
            if note and note not in seen:
                seen.add(note)
                result.append(note)
    return result


def process_job(manager: JobManager, job_id: str, settings: Settings) -> None:
    """Run one job from link to finished MP4. Never raises; failures land on the job."""
    started = time.monotonic()
    job_dir = manager.job_dir(job_id)
    wav_path: Path | None = None
    try:
        job = manager.get(job_id)
        if job is None:
            return
        url = job["url"]
        fmt = job.get("format") or "original"
        vertical = fmt == "vertical"
        clip_count = max(1, min(20, int(job.get("clipCount") or settings.clip_count)))
        ffmpeg = get_ffmpeg()

        manager.update(
            job_id,
            status="processing",
            stage="fetching",
            progress=4,
            message="Fetching the audio…",
            error=None,
        )

        dl_state = {"last": -1.0}

        def on_download(fraction: float) -> None:
            fraction = max(0.0, min(1.0, fraction))
            if fraction - dl_state["last"] < 0.01 and fraction < 1.0:
                return
            dl_state["last"] = fraction
            manager.update(
                job_id,
                progress=round(5 + fraction * 25, 1),
                message=f"Fetching the audio… {int(round(fraction * 100))}%",
            )

        # Fetch only the sound track first: it is small, so even a long video
        # starts listening in seconds. The video parts come later, and only
        # the parts that become clips.
        media_path, source, has_video, media_info = download_audio(url, job_dir, settings, on_download)
        duration = float(source.get("duration") or 0.0) or float(probe_duration(ffmpeg, media_path) or 0.0)
        if duration <= 0.2:
            raise ClipError("Golden 30 couldn't tell how long this video is. Try another link.", code="duration_unknown", status=422)
        source["duration"] = round(duration, 2)

        manager.update(
            job_id,
            source=source,
            stage="transcribing",
            progress=31,
            message="Got the audio. Separating the sound…",
        )

        wav_path = job_dir / "audio.wav"
        wav = extract_audio(ffmpeg, media_path, wav_path)
        energy = None
        segments = []
        language = None
        transcriber_used = "none"
        notes: list[str] = []

        if wav is not None:
            energy = extract_energy_profile(ffmpeg, wav)
            mode = settings.effective_transcriber
            transcribe_state = {"last": -1.0}

            def on_transcribe(fraction: float) -> None:
                fraction = max(0.0, min(1.0, fraction))
                if fraction - transcribe_state["last"] < 0.05 and fraction < 1.0:
                    return
                transcribe_state["last"] = fraction
                manager.update(job_id, progress=round(32 + fraction * 34, 1))

            def on_status(message: str) -> None:
                manager.update(job_id, message=message)

            def run_local() -> tuple[list, str | None]:
                windows = None
                if duration > _FULL_TRANSCRIBE_SECONDS and duration > settings.clip_seconds * 4:
                    windows = shortlist_windows(
                        duration,
                        energy,
                        settings.clip_seconds,
                        min(16, max(4, clip_count + 2)),
                    )
                    manager.update(
                        job_id,
                        message=f"Long video: listening to its {len(windows)} liveliest parts…",
                    )
                result, lang = transcribe_local(wav, duration, settings, on_transcribe, on_status, windows=windows)
                if windows and result:
                    notes.append("This video is long, so Golden 30 listened to its liveliest parts instead of every word.")
                return result, lang

            if mode == "off":
                notes.append("Transcription is turned off, so Golden 30 picked the moment from audio energy and pacing.")
            elif mode == "groq":
                try:
                    segments, language = transcribe_groq(
                        ffmpeg, wav, duration, settings, on_transcribe, on_status
                    )
                    transcriber_used = "groq"
                except TranscriptionError as exc:
                    log.warning("Groq transcription failed for job %s: %s | %s", job_id, exc.message, exc.detail)
                    if settings.transcriber == "groq":
                        raise
                    notes.append("Groq transcription wasn't available, so Golden 30 listened on-device instead.")
                    manager.update(job_id, message="Groq was unavailable. Listening on-device instead…")
                    try:
                        segments, language = run_local()
                        transcriber_used = "local"
                    except TranscriptionError as local_exc:
                        log.warning(
                            "Local transcription fallback failed for job %s: %s | %s",
                            job_id, local_exc.message, local_exc.detail,
                        )
                        segments = []
                        notes.append("Speech recognition wasn't available, so Golden 30 picked the moment from audio energy and pacing.")
            else:
                try:
                    segments, language = run_local()
                    transcriber_used = "local"
                except TranscriptionError as exc:
                    log.warning("Local transcription failed for job %s: %s | %s", job_id, exc.message, exc.detail)
                    segments = []
                    notes.append("Speech recognition wasn't available, so Golden 30 picked the moment from audio energy and pacing.")

        if not segments:
            manager.update(job_id, message="Listening for the strongest moment…")

        manager.update(
            job_id,
            stage="analyzing",
            progress=71,
            message="Hunting for the golden moment…",
        )
        picks, analysis_meta = select_moments(
            segments,
            duration,
            source["title"],
            settings,
            energy=energy,
            clip_len=settings.clip_seconds,
            limit=clip_count,
        )

        picks = picks[: max(1, min(len(picks), clip_count))]
        total_clips = len(picks)
        if settings.release_whisper:
            release_whisper_models()
        is_full_video = duration <= settings.clip_seconds + 0.05 and total_clips == 1
        manager.update(
            job_id,
            stage="rendering",
            progress=83,
            message="Fetching the best parts…" if not has_video else ("Cutting your clips…" if total_clips > 1 else "Cutting your 30 seconds…"),
        )

        # Only the selected moments are fetched as video, so the rest of a
        # long video never has to travel over the network.
        targets: list[tuple[Path, float]] = []
        if has_video:
            targets = [(media_path, 0.0) for _ in picks]
        else:
            ranges = [
                (
                    max(0.0, float(pick["start"]) - _SECTION_PAD),
                    min(duration, float(pick["end"]) + _SECTION_PAD),
                )
                for pick in picks
            ]
            section_state = {"last": -1.0}

            def on_section(fraction: float) -> None:
                fraction = max(0.0, min(1.0, fraction))
                if fraction - section_state["last"] < 0.05 and fraction < 1.0:
                    return
                section_state["last"] = fraction
                manager.update(job_id, progress=round(83 + fraction * 6, 1), message="Fetching the best parts…")

            try:
                targets = download_sections(url, job_dir, ranges, settings, info=media_info, on_progress=on_section)
            except ClipError as exc:
                log.warning("Part download failed for job %s (%s); fetching the whole video instead.", job_id, exc.code)
                manager.update(job_id, message="Fetching the video for your clips…")
                video_path, _full_source = download_video(url, job_dir, settings, None)
                targets = [(video_path, 0.0) for _ in picks]

        def render_one(index: int) -> tuple[int, object]:
            pick = picks[index]
            number = index + 1
            start = float(pick["start"])
            length = max(0.2, float(pick["end"]) - start)
            section_path, section_start = targets[index]
            local_start = max(0.0, start - section_start)
            render = render_clip(
                ffmpeg,
                section_path,
                job_dir / ("clip.mp4" if number == 1 else f"clip-{number}.mp4"),
                local_start,
                length,
                vertical=vertical,
                poster_path=job_dir / ("poster.jpg" if number == 1 else f"poster-{number}.jpg"),
                height=settings.clip_height,
            )
            return index, render

        renders: dict[int, object] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(settings.render_workers, total_clips))) as pool:
            futures = [pool.submit(render_one, index) for index in range(total_clips)]
            for done_count, future in enumerate(as_completed(futures), start=1):
                index, render = future.result()
                renders[index] = render
                if total_clips > 1:
                    manager.update(
                        job_id,
                        progress=round(89 + (done_count / total_clips) * 10, 1),
                        message=f"Cutting clip {done_count} of {total_clips}…",
                    )

        clip_payloads: list[dict] = []
        for index, pick in enumerate(picks):
            render = renders[index]
            clip_payloads.append(
                _clip_payload(
                    job_id,
                    index + 1,
                    pick,
                    vertical=vertical,
                    actual_duration=render.duration,
                    has_poster=render.poster_path is not None,
                    is_full_video=is_full_video,
                )
            )

        clip = clip_payloads[0]
        alternatives = clip_payloads[1:]
        analysis = {
            "selector": analysis_meta.get("selector", "heuristic"),
            "transcriber": transcriber_used,
            "usedLlm": bool(analysis_meta.get("usedLlm")),
            "language": language,
            "hasSpeech": bool(analysis_meta.get("hasSpeech")),
            "wordCount": int(analysis_meta.get("wordCount") or 0),
            "notes": _unique_notes(notes, analysis_meta.get("notes") or []),
        }
        manager.finish(
            job_id,
            clip=clip,
            alternatives=alternatives,
            analysis=analysis,
        )
        log.info(
            "Job %s done in %.1fs | %.1fs source | pick %.1f-%.1fs | selector=%s transcriber=%s",
            job_id, time.monotonic() - started, duration, clip["start"], clip["end"],
            analysis["selector"], analysis["transcriber"],
        )
    except ClipError as exc:
        log.warning(
            "Job %s failed [%s] after %.1fs: %s%s",
            job_id, exc.code, time.monotonic() - started, exc.message,
            f" | {exc.detail}" if exc.detail else "",
        )
        manager.fail(job_id, message=exc.message, code=exc.code)
    except Exception:
        log.exception("Unexpected failure in job %s", job_id)
        manager.fail(
            job_id,
            message="Something unexpected went wrong while making this clip. Please try again.",
            code="unexpected",
        )
    finally:
        if wav_path is not None:
            try:
                wav_path.unlink()
            except OSError:
                pass
        for stale in job_dir.glob("section-*"):
            try:
                if stale.is_file():
                    stale.unlink()
            except OSError:
                pass
