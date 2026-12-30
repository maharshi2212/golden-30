/* Golden 30 — front-end controller */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const MOTION_OK = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const STORAGE_KEY = "golden30.activeJob";
  const JOB_ID_RE = /^[a-f0-9]{12}$/;
  const STAGES = ["fetching", "transcribing", "analyzing", "rendering"];
  const POLL_MS = 900;
  const MAX_POLL_FAILURES = 6;
  const DEFAULT_TITLE = "Golden 30 — Turn any video link into six golden 30-second clips";
  const NUMBER_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];

  const STAGE_COPY = {
    queued: { kicker: "Now clipping", title: "Getting your clip ready." },
    fetching: { kicker: "Step 1 of 4", title: "Fetching your video." },
    transcribing: { kicker: "Step 2 of 4", title: "Listening for the good part." },
    analyzing: { kicker: "Step 3 of 4", title: "Hunting for the golden moment." },
    rendering: { kicker: "Step 4 of 4", title: "Cutting your golden clips." },
  };

  const el = {
    form: $("clipForm"),
    urlInput: $("urlInput"),
    clearBtn: $("clearBtn"),
    submitBtn: $("submitBtn"),
    formError: $("formError"),
    clipStamp: $("clipStamp"),
    clipMinus: $("clipMinus"),
    clipPlus: $("clipPlus"),
    clipCountValue: $("clipCountValue"),
    clipCountInput: $("clipCountInput"),
    enginePill: $("enginePill"),
    engineText: $("engineText"),
    brandLink: $("brandLink"),
    brandLinkFooter: $("brandLinkFooter"),

    workspace: $("workspace"),

    processingCard: $("processingCard"),
    processingKicker: $("processingKicker"),
    processingTitle: $("processingTitle"),
    processingMessage: $("processingMessage"),
    progressPercent: $("progressPercent"),
    progressBar: $("progressBar"),
    progressFill: $("progressFill"),
    processingSource: $("processingSource"),
    processingSourceTitle: $("processingSourceTitle"),
    processingSourceMeta: $("processingSourceMeta"),
    steps: $("steps"),
    signalBars: $("signalBars"),

    errorCard: $("errorCard"),
    errorTitle: $("errorTitle"),
    errorMessage: $("errorMessage"),
    retryBtn: $("retryBtn"),
    errorNewBtn: $("errorNewBtn"),

    resultView: $("resultView"),
    resultKicker: $("resultKicker"),
    resultHeading: $("resultHeading"),
    newClipTop: $("newClipTop"),
    newClipSide: $("newClipSide"),
    playerShell: $("playerShell"),
    clipVideo: $("clipVideo"),
    playerLoading: $("playerLoading"),
    playerLoadingText: $("playerLoadingText"),
    playerBadge: $("playerBadge"),
    sourceTitle: $("sourceTitle"),
    sourceUploaderWrap: $("sourceUploaderWrap"),
    sourceUploader: $("sourceUploader"),
    downloadBtn: $("downloadBtn"),
    downloadLabel: $("downloadLabel"),
    downloadSub: $("downloadSub"),

    pickPillText: $("pickPillText"),
    clipTimecode: $("clipTimecode"),
    clipTitle: $("clipTitle"),
    clipReason: $("clipReason"),
    clipQuote: $("clipQuote"),
    clipExcerpt: $("clipExcerpt"),
    quoteToggle: $("quoteToggle"),
    sourceDuration: $("sourceDuration"),
    clipDuration: $("clipDuration"),
    clipFrame: $("clipFrame"),
    analysisNote: $("analysisNote"),
    analysisNoteText: $("analysisNoteText"),

    altsSection: $("altsSection"),
    altsHeading: $("altsHeading"),
    altGrid: $("altGrid"),
    altTemplate: $("altCardTemplate"),
  };

  const state = {
    jobId: null,
    job: null,
    pollTimer: null,
    pollToken: 0,
    pollFailures: 0,
    submitting: false,
    selectedAlt: -1,
    userPicked: false,
    clipCount: 6,
  };
  const MIN_CLIPS = 1;
  const MAX_CLIPS = 20;

  /* ------------------------------------------------------------------ */
  /* Small helpers                                                       */
  /* ------------------------------------------------------------------ */

  function showOnly(view) {
    el.processingCard.hidden = view !== "processing";
    el.errorCard.hidden = view !== "error";
    el.resultView.hidden = view !== "result";
  }

  function showWorkspace() {
    el.workspace.hidden = false;
  }

  function hideWorkspace() {
    el.workspace.hidden = true;
    el.processingCard.hidden = true;
    el.errorCard.hidden = true;
    el.resultView.hidden = true;
  }

  function scrollToNode(node, smooth = true) {
    if (!node) return;
    node.scrollIntoView({ behavior: smooth && MOTION_OK ? "smooth" : "auto", block: "start" });
  }

  function safelyStore(key, value) {
    try {
      if (value === null) window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, value);
    } catch (_err) {
      /* private mode or storage disabled — the ?clip= URL still works */
    }
  }

  function rememberJob(id) {
    safelyStore(STORAGE_KEY, id);
  }

  function forgetJob() {
    safelyStore(STORAGE_KEY, null);
  }

  function setUrlParam(id) {
    try {
      const url = new URL(window.location.href);
      url.hash = "";
      if (id) url.searchParams.set("clip", id);
      else url.searchParams.delete("clip");
      window.history.replaceState(null, "", url.pathname + url.search);
    } catch (_err) {
      /* ignore */
    }
  }

  function updateClearButton() {
    el.clearBtn.hidden = el.urlInput.value.length === 0;
  }

  function setClipCount(value) {
    const count = Math.max(MIN_CLIPS, Math.min(MAX_CLIPS, Math.round(Number(value) || 6)));
    state.clipCount = count;
    el.clipCountValue.textContent = String(count);
    if (el.clipCountInput) el.clipCountInput.value = String(count);
    el.clipMinus.disabled = count <= MIN_CLIPS;
    el.clipPlus.disabled = count >= MAX_CLIPS;
    if (el.clipStamp) el.clipStamp.textContent = `${count} clip${count === 1 ? "" : "s"} × 30 sec`;
  }

  function setBusy(button, busy, label) {
    if (!button) return;
    const labelEl = button.querySelector(".btn-label");
    if (labelEl) {
      if (!button.dataset.idleLabel) button.dataset.idleLabel = labelEl.textContent;
      labelEl.textContent = busy ? (label || "Working…") : button.dataset.idleLabel;
    }
    button.classList.toggle("is-loading", Boolean(busy));
    button.disabled = Boolean(busy);
    if (busy) button.setAttribute("aria-busy", "true");
    else button.removeAttribute("aria-busy");
  }

  function showFormError(message) {
    el.formError.textContent = message;
    el.formError.hidden = false;
    el.urlInput.classList.add("is-invalid");
    el.urlInput.setAttribute("aria-invalid", "true");
  }

  function hideFormError() {
    el.formError.hidden = true;
    el.formError.textContent = "";
    el.urlInput.classList.remove("is-invalid");
    el.urlInput.removeAttribute("aria-invalid");
  }

  function isActive(job) {
    return Boolean(job) && (job.status === "queued" || job.status === "processing");
  }

  function pad(number) {
    return String(number).padStart(2, "0");
  }

  function numberWord(number) {
    return NUMBER_WORDS[number] || String(number);
  }

  function formatClock(value) {
    let total = Math.max(0, Math.floor(Number(value) || 0));
    const hours = Math.floor(total / 3600);
    total -= hours * 3600;
    const minutes = Math.floor(total / 60);
    const seconds = total - minutes * 60;
    if (hours > 0) return `${hours}:${pad(minutes)}:${pad(seconds)}`;
    return `${pad(minutes)}:${pad(seconds)}`;
  }

  function formatLongDuration(value) {
    let total = Math.max(0, Math.round(Number(value) || 0));
    const hours = Math.floor(total / 3600);
    total -= hours * 3600;
    const minutes = Math.floor(total / 60);
    const seconds = total - minutes * 60;
    if (hours > 0) return `${hours} hr ${minutes} min`;
    if (minutes > 0) return seconds > 0 ? `${minutes} min ${seconds} sec` : `${minutes} min`;
    return `${seconds} sec`;
  }

  function formatClipLength(clip) {
    if (clip.isFullVideo) return `${formatLongDuration(clip.duration)} (full source)`;
    if (Math.abs(Number(clip.duration) - 30) < 0.35) return "30 sec";
    return `${Number(clip.duration).toFixed(1)} sec`;
  }

  function truncate(value, max) {
    const text = String(value || "");
    return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
  }

  /* ------------------------------------------------------------------ */
  /* Health + engine pill                                                */
  /* ------------------------------------------------------------------ */

  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store", headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("health check failed");
      const data = await response.json();
      const engine = data.engine || {};
      if (data.ok === false) {
        el.engineText.textContent = "Setup needed";
        el.enginePill.dataset.mode = "offline";
        el.enginePill.title = "ffmpeg isn't available yet. Run the setup script again.";
        return;
      }
      let label = "Private · runs locally";
      let mode = "local";
      if (engine.transcriber === "off") {
        label = "Signal mode";
        mode = "local";
      } else if (engine.transcriber === "groq") {
        label = engine.aiRanking ? "Groq AI inside" : "Groq transcription";
        mode = "cloud";
      } else if (engine.aiRanking) {
        label = "Local AI · private";
        mode = "local";
      }
      el.engineText.textContent = label;
      el.enginePill.dataset.mode = mode;
      const transcription = engine.transcriber === "groq"
        ? "Groq Whisper in the cloud"
        : engine.transcriber === "off"
          ? "turned off"
          : "local Whisper on this computer";
      const ranking = engine.aiRanking ? "an AI model reads the transcript" : "the on-device highlight scorer ranks moments";
      el.enginePill.title = `Transcription: ${transcription}. Ranking: ${ranking}.`;
    } catch (_err) {
      el.engineText.textContent = "Private by default";
      el.enginePill.dataset.mode = "offline";
      el.enginePill.title = "Golden 30 runs on this computer.";
    }
  }

  /* ------------------------------------------------------------------ */
  /* Submitting + polling                                                */
  /* ------------------------------------------------------------------ */

  async function startJob(rawUrl, format, options = {}) {
    const fromRetry = Boolean(options.fromRetry);
    const clipCount = Math.max(MIN_CLIPS, Math.min(MAX_CLIPS, Math.round(Number(options.clipCount) || state.clipCount)));
    if (state.submitting) return;
    state.submitting = true;
    hideFormError();
    if (fromRetry) setBusy(el.retryBtn, true, "Starting again…");
    else setBusy(el.submitBtn, true, "Reading the link…");

    try {
      const response = await fetch("/api/clips", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ url: rawUrl, format, clipCount }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data || !data.job || !data.job.id) {
        const message = data && data.error && data.error.message
          ? data.error.message
          : "We couldn't start that clip. Please try again.";
        if (fromRetry) showError({ title: "That link still didn't work.", message });
        else showFormError(message);
        return;
      }

      stopPolling();
      state.jobId = data.job.id;
      state.job = data.job;
      state.userPicked = false;
      state.selectedAlt = -1;
      state.pollFailures = 0;
      rememberJob(state.jobId);
      setUrlParam(state.jobId);

      showWorkspace();
      renderJob(state.job);
      scrollToNode(el.workspace, true);
      startPolling();
    } catch (_err) {
      const message = "Could not reach the Golden 30 server. Make sure it's still running, then try again.";
      if (fromRetry) showError({ title: "Still can't reach the server.", message });
      else showFormError(message);
    } finally {
      state.submitting = false;
      setBusy(el.submitBtn, false);
      setBusy(el.retryBtn, false);
    }
  }

  function stopPolling() {
    state.pollToken += 1;
    if (state.pollTimer !== null) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function startPolling() {
    stopPolling();
    const token = state.pollToken;
    state.pollTimer = window.setTimeout(() => pollJob(token), POLL_MS);
  }

  async function pollJob(token) {
    if (token !== state.pollToken || !state.jobId) return;
    const jobId = state.jobId;
    try {
      const response = await fetch(`/api/clips/${encodeURIComponent(jobId)}`, {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (token !== state.pollToken || state.jobId !== jobId) return;
      if (response.status === 404) {
        handleJobGone();
        return;
      }
      if (!response.ok) throw new Error("poll failed");
      const data = await response.json();
      if (token !== state.pollToken || state.jobId !== jobId) return;
      state.pollFailures = 0;
      state.job = data.job;
      if (state.job.status === "done") {
        state.userPicked = false;
        state.selectedAlt = -1;
      }
      renderJob(state.job);
      if (isActive(state.job)) {
        state.pollTimer = window.setTimeout(() => pollJob(token), POLL_MS);
      }
    } catch (_err) {
      if (token !== state.pollToken || state.jobId !== jobId) return;
      state.pollFailures += 1;
      if (state.pollFailures >= MAX_POLL_FAILURES) {
        showError({
          title: "We lost touch with the server.",
          message: "Your clip may still be processing, but this page couldn't get an update. Make sure Golden 30 is still running, then reload the page to check on it.",
        });
        return;
      }
      state.pollTimer = window.setTimeout(() => pollJob(token), POLL_MS + state.pollFailures * 450);
    }
  }

  function handleJobGone() {
    stopPolling();
    if (state.jobId) {
      forgetJob();
      setUrlParam(null);
    }
    state.jobId = null;
    showWorkspace();
    showError({
      title: "This clip has left the building.",
      message: "It was cleaned up, or the server restarted. Paste the link again and we'll make you a fresh one.",
      canRetry: true,
    });
  }

  async function loadJob(id, options = {}) {
    const fromBoot = Boolean(options.fromBoot);
    stopPolling();
    state.jobId = id;
    state.job = null;
    state.userPicked = false;
    state.selectedAlt = -1;
    state.pollFailures = 0;

    if (fromBoot) {
      showWorkspace();
      renderProcessing({
        status: "processing",
        stage: "queued",
        progress: 0,
        message: "Picking up where you left off…",
        source: null,
      });
      scrollToNode(el.workspace, false);
    }

    try {
      const response = await fetch(`/api/clips/${encodeURIComponent(id)}`, {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (state.jobId !== id) return;
      if (response.status === 404) {
        forgetJob();
        setUrlParam(null);
        state.jobId = null;
        if (fromBoot) {
          hideWorkspace();
          window.scrollTo({ top: 0, behavior: "auto" });
        }
        return;
      }
      if (!response.ok) throw new Error("load failed");
      const data = await response.json();
      if (state.jobId !== id || !data || !data.job) return;
      state.job = data.job;
      rememberJob(id);
      renderJob(state.job);
      if (isActive(state.job)) startPolling();
    } catch (_err) {
      if (state.jobId !== id || !fromBoot) return;
      showWorkspace();
      showError({
        title: "We couldn't load that clip.",
        message: "The server may have restarted or is unreachable. Make sure Golden 30 is still running, then paste the link again.",
        canRetry: false,
      });
    }
  }

  /* ------------------------------------------------------------------ */
  /* Rendering                                                           */
  /* ------------------------------------------------------------------ */

  function renderJob(job) {
    if (!job) return;
    if (job.status === "done" && job.clip) renderResult(job);
    else if (job.status === "error") renderError(job.error || {});
    else renderProcessing(job);
  }

  function renderProcessing(job) {
    showOnly("processing");
    const stage = STAGES.includes(job.stage) ? job.stage : "queued";
    const copy = STAGE_COPY[stage] || STAGE_COPY.queued;
    const stageIndex = stage === "queued" ? 0 : STAGES.indexOf(stage);
    const percent = Math.max(0, Math.min(100, Math.round(Number(job.progress) || 0)));

    el.processingKicker.textContent = copy.kicker;
    el.processingTitle.textContent = copy.title;
    el.processingMessage.textContent = job.message || "Working on it…";
    el.progressPercent.textContent = `${percent}%`;
    el.progressFill.style.width = `${percent}%`;
    el.progressBar.setAttribute("aria-valuenow", String(percent));
    el.progressBar.setAttribute("aria-valuetext", `${percent}% — ${copy.title}`);
    document.title = "Finding your golden 30… · Golden 30";

    const source = job.source;
    if (source && source.title) {
      el.processingSource.hidden = false;
      el.processingSourceTitle.textContent = source.title;
      const meta = [];
      if (source.uploader) meta.push(source.uploader);
      if (Number(source.duration) > 0) meta.push(formatLongDuration(source.duration));
      el.processingSourceMeta.textContent = meta.join(" · ") || "Source video";
    } else {
      el.processingSource.hidden = true;
    }

    const steps = el.steps.querySelectorAll(".step");
    steps.forEach((step, index) => {
      const active = index === stageIndex;
      const done = index < stageIndex;
      step.classList.toggle("is-active", active);
      step.classList.toggle("is-done", done);
      if (active) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    });
  }

  function renderError(error) {
    stopPolling();
    showOnly("error");
    el.errorTitle.textContent = error.title || "We couldn't make this clip.";
    el.errorMessage.textContent = error.message || "Something unexpected went wrong while making this clip. Please try again.";
    const canRetry = error.canRetry !== false && Boolean(state.job && state.job.url);
    el.retryBtn.hidden = !canRetry;
    el.retryBtn.disabled = !canRetry;
    document.title = "Clip failed · Golden 30";
  }

  function showError(error) {
    renderError(error);
  }

  function pickBadgeText(analysis) {
    if (state.userPicked) return "Your pick";
    if (analysis.usedLlm) return "AI pick";
    if (analysis.selector === "full") return "Full source";
    if (analysis.selector === "energy") return "Signal pick";
    return "Top pick";
  }

  function renderResult(job) {
    const clip = job.clip;
    const source = job.source || {};
    const analysis = job.analysis || {};
    const alternatives = (Array.isArray(job.alternatives) ? job.alternatives : []).filter((alt) => alt && alt.url);
    if (state.selectedAlt >= alternatives.length) state.selectedAlt = -1;
    const active = state.selectedAlt >= 0 ? alternatives[state.selectedAlt] : clip;
    const usingAlt = active !== clip;
    const totalClips = alternatives.length + 1;
    const full = Boolean(active.isFullVideo);
    const badge = usingAlt ? "Your pick" : pickBadgeText(analysis);

    showOnly("result");
    document.title = full
      ? `${truncate(source.title || "Your clip", 72)} · Golden 30`
      : `${totalClips > 1 ? `${numberWord(totalClips)} golden clips` : "Your golden 30"} · ${truncate(source.title || "Golden 30", 72)}`;

    el.resultKicker.textContent = full ? "Your clip" : totalClips > 1 ? "Your golden clips" : "Your golden 30";
    el.resultHeading.innerHTML = full
      ? "Meet <em>your clip.</em>"
      : totalClips > 1
        ? `We found <em>${numberWord(totalClips).toLowerCase()} moments.</em>`
        : "We found <em>the moment.</em>";

    /* Player */
    el.playerShell.classList.toggle("is-vertical", Boolean(active.vertical));
    el.playerShell.classList.remove("is-portrait");
    if (active.vertical) el.playerShell.style.aspectRatio = "9 / 16";
    else el.playerShell.style.removeProperty("aspect-ratio");

    el.playerLoading.classList.remove("is-hidden", "is-error");
    el.playerLoadingText.textContent = "Loading your clip…";
    el.playerBadge.textContent = badge;

    try {
      el.clipVideo.pause();
    } catch (_err) { /* not playing */ }
    if (active.posterUrl) el.clipVideo.poster = active.posterUrl;
    else el.clipVideo.removeAttribute("poster");
    el.clipVideo.src = active.url;
    el.clipVideo.load();

    /* Source line */
    el.sourceTitle.textContent = source.title || "Untitled video";
    const uploader = (source.uploader || "").trim();
    el.sourceUploaderWrap.hidden = !uploader;
    el.sourceUploader.textContent = uploader;

    /* Download */
    el.downloadBtn.href = active.downloadUrl;
    el.downloadBtn.setAttribute("download", "");
    el.downloadLabel.textContent = full ? "Download clip" : "Download MP4";
    el.downloadSub.textContent = full
      ? "Full source kept"
      : `${active.vertical ? "9:16" : "Original frame"} · ${formatClipLength(active)} · No watermark`;

    /* Pick card */
    el.pickPillText.textContent = badge;
    el.clipTimecode.textContent = `${formatClock(active.start)} → ${formatClock(active.end)}`;
    el.clipTitle.textContent = active.title || "A golden moment";
    el.clipReason.textContent = active.reason || "A self-contained, tightly paced moment.";

    const excerpt = (active.excerpt || "").trim();
    el.clipQuote.classList.remove("is-expanded");
    el.quoteToggle.hidden = true;
    if (excerpt) {
      el.clipQuote.hidden = false;
      el.clipExcerpt.textContent = excerpt;
      el.quoteToggle.textContent = "Read the full moment";
      window.requestAnimationFrame(() => {
        if (el.clipExcerpt.scrollHeight > el.clipExcerpt.clientHeight + 4) {
          el.quoteToggle.hidden = false;
        }
      });
    } else {
      el.clipQuote.hidden = true;
      el.clipExcerpt.textContent = "";
    }

    el.sourceDuration.textContent = formatLongDuration(source.duration || active.end || 0);
    el.clipDuration.textContent = formatClipLength(active);
    el.clipFrame.textContent = active.vertical ? "Vertical 9:16" : "Original frame";

    let note = "";
    if (Array.isArray(analysis.notes) && analysis.notes.length > 0) note = String(analysis.notes[0]);
    else if (analysis.usedLlm) note = "Ranked by AI from the full transcript.";
    else if (analysis.hasSpeech) note = "Chosen on-device from the transcript, pacing and energy.";
    else note = "Chosen from audio energy and pacing.";
    el.analysisNoteText.textContent = note;
    el.analysisNote.hidden = !note;

    /* Alternatives */
    renderAlternatives(alternatives, active);
  }

  function renderAlternatives(alternatives, active) {
    if (alternatives.length === 0) {
      el.altsSection.hidden = true;
      el.altGrid.replaceChildren();
      return;
    }

    el.altsHeading.textContent = `${numberWord(alternatives.length)} more clip${alternatives.length === 1 ? "" : "s"} from this video.`;
    el.altsSection.hidden = false;
    el.altGrid.replaceChildren();
    alternatives.forEach((alt, index) => {
      const fragment = el.altTemplate.content.cloneNode(true);
      const card = fragment.querySelector(".alt-card");
      const isActive = state.selectedAlt === index;
      card.classList.toggle("is-active", isActive);
      card.querySelector(".alt-index").textContent = pad(index + 2);
      card.querySelector(".alt-time").textContent = `${formatClock(alt.start)} → ${formatClock(alt.end)}`;
      card.querySelector(".alt-title").textContent = alt.title || "Another golden moment";
      card.querySelector(".alt-reason").textContent = alt.reason || "Another strong cut from the same video.";
      card.querySelector(".alt-meta").textContent = `${formatClipLength({ duration: alt.duration, isFullVideo: false })} · ${active.vertical ? "9:16" : "Original"}`;

      const playButton = card.querySelector(".alt-play");
      playButton.dataset.select = String(index);
      playButton.setAttribute("aria-label", `${isActive ? "Replay" : "Play"} clip ${index + 2}: ${alt.title || "another moment"}`);
      playButton.querySelector(".btn-label").textContent = isActive ? "Playing" : "Play";

      const download = card.querySelector(".alt-download");
      if (alt.downloadUrl) {
        download.href = alt.downloadUrl;
        download.setAttribute("download", "");
        download.setAttribute("aria-label", `Download clip ${index + 2} as MP4`);
      } else {
        download.hidden = true;
      }
      el.altGrid.appendChild(fragment);
    });
  }

  /* ------------------------------------------------------------------ */
  /* Playing one of the other clips                                      */
  /* ------------------------------------------------------------------ */

  function playVideo() {
    try {
      const started = el.clipVideo.play();
      if (started && typeof started.catch === "function") started.catch(() => {});
    } catch (_err) { /* playback is optional */ }
  }

  function selectClip(index) {
    if (!state.job || state.job.status !== "done" || !state.job.clip) return;
    const alternatives = (Array.isArray(state.job.alternatives) ? state.job.alternatives : []).filter((alt) => alt && alt.url);
    if (index < 0 || index >= alternatives.length) return;
    if (state.selectedAlt === index) {
      try {
        el.clipVideo.currentTime = 0;
      } catch (_err) { /* not loaded yet */ }
      playVideo();
      return;
    }
    state.selectedAlt = index;
    state.userPicked = true;
    renderResult(state.job);
    scrollToNode(el.playerShell, true);
    playVideo();
  }

  /* ------------------------------------------------------------------ */
  /* Reset + misc events                                                 */
  /* ------------------------------------------------------------------ */

  function resetToLanding(options = {}) {
    const keepUrl = Boolean(options.keepUrl);
    stopPolling();
    state.jobId = null;
    state.job = null;
    state.userPicked = false;
    state.selectedAlt = -1;
    state.pollFailures = 0;

    forgetJob();
    setUrlParam(null);
    hideWorkspace();
    hideFormError();

    try {
      el.clipVideo.pause();
    } catch (_err) { /* not playing */ }
    el.clipVideo.removeAttribute("src");
    el.clipVideo.removeAttribute("poster");
    try {
      el.clipVideo.load();
    } catch (_err) { /* ignore */ }
    el.playerShell.style.removeProperty("aspect-ratio");
    el.playerShell.classList.remove("is-vertical", "is-portrait");
    el.playerLoading.classList.remove("is-hidden", "is-error");

    if (!keepUrl) el.urlInput.value = "";
    updateClearButton();
    document.title = DEFAULT_TITLE;

    window.scrollTo({ top: 0, behavior: MOTION_OK ? "smooth" : "auto" });
    window.setTimeout(() => {
      try {
        el.urlInput.focus({ preventScroll: true });
      } catch (_err) {
        el.urlInput.focus();
      }
      if (keepUrl) el.urlInput.select();
    }, MOTION_OK ? 320 : 0);
  }

  function onSubmit(event) {
    event.preventDefault();
    if (state.submitting) return;
    const url = el.urlInput.value.trim();
    if (!url) {
      showFormError("Paste a video link first — or try the sample below.");
      el.urlInput.focus();
      return;
    }
    const checked = el.form.querySelector('input[name="format"]:checked');
    const format = checked ? checked.value : "original";
    startJob(url, format);
  }

  function onSampleClick(event) {
    const button = event.currentTarget;
    if (state.submitting) return;
    const sample = button.dataset.sample;
    if (!sample) return;
    if (!el.workspace.hidden) resetToLanding({ keepUrl: false });
    el.urlInput.value = sample;
    updateClearButton();
    hideFormError();
    el.form.requestSubmit();
  }

  function onVideoMetadata() {
    const clip = state.job && state.job.clip;
    if (!clip || clip.vertical) return;
    const width = el.clipVideo.videoWidth;
    const height = el.clipVideo.videoHeight;
    if (!width || !height) return;
    const ratio = width / height;
    const portrait = ratio < 0.95;
    el.playerShell.classList.toggle("is-portrait", portrait);
    el.playerShell.style.aspectRatio = String(
      portrait ? Math.max(0.5, Math.min(0.95, ratio)) : Math.min(2.2, Math.max(1.0, ratio))
    );
  }

  function buildSignalBars() {
    const count = 26;
    const fragment = document.createDocumentFragment();
    for (let i = 0; i < count; i += 1) {
      const bar = document.createElement("span");
      const wave = Math.abs(Math.sin(i * 1.57 + 0.6));
      const height = Math.round(16 + wave * 58 + (i % 5 === 0 ? 14 : 0));
      bar.style.height = `${Math.min(94, height)}%`;
      bar.style.animationDuration = `${0.9 + (i % 5) * 0.13}s`;
      bar.style.animationDelay = `${-((i * 0.19) % 1.2)}s`;
      fragment.appendChild(bar);
    }
    el.signalBars.replaceChildren(fragment);
  }

  function bindEvents() {
    el.form.addEventListener("submit", onSubmit);

    el.clipMinus.addEventListener("click", () => setClipCount(state.clipCount - 1));
    el.clipPlus.addEventListener("click", () => setClipCount(state.clipCount + 1));

    el.urlInput.addEventListener("input", () => {
      updateClearButton();
      if (!el.formError.hidden) hideFormError();
    });

    el.clearBtn.addEventListener("click", () => {
      el.urlInput.value = "";
      updateClearButton();
      hideFormError();
      el.urlInput.focus();
    });

    document.querySelectorAll(".sample-btn").forEach((button) => {
      button.addEventListener("click", onSampleClick);
    });

    [el.newClipTop, el.newClipSide].forEach((button) => button.addEventListener("click", () => resetToLanding()));
    [el.brandLink, el.brandLinkFooter].forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        resetToLanding();
      });
    });

    el.retryBtn.addEventListener("click", () => {
      if (!state.job || !state.job.url || state.submitting) return;
      startJob(state.job.url, state.job.format || "original", {
        fromRetry: true,
        clipCount: state.job.clipCount || state.clipCount,
      });
    });

    el.errorNewBtn.addEventListener("click", () => resetToLanding({ keepUrl: true }));

    el.quoteToggle.addEventListener("click", () => {
      const expanded = el.clipQuote.classList.toggle("is-expanded");
      el.quoteToggle.textContent = expanded ? "Show less" : "Read the full moment";
    });

    el.altGrid.addEventListener("click", (event) => {
      const button = event.target.closest("[data-select]");
      if (!button || button.disabled) return;
      const index = Number(button.dataset.select);
      if (Number.isInteger(index)) selectClip(index);
    });

    el.clipVideo.addEventListener("loadedmetadata", onVideoMetadata);
    el.clipVideo.addEventListener("loadeddata", () => {
      el.playerLoading.classList.remove("is-error");
      el.playerLoading.classList.add("is-hidden");
    });
    el.clipVideo.addEventListener("canplay", () => {
      el.playerLoading.classList.remove("is-error");
      el.playerLoading.classList.add("is-hidden");
    });
    el.clipVideo.addEventListener("error", () => {
      if (!el.clipVideo.getAttribute("src")) return;
      el.playerLoading.classList.remove("is-hidden");
      el.playerLoading.classList.add("is-error");
      el.playerLoadingText.textContent = "Preview unavailable here — the download button still works.";
    });
  }

  /* ------------------------------------------------------------------ */
  /* Boot                                                                */
  /* ------------------------------------------------------------------ */

  function boot() {
    buildSignalBars();
    bindEvents();
    setClipCount(6);
    updateClearButton();
    document.title = DEFAULT_TITLE;
    loadHealth();

    let stored = null;
    try {
      stored = window.localStorage.getItem(STORAGE_KEY);
    } catch (_err) { /* storage disabled */ }
    const params = new URLSearchParams(window.location.search);
    const fromUrl = params.get("clip");
    const candidate = fromUrl || stored;
    if (candidate && JOB_ID_RE.test(candidate)) {
      loadJob(candidate, { fromBoot: true });
    } else if (fromUrl) {
      setUrlParam(null);
    }
  }

  boot();
})();
