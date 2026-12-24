"""Subtitle-guided analysis: the `targeted` and `hybrid` strategies (DESIGN.md §6.3-6.9 and §7).

Subtitles show where listed words are likely to be; only a few seconds of audio around those cues
are transcribed. Anything that makes the subtitles untrustworthy raises Fallback, and the pipeline
then transcribes the whole track (or fails, with `fallback_to_full = false`)."""

import bisect
import hashlib
import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from video_beep_remover.asr.base import Clip, Transcriber
from video_beep_remover.asr.cache import Transcript, TranscriptStore
from video_beep_remover.asr.faster_whisper import ModelChoice
from video_beep_remover.asr.vad import Regions, SpeechDetector, snap_to_speech, trim_to_speech
from video_beep_remover.config.schema import Config
from video_beep_remover.detect.confirm import (
    attribute,
    dedupe,
    detect_in_windows,
    overlaps,
    placed_by,
    resolve_unconfirmed,
    split_confirmed,
)
from video_beep_remover.detect.lexicon import Lexicon
from video_beep_remover.detect.normalize import normalize_token, split_words
from video_beep_remover.detect.planner import (
    FlaggedCue,
    audio_seconds,
    cue_span,
    flag_cues,
    flagged_windows,
    plan_windows,
    search_padding,
    uncovered_speech,
)
from video_beep_remover.errors import SubtitleError
from video_beep_remover.media.audio import Audio, AudioSource
from video_beep_remover.media.ffmpeg import FFmpeg
from video_beep_remover.media.probe import MediaInfo
from video_beep_remover.models import Cue, Detection, SyncModel, Window, Word
from video_beep_remover.subtitles import ffsubsync
from video_beep_remover.subtitles.acquire import (
    OnlineSource,
    SubtitleCandidate,
    SubtitleLoader,
    SubtitleSearch,
)
from video_beep_remover.subtitles.parse import parse_subtitles
from video_beep_remover.subtitles.sync import STANDARD_RATIOS, SyncResult, check_sync, snap
from video_beep_remover.ui import UI, Progress

_CORE = re.compile(r"[\w*#][\w*#'’-]*[\w*#]|[\w*#]")  # a word without the punctuation around it
MIN_FLAGS_TO_ESCALATE = 3  # below this many strong flags, a poor confirmation rate proves nothing
MIN_CLIP_S = 0.1
OVERLAP_S = 2.0  # a stretch transcribed to fill a gap in the cache overlaps the cached pieces this much
READ_WORKERS = 4


class Fallback(Exception):
    """The subtitles cannot guide this run. `report` holds what was learned before giving up."""

    def __init__(self, reason: str, report: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.report = report


class TranscriptStores(Protocol):
    def __call__(self, role: str, variant: str | None = None) -> TranscriptStore | None:
        """The cached transcripts for `role`; a `variant` names a prompt other than the usual one."""
        ...


@dataclass
class Context:
    """What the guided analysis needs from the pipeline."""

    config: Config
    lexicon: Lexicon
    prompt: str | None
    ui: UI
    ff: FFmpeg
    transcriber: Callable[[str], tuple[ModelChoice, Transcriber]]  # by role: "targeted", "anchor", ...
    detect_speech: SpeechDetector
    online: Callable[[MediaInfo], OnlineSource | None] = lambda info: None  # OpenSubtitles, if usable
    transcripts: TranscriptStores = lambda role, variant=None: None  # cached ones, by role
    model_choice: Callable[[str], ModelChoice] | None = None  # the model for a role, without loading it

    def choice(self, role: str) -> ModelChoice:
        return self.model_choice(role) if self.model_choice else self.transcriber(role)[0]


@dataclass(frozen=True)
class SubtitleChoice:
    candidate: SubtitleCandidate
    text: str  # the file as loaded, before cleaning
    cues: list[Cue]
    sync: SyncResult


@dataclass
class SubtitleSelection:
    chosen: SubtitleChoice | None
    tried: list[dict[str, Any]] = field(default_factory=list)  # report entries, in the order tried
    notes: tuple[str, ...] = ()


@dataclass
class GuidedResult:
    detections: list[Detection]
    words: int
    model: ModelChoice | None  # None when nothing needed transcribing
    report: dict[str, Any]
    subtitles: SubtitleChoice | None = None  # the subtitles that guided the search
    heard: list[Word] = field(default_factory=list)  # the words heard in the windows, in time order


def _sync_report(sync: SyncResult) -> dict[str, Any]:
    return {
        "checked": sync.checked,
        "scale": sync.model.scale,
        "offset": round(sync.model.offset, 3),
        "error": round(sync.model.error, 3),
        "anchors": len(sync.anchors),
        "matched": sync.matched,
        "fidelity": None if sync.fidelity is None else round(sync.fidelity, 3),
    }


def _candidate_report(candidate: SubtitleCandidate) -> dict[str, Any]:
    report: dict[str, Any] = {
        "source": candidate.source,
        "label": candidate.label,
        "path": str(candidate.path) if candidate.path else None,
        "stream": candidate.stream,
        "language": candidate.language,
        "hearing_impaired": candidate.hearing_impaired,
        "trusted": candidate.trusted,
    }
    if candidate.source == "opensubtitles":
        report |= {
            "file_id": candidate.file_id,
            "release": candidate.release,
            "fps": candidate.fps,
            "cached": candidate.cached,
        }
    return report


def frame_rate_ratio(candidate: SubtitleCandidate, text: str, video_fps: float | None) -> float:
    """The scale to apply up front when the subtitles were timed for another frame rate, e.g. a
    25 fps PAL release of a 23.976 fps film (DESIGN.md §6.6 step 2). Frame-based files (MicroDVD)
    are already read at the video's frame rate, so they need none."""
    if not candidate.fps or not video_fps:
        return 1.0
    try:
        from pysubs2.formats import autodetect_format

        if autodetect_format(text) == "microdvd":
            return 1.0
    except Exception:  # an undetectable format fails to parse later anyway
        return 1.0
    ratio = snap(candidate.fps / video_fps)
    return ratio if ratio != 1.0 and ratio in STANDARD_RATIOS else 1.0


def describe_sync(sync: SyncResult) -> str:
    if not sync.checked:
        return "not checked (analysis.sync.anchors = 0)"
    fidelity = "unknown" if sync.fidelity is None else f"{sync.fidelity:.2f}"
    return (
        f"{sync.matched}/{len(sync.anchors)} anchors · offset {sync.model.offset:+.2f} s · "
        f"error {sync.model.error:.2f} s · fidelity {fidelity}"
    )


def anchor_transcriber(ctx: Context, audio: AudioSource) -> Callable[[float, float], Sequence[Word]]:
    """Transcribes anchor windows with the small model, which is loaded only if the cache lacks one."""
    store = ctx.transcripts("anchor")
    language = ctx.config.analysis.language
    model: Transcriber | None = None

    def transcribe(start: float, end: float) -> Sequence[Word]:
        nonlocal model
        cached = store.window(start, end) if store else None
        if cached is not None:
            return list(cached.words)
        if model is None:
            _, model = ctx.transcriber("anchor")
        trimmed = trim_to_speech(Clip(start, audio.read(start, end)), ctx.detect_speech)
        clip = trimmed.clip
        words: list[Word] = []
        if clip.duration >= MIN_CLIP_S:
            # An anchor's first word decides its time, and an anchor window holds several lines.
            words = snap_to_speech(
                model.transcribe([clip], language=language, prompt=None)[0], trimmed.speech
            )
        if store:
            transcript = Transcript(
                clip.start, clip.start + clip.duration, tuple(words), trimmed.clean_start, trimmed.clean_end
            )
            store.add_window(start, end, transcript)
        return words

    return transcribe


def select_subtitles(
    ctx: Context,
    info: MediaInfo,
    audio: AudioSource,
    stream_index: int,
    workdir: Path,
    search: SubtitleSearch,
) -> SubtitleSelection:
    """Try candidates, source by source, until one passes the sync check (DESIGN.md §6.3, §6.6).
    A source is searched only when the ones before it had nothing usable, so the network is used
    only when local subtitles fail."""
    config = ctx.config
    selection = SubtitleSelection(None, [], ())
    # Every text stream is extracted in the one pass, so censoring the output's subtitles needs no second one.
    text_streams = [(s.index, s.codec) for s in info.subtitle_streams if s.is_text_subtitle]
    loader = SubtitleLoader(ctx.ff, info.path, workdir, online=search.online, also=text_streams)
    transcribe: Callable[[float, float], Sequence[Word]] | None = None
    notes: list[str] = []

    def check(cues: list[Cue], *, trusted: bool, scale: float = 1.0) -> SyncResult:
        assert transcribe is not None
        return check_sync(
            cues,
            duration=info.duration,
            transcribe=transcribe,
            config=config.analysis.sync,
            trusted=trusted,
            default_scale=scale,
        )

    for source in search.sources:
        with ctx.ui.status(f"Looking for subtitles: {source}"):
            found = search.search(source)
        notes += found.notes
        if source == "embedded":
            loader.embedded = [c for c in found.candidates if c.stream is not None]
        for candidate in found.candidates:
            entry = _candidate_report(candidate)
            selection.tried.append(entry)
            try:
                if candidate.source == "embedded" and loader.pending:
                    with ctx.ui.progress("Reading subtitles", info.duration) as update:
                        loader.on_progress = update
                        text = loader.text(candidate)
                else:
                    with ctx.ui.status(f"Loading {candidate.label}"):
                        text = loader.text(candidate)
                cues = parse_subtitles(text, fps=info.frame_rate)
            except SubtitleError as exc:
                entry["result"] = f"unusable: {exc}"
                ctx.ui.info(f"subtitles {candidate.label}: {entry['result']}")
                continue
            entry["cues"] = len(cues)
            if not cues:
                entry["result"] = "no dialogue cues"
                ctx.ui.info(f"subtitles {candidate.label}: {entry['result']}")
                continue
            scale = frame_rate_ratio(candidate, text, info.frame_rate)
            if scale != 1.0:
                entry["frame_rate_ratio"] = scale
            if transcribe is None:
                transcribe = anchor_transcriber(ctx, audio)
            with ctx.ui.status(f"Checking the sync of {candidate.label}"):
                sync = check(cues, trusted=candidate.trusted, scale=scale)
            if (
                not sync.passed
                and sync.problem in ("unmatched", "error")
                and config.analysis.sync.ffsubsync == "fallback"
                and ffsubsync.ffsubsync_command() is not None
            ):
                entry["first_sync"] = _sync_report(sync) | {"reason": sync.reason}
                try:
                    with ctx.ui.status(f"Re-syncing {candidate.label} with ffsubsync"):
                        resynced = ffsubsync.resync(
                            info.path,
                            stream_index,
                            text,
                            workdir,
                            ffmpeg=ctx.ff.ffmpeg,
                            fps=info.frame_rate,
                            language=candidate.language,
                        )
                        resynced_cues = parse_subtitles(resynced)
                        # ffsubsync's output must be in sync: search only the trusted few seconds.
                        second = check(resynced_cues, trusted=True)
                    entry["ffsubsync"] = "in sync" if second.passed else f"still out of sync: {second.reason}"
                    if second.passed:
                        text, cues, sync = resynced, resynced_cues, second
                except SubtitleError as exc:
                    entry["ffsubsync"] = f"failed: {exc}"
            entry["sync"] = _sync_report(sync)
            entry["result"] = "used" if sync.passed else sync.reason
            if sync.passed:
                selection.chosen = SubtitleChoice(candidate, text, cues, sync)
                selection.notes = tuple(notes)
                return selection
            ctx.ui.info(f"subtitles {candidate.label}: not usable: {sync.reason} ({describe_sync(sync)})")
    selection.notes = tuple(notes)
    return selection


def no_subtitles_reason(selection: SubtitleSelection) -> str:
    if selection.tried:
        return "no usable subtitles: " + "; ".join(f"{e['label']}: {e['result']}" for e in selection.tried)
    notes = f" ({'; '.join(selection.notes)})" if selection.notes else ""
    return f"no subtitles found{notes}"


def _read_all(audio: AudioSource, windows: Sequence[Window]) -> list[Audio]:
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        return list(pool.map(lambda w: audio.read(w.start, w.end), windows))


def fill_gap(gap: tuple[float, float], window: Window, min_window: float) -> tuple[float, float]:
    """The stretch to transcribe for a gap in the cached transcripts of `window`: the gap, reaching
    OVERLAP_S into the transcripts around it so the pieces can be joined in the middle of an overlap,
    and at least `min_window` long; never outside the window."""
    start, end = max(window.start, gap[0] - OVERLAP_S), min(window.end, gap[1] + OVERLAP_S)
    if end - start < min_window:
        middle = (start + end) / 2
        start, end = middle - min_window / 2, middle + min_window / 2
        if start < window.start:
            start, end = window.start, window.start + min_window
        if end > window.end:
            start, end = window.end - min_window, window.end
        start = max(start, window.start)
    return start, end


def transcribe_windows(
    ctx: Context,
    role: str,
    audio: AudioSource,
    windows: Sequence[Window],
    duration: float,
    label: str,
    *,
    stitch: bool = True,
    prompts: Mapping[Window, str] | None = None,
    variant: str | None = None,
) -> tuple[list[Detection], list[Word], tuple[int, int]]:
    """Transcribe the windows (trimmed to their speech) and find listed words in them.

    Cached transcripts are used first: what they reliably cover is neither read nor transcribed, only
    the gaps are, and the model is loaded only if there are gaps. Without `stitch`, a window is served
    from the cache only by one transcript heard with at least as much context (the wider re-check wants
    the whole window heard in one go). `prompts` gives windows a prompt of their own instead of the
    usual one, and `variant` names them in the cache. Returns the detections, the words heard, and how
    many windows the cache served entirely and in part."""
    store = ctx.transcripts(role, variant)
    min_window = ctx.config.analysis.targeted.min_window_s
    pieces: list[tuple[Window, Transcript]] = []
    todo: list[tuple[Window, float, float]] = []  # (the planned window, start, end) to transcribe
    complete = partial = 0
    for window in windows:
        found: list[Transcript] = []
        gaps = [(window.start, window.end)]
        if store and stitch:
            found, gaps = store.cover(window.start, window.end)
        elif store and (whole := store.window(window.start, window.end)) is not None:
            found, gaps = [whole], []
        pieces += [(window, transcript) for transcript in found]
        complete += not gaps
        partial += bool(gaps and found)
        if not gaps:
            continue
        if not found:
            todo.append((window, window.start, window.end))
        else:
            todo += [(window, *fill_gap(gap, window, min_window)) for gap in gaps]
    if todo:
        with ctx.ui.status("Reading audio"):
            samples = _read_all(audio, [Window(start, end) for _, start, end in todo])
            trimmed = [
                trim_to_speech(Clip(start, a), ctx.detect_speech)
                for (_, start, _), a in zip(todo, samples, strict=True)
            ]
        kept = [
            (t.clip, w) for t, (w, _, _) in zip(trimmed, todo, strict=True) if t.clip.duration >= MIN_CLIP_S
        ]
        clips = [clip for clip, _ in kept]
        heard: list[list[Word]] = []
        if clips:
            _, transcriber = ctx.transcriber(role)
            with ctx.ui.progress(label, sum(c.duration for c in clips)) as update:
                heard = _transcribe(
                    ctx,
                    transcriber,
                    clips,
                    [prompts.get(window, ctx.prompt) if prompts else ctx.prompt for _, window in kept],
                    update,
                )
        results = iter(heard)
        for (window, start, end), cut in zip(todo, trimmed, strict=True):
            clip = cut.clip
            words = tuple(next(results)) if clip.duration >= MIN_CLIP_S else ()
            transcript = Transcript(
                clip.start, clip.start + clip.duration, words, cut.clean_start, cut.clean_end
            )
            if store:  # even an empty one, so the next run does not read it again
                store.add_window(start, end, transcript)
            if clip.duration >= MIN_CLIP_S:
                pieces.append((window, transcript))
    if not pieces:
        return [], [], (complete, partial)
    detections, heard_words = detect_in_windows(
        ctx.lexicon,
        [Window(t.start, t.end, w.reasons, w.cues) for w, t in pieces],
        [list(t.words) for _, t in pieces],
        duration,
        [(t.clean_start, t.clean_end) for _, t in pieces],
    )
    return detections, heard_words, (complete, partial)


def _transcribe(
    ctx: Context,
    transcriber: Transcriber,
    clips: Sequence[Clip],
    prompts: Sequence[str | None],
    update: Progress,
) -> list[list[Word]]:
    """The words heard in each clip, with its own prompt. Clips that share a prompt go to the model
    together, so the usual case (one prompt) stays one batch."""
    groups: dict[str | None, list[int]] = {}
    for index, prompt in enumerate(prompts):
        groups.setdefault(prompt, []).append(index)
    heard: list[list[Word]] = [[] for _ in clips]
    done = 0.0
    for prompt, indexes in groups.items():
        part = [clips[i] for i in indexes]

        def progress(seconds: float, before: float = done) -> None:
            update(before + seconds)

        found = transcriber.transcribe(
            part, language=ctx.config.analysis.language, prompt=prompt, vad=False, on_progress=progress
        )
        for index, words in zip(indexes, found, strict=True):
            heard[index] = words
        done += sum(clip.duration for clip in part)
    return heard


def subtitle_prompt(ctx: Context, cues: Sequence[Cue]) -> str | None:
    """The usual prompt followed by what the subtitles say was said, with each masked word spelled out
    where the word list tells which word it hides ("f***" -> "fuck")."""
    said = []
    for cue in cues:
        for raw, _, _ in split_words(cue.text):
            token = normalize_token(raw)
            hidden = ctx.lexicon.unmask(token) if ctx.lexicon.is_masked(token) else None
            core = _CORE.search(raw)
            if hidden is not None and core is not None:
                hidden = hidden.capitalize() if core.group()[0].isupper() else hidden
                raw = raw[: core.start()] + hidden + raw[core.end() :]
            said.append(raw)
    return " ".join(part for part in (ctx.prompt, " ".join(said)) if part) or None


def recheck_with_subtitles(
    ctx: Context,
    role: str,
    audio: AudioSource,
    flags: Sequence[FlaggedCue],
    choice: SubtitleChoice,
    pad: float,
    duration: float,
    plan: Callable[[Sequence[Window]], list[Window]],
) -> tuple[list[Detection], int, tuple[int, int]]:
    """Listen again for the words the subtitles flagged and speech recognition still did not hear,
    telling the model what the subtitles say was said around them (DESIGN.md §6.9). Told the line,
    Whisper hears a word it missed far more often; it also sometimes writes the line's listed word where
    a milder one was said. So this runs only where the word would be muted anyway, and a detection
    counts only within a flagged cue. Returns the detections, the windows, and how many of them the
    cache served entirely and in part."""
    sync = choice.sync.model
    grow = ctx.config.analysis.targeted.expand_by_s
    windows = plan(
        [
            Window(w.start - grow, w.end + grow, frozenset({"prompted"}), w.cues)
            for w in flagged_windows(flags, sync, pad)
        ]
    )
    prompts: dict[Window, str] = {}
    for window in windows:
        said = [c for c in choice.cues if overlaps_span(cue_span(c, sync), (window.start, window.end))]
        prompt = subtitle_prompt(ctx, said)
        if prompt:
            prompts[window] = prompt
    digest = hashlib.sha256(choice.text.encode("utf-8")).hexdigest()[:12]
    found, _, cached = transcribe_windows(
        ctx,
        role,
        audio,
        windows,
        duration,
        "Re-checking with the subtitles",
        stitch=False,
        prompts=prompts,
        variant=f"subtitles:{digest}",
    )
    spans = [cue_span(flag.cue, sync, pad) for flag in flags]
    return [d for d in found if any(overlaps(d, span) for span in spans)], len(windows), cached


def unheard_words(
    flags: Sequence[FlaggedCue], found: Sequence[Detection], sync: SyncModel, pad: float
) -> list[FlaggedCue]:
    """The flags, each with only the words that `found` leaves unheard, for the re-check told the
    line: hearing one listed word of a cue's two leaves the other to estimate. Each detection accounts
    for one word of a cue it overlaps: one of the same term first, then any word left, such as a
    masked one."""
    spans = [cue_span(flag.cue, sync, pad) for flag in flags]
    order = sorted(range(len(found)), key=lambda d: found[d].start)
    used: set[int] = set()
    heard: set[tuple[int, int]] = set()  # (flag, word)
    for same_term in (True, False):
        for f, flag in enumerate(flags):
            for w, word in enumerate(flag.words):
                if (f, w) in heard:
                    continue
                for d in order:
                    if d in used or not overlaps(found[d], spans[f]):
                        continue
                    if found[d].term == word.term or not same_term:
                        used.add(d)
                        heard.add((f, w))
                        break
    left = []
    for f, flag in enumerate(flags):
        words = tuple(word for w, word in enumerate(flag.words) if (f, w) not in heard)
        if words:
            left.append(replace(flag, words=words))
    return left


def overlaps_span(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def transcribe_spans(
    ctx: Context,
    role: str,
    audio: AudioSource,
    spans: Sequence[tuple[float, float]],
    sync: SyncModel,
    duration: float,
) -> list[Word]:
    """The words heard around spans of the media timeline chosen after the analysis: the subtitle lines
    that context analysis mutes (DESIGN.md §17.5). Each span gets a window like a flagged cue's, with
    the reason "context"; what the cached transcripts cover is not transcribed again."""
    settings = ctx.config.analysis.targeted
    pad = search_padding(settings.window_padding_s, sync)
    windows = plan_windows(
        [Window(start - pad, end + pad, frozenset({"context"})) for start, end in spans],
        duration=duration,
        min_window=settings.min_window_s,
        max_window=settings.max_window_s,
        merge_gap=settings.merge_gap_s,
    )
    if not windows:
        return []
    _, heard, _ = transcribe_windows(ctx, role, audio, windows, duration, "Transcribing flagged lines")
    return heard


def merge_words(first: Sequence[Word], second: Sequence[Word]) -> list[Word]:
    """Words from two passes over overlapping audio, in time order. Where the passes heard the same
    audio, their words overlap in time (with slightly different edges); the second pass's are kept,
    since it heard that audio with more context."""
    later = sorted(second, key=lambda w: (w.start, w.end))
    starts = [w.start for w in later]
    reach = list(itertools.accumulate((w.end for w in later), max))  # the latest end so far
    kept = []
    for word in first:
        i = bisect.bisect_left(starts, word.end)  # later[:i] start before this word ends
        if not (i and reach[i - 1] > word.start):
            kept.append(word)
    return sorted([*kept, *later], key=lambda w: (w.start, w.end))


def _flag_counts(flags: Sequence[FlaggedCue]) -> dict[str, int]:
    return {reason: sum(reason in f.reasons for f in flags) for reason in ("lexicon", "masked", "hint")}


def analyse(
    ctx: Context,
    strategy: str,
    info: MediaInfo,
    audio: AudioSource,
    stream_index: int,
    workdir: Path,
    *,
    explicit: Path | None = None,
    speech: Callable[[Progress], Regions] | None = None,
    lap: Callable[[str], None] = lambda name: None,
) -> GuidedResult:
    """Run a subtitle-guided strategy. `speech` finds the speech in the whole track, which `hybrid`
    needs (from the decoded track, or from the cache)."""
    config = ctx.config
    settings = config.analysis.targeted
    duration = info.duration
    search = SubtitleSearch(info, config.subtitles, explicit=explicit, online=ctx.online(info))
    selection = select_subtitles(ctx, info, audio, stream_index, workdir, search)
    lap("subtitles")
    report: dict[str, Any] = {
        "subtitle_candidates": selection.tried,
        "subtitle_search": list(selection.notes),
    }
    if search.online is not None and "opensubtitles" in search.searched:
        report["opensubtitles"] = search.online.report
    if selection.chosen is None:
        raise Fallback(no_subtitles_reason(selection), report)
    choice = selection.chosen
    sync = choice.sync.model
    report["subtitle"] = _candidate_report(choice.candidate) | {
        "cues": len(choice.cues),
        "sync": _sync_report(choice.sync),
    }
    ctx.ui.info(
        f"Subtitles: {choice.candidate.label} · {len(choice.cues)} cues · {describe_sync(choice.sync)}"
    )

    flags = flag_cues(ctx.lexicon, choice.cues)
    pad = search_padding(settings.window_padding_s, sync)
    spans = flagged_windows(flags, sync, pad)
    uncovered: list[tuple[float, float]] = []
    if strategy == "hybrid":
        assert speech is not None
        with ctx.ui.progress("Finding speech", duration) as update:
            regions = speech(update)
        uncovered = uncovered_speech(regions, choice.cues, sync)
        spans += [Window(start, end, frozenset({"uncovered"})) for start, end in uncovered]
        lap("vad")

    def plan(raw: Sequence[Window]) -> list[Window]:
        return plan_windows(
            raw,
            duration=duration,
            min_window=settings.min_window_s,
            max_window=settings.max_window_s,
            merge_gap=settings.merge_gap_s,
        )

    windows = plan(spans)
    seconds = audio_seconds(windows)
    coverage = seconds / duration if duration else 0.0
    counts = _flag_counts(flags)
    report["windows"] = {
        "flagged_cues": counts,
        "uncovered_regions": len(uncovered),
        "count": len(windows),
        "audio_seconds": round(seconds, 1),
        "coverage": round(coverage, 4),
    }
    ctx.ui.info(
        f"Plan: {len(flags)} flagged cues ({counts['lexicon']} listed, {counts['masked']} masked, "
        f"{counts['hint']} hint)"
        + (f" + {len(uncovered)} unsubtitled speech regions" if strategy == "hybrid" else "")
        + f" → {len(windows)} windows · {seconds / 60:.1f} min of audio ({coverage:.1%})"
    )
    if coverage > settings.max_coverage and config.analysis.fallback_to_full:
        raise Fallback(
            f"the windows would cover {coverage:.0%} of the runtime (more than max_coverage, "
            f"{settings.max_coverage:.0%}), so transcribing everything is cheaper",
            report,
        )

    detections: list[Detection] = []
    heard: list[Word] = []
    words = 0
    model: ModelChoice | None = None
    if windows:
        model = ctx.choice(strategy)
        detections, heard, (complete, partial) = transcribe_windows(
            ctx, strategy, audio, windows, duration, "Transcribing"
        )
        words = len(heard)
        confirmed, unconfirmed = split_confirmed(flags, detections, sync, pad)
        if unconfirmed and settings.expand_by_s > 0:
            grow = settings.expand_by_s
            wider = plan(
                [
                    Window(w.start - grow, w.end + grow, frozenset({"expanded"}), w.cues)
                    for w in flagged_windows(unconfirmed, sync, pad)
                ]
            )
            report["windows"]["expanded"] = len(wider)
            more, again, (also, partly) = transcribe_windows(
                ctx, strategy, audio, wider, duration, "Re-checking", stitch=False
            )
            detections, words = dedupe(detections + more), words + len(again)
            heard = merge_words(heard, again)
            complete, partial = complete + also, partial + partly
        report["windows"]["cached"] = complete
        report["windows"]["partly_cached"] = partial
        lap("transcribe")
    confirmed, unconfirmed = split_confirmed(flags, detections, sync, pad)
    strong = len(confirmed) + len(unconfirmed)
    report["confirmation"] = {"strong_flags": strong, "confirmed": len(confirmed)}
    if strong >= MIN_FLAGS_TO_ESCALATE and 2 * len(confirmed) < strong and config.analysis.fallback_to_full:
        raise Fallback(
            f"speech recognition confirmed only {len(confirmed)} of {strong} flagged cues, "
            "so the subtitles do not match this audio",
            report,
        )

    resolution = settings.on_unconfirmed
    if unconfirmed and resolution != "skip":
        more, count, (complete, partial) = recheck_with_subtitles(
            ctx, strategy, audio, unconfirmed, choice, pad, duration, plan
        )
        report["windows"].update(
            prompted=count,
            cached=report["windows"].get("cached", 0) + complete,
            partly_cached=report["windows"].get("partly_cached", 0) + partial,
        )
        detections = dedupe(detections + more)
        before = len(unconfirmed)
        unconfirmed = unheard_words(unconfirmed, more, sync, pad)
        report["confirmation"]["confirmed_with_subtitles"] = before - len(unconfirmed)
        if model is None:
            model = ctx.choice(strategy)
    report["unconfirmed"] = []
    for flag in unconfirmed:
        found = resolve_unconfirmed(flag, resolution, sync, duration, cues=choice.cues, heard=heard, pad=pad)
        detections += found
        entry: dict[str, Any] = {"cue": flag.cue.index, "text": flag.cue.text, "resolution": resolution}
        if resolution == "estimate" and found:
            entry["placed_by"] = sorted({placed_by(d) for d in found})
        report["unconfirmed"].append(entry)
    detections = attribute(dedupe(detections), flags, sync, pad)
    return GuidedResult(detections, words, model, report, choice, heard)
