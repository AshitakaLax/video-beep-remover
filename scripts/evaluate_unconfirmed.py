"""Measure what becomes of listed words that the subtitles show and Whisper misses (DESIGN.md Appendix C).

Each trial synthesizes a line of the synthetic set (make_synthetic_set.py) that holds a listed word,
between two neutral lines, with espeak-ng, and adds pink noise. The listed word is quietened, so that
Whisper misses it, or said in its softened form ("frick" for "fuck"). Then:

- prompts: how often Whisper hears the quietened word with the usual prompt, and with the window's
  subtitles added as the re-check does (§6.9); and how often it writes the listed word where the
  softened one was said;
- estimates: for each word Whisper missed, how much of it each estimate mutes, with the default padding:
  by its position in the cue's text, together with the heard words (detect/placement.py), and with
  --align by forced alignment of the cue's text (the [align] extra). Cues are timed tightly or loosely,
  or loosely holding the line before too ("two-line").

    python scripts/evaluate_unconfirmed.py --model base.en --trials 4 [--align]
"""

import argparse
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from make_synthetic_set import FILLER, LINES, SOFTENED, pink_noise, trim

from video_beep_remover.asr.base import build_prompt
from video_beep_remover.config import load_config
from video_beep_remover.detect.confirm import resolve_unconfirmed
from video_beep_remover.detect.lexicon import compile_lexicon
from video_beep_remover.detect.matcher import detect_in_words
from video_beep_remover.detect.normalize import split_words
from video_beep_remover.detect.planner import FlaggedCue, flag_cues
from video_beep_remover.models import Cue, SyncModel, Word

RATE = 16_000
VOICES = ["en-us", "en-gb", "en-us+f3", "en-us+m3"]
SNR_DB = 8.0
CONFIG = load_config(env={}).config
LEXICON = compile_lexicon(CONFIG.lexicon)
PROMPT = build_prompt("auto", LEXICON)
PAD = (CONFIG.censor.pad_before_ms / 1000, CONFIG.censor.pad_after_ms / 1000)


def speak(text: str, voice: str, folder: Path) -> np.ndarray:
    raw, path = folder / "raw.wav", folder / "16k.wav"
    subprocess.run(["espeak-ng", "-v", voice, "-w", str(raw), text], check=True, capture_output=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ar", str(RATE), str(path)], check=True
    )
    with wave.open(str(path)) as audio:
        return trim(np.frombuffer(audio.readframes(audio.getnframes()), np.int16).astype(np.float32) / 32768)


def scene(
    line: str, before: str, after: str, voice: str, how: str, rng: np.random.Generator, folder: Path
) -> tuple[np.ndarray, tuple[float, float], list[Cue]]:
    """Three lines in noise, the middle one with its listed word quietened by `how` dB or "soft"ened;
    the word's true time; and cues, tight or "loose"."""
    pieces, time, truth, cues = [np.zeros(RATE // 2, np.float32)], 0.5, (0.0, 0.0), []
    for number, sentence in enumerate((before, line, after), 1):
        start = time
        for part in filter(
            None, (p.strip() for p in sentence.replace("[", "|[").replace("]", "]|").split("|"))
        ):
            listed, word = part.startswith("["), part.strip("[]")
            audio = speak(SOFTENED[word] if listed and how == "soft" else word, voice, folder)
            if listed and how != "soft":
                audio = audio * 10 ** (float(how) / 20)
            if listed:
                truth = (time, time + len(audio) / RATE)
            pieces += [audio, np.zeros(int(RATE * 0.07), np.float32)]
            time += len(audio) / RATE + 0.07
        cues.append(Cue(number, start, time, sentence.replace("[", "").replace("]", "")))
        pieces.append(np.zeros(int(RATE * 0.8), np.float32))
        time += 0.8
    mix = np.concatenate(pieces)
    level = np.sqrt(np.mean(mix[np.abs(mix) > 1e-3] ** 2))
    mix = mix + pink_noise(mix.size, rng) * level / 10 ** (SNR_DB / 20)
    return (mix / max(1.0, np.abs(mix).max() / 0.9)).astype(np.float32), truth, cues


def retime(cues: list[Cue], timing: str, rng: np.random.Generator) -> list[Cue]:
    """Cues shown 0.15 s before the speech and 0.25 s after it ("tight"), or up to 0.5 s before and
    0.3-1.5 s after ("loose"), as subtitles often are; "two-line" also joins the line before to the
    flagged line's cue."""
    if timing == "tight":
        return [Cue(c.index, c.start - 0.15, c.end + 0.25, c.text) for c in cues]
    loose = [
        Cue(c.index, c.start - rng.uniform(0.0, 0.5), c.end + rng.uniform(0.3, 1.5), c.text) for c in cues
    ]
    if timing == "two-line":
        return [Cue(2, loose[0].start, loose[1].end, f"{loose[0].text} {loose[1].text}"), loose[2]]
    return loose


def heard_listed(words: list[Word], truth: tuple[float, float]) -> bool:
    return any(d.start < truth[1] + 0.3 and truth[0] - 0.3 < d.end for d in detect_in_words(LEXICON, words))


def muted(span: tuple[float, float], truth: tuple[float, float]) -> tuple[bool, float, float]:
    """Whether all the word is muted, the share muted, and how long the mute is, with the padding."""
    start, end = span[0] - PAD[0], span[1] + PAD[1]
    inside = max(0.0, min(end, truth[1]) - max(start, truth[0]))
    return inside >= truth[1] - truth[0] - 1e-6, inside / (truth[1] - truth[0]), end - start


def aligned(aligner: Any, audio: np.ndarray, flag: FlaggedCue) -> tuple[float, float] | None:
    """The flagged word's time from forced alignment of its cue's text to the cue's audio."""
    import whisperx

    model, metadata = aligner
    first = max(0.0, flag.cue.start - 0.3)
    clip = np.ascontiguousarray(audio[int(first * RATE) : int((flag.cue.end + 0.3) * RATE)])
    tokens = split_words(flag.cue.text)
    text = " ".join(raw for raw, _, _ in tokens)
    result = whisperx.align(
        [{"start": 0.0, "end": len(clip) / RATE, "text": text}], model, metadata, clip, "cpu"
    )
    found = [w for segment in result["segments"] for w in segment.get("words", [])]
    word = flag.words[0]
    picked = [found[i] for i, (_, a, b) in enumerate(tokens) if a < word.end and word.start < b]
    if len(found) != len(tokens) or "start" not in picked[0] or "end" not in picked[-1]:
        return None
    return first + picked[0]["start"], first + picked[-1]["end"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trials", type=int, default=4, help="voices per line (6 lines each)")
    parser.add_argument("--quieter", type=float, default=16.0, help="dB the word is quietened for prompts")
    parser.add_argument("--missed", type=float, default=30.0, help="dB the word is quietened for estimates")
    parser.add_argument("--align", action="store_true", help="also try forced alignment (the [align] extra)")
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    model = WhisperModel(
        args.model, device=args.device, compute_type="int8" if args.device == "cpu" else "float16"
    )
    aligner = None
    if args.align:
        import whisperx

        aligner = whisperx.load_align_model("en", "cpu")

    def transcribe(audio: np.ndarray, prompt: str | None) -> list[Word]:
        segments, _ = model.transcribe(
            audio, language="en", word_timestamps=True, beam_size=5, condition_on_previous_text=False,
            initial_prompt=prompt,
        )  # fmt: skip
        return [Word(w.word, w.start, w.end, w.probability) for s in segments for w in s.words or ()]

    flagged = [line for line in LINES if "[" in line]
    prompts: dict[tuple[str, str], list[bool]] = {}
    estimates: dict[tuple[str, str], list[tuple[bool, float, float]]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(args.trials):
            for i, line in enumerate(flagged):
                voice = VOICES[(i + trial) % len(VOICES)]
                before, after = (
                    FILLER[(3 * i + trial) % len(FILLER)],
                    FILLER[(3 * i + 11 + trial) % len(FILLER)],
                )
                said = f"{before} {line.replace('[', '').replace(']', '')} {after}"
                rng = np.random.default_rng(1000 * trial + i)
                for how in (str(-args.quieter), "soft"):
                    audio, truth, _ = scene(line, before, after, voice, how, rng, Path(tmp))
                    for name, prompt in (("usual", PROMPT), ("with the subtitles", f"{PROMPT} {said}")):
                        prompts.setdefault((how, name), []).append(
                            heard_listed(transcribe(audio, prompt), truth)
                        )
                audio, truth, cues = scene(line, before, after, voice, str(-args.missed), rng, Path(tmp))
                words = transcribe(audio, PROMPT)
                if heard_listed(words, truth):
                    continue
                for timing in ("tight", "loose", "two-line"):
                    timed = retime(cues, timing, rng)
                    [flag] = [f for f in flag_cues(LEXICON, timed) if f.cue.index == 2]
                    for name, heard in (("cue text", []), ("with heard words", words)):
                        [estimate] = resolve_unconfirmed(
                            flag, "estimate", SyncModel(), 1e6, cues=timed, heard=heard
                        )
                        estimates.setdefault((timing, name), []).append(
                            muted((estimate.start, estimate.end), truth)
                        )
                    if aligner is not None:
                        found = aligned(aligner, audio, flag)
                        span = (found[0] - 0.3, found[1] + 0.3) if found else (estimate.start, estimate.end)
                        estimates.setdefault((timing, "forced alignment"), []).append(muted(span, truth))

    print(f"Whisper {args.model}, {args.trials * len(flagged)} trials each")
    for (how, name), hits in prompts.items():
        what = (
            f"quietened by {args.quieter:g} dB, heard" if how != "soft" else "softened, listed word written"
        )
        print(f"  prompt {name:20} {what}: {sum(hits)} / {len(hits)}")
    for (timing, name), rows in estimates.items():
        table = np.array(rows, dtype=float)
        print(
            f"  {timing:8} {name:16} n={len(rows):2}  whole word {table[:, 0].mean():4.0%}  "
            f"share {table[:, 1].mean():4.0%}  muted {table[:, 2].mean():.2f} s"
        )


if __name__ == "__main__":
    main()
