"""Where a flagged word was said, when speech recognition did not hear it (DESIGN.md §6.9).

The subtitles say what was said, and speech recognition says when it heard the rest. Lining the two
up word by word leaves the unheard word in a gap: between the heard words that match its neighbours in
the subtitles, whatever was heard in between ("heck" for "hell"). Unlike the word's position in the
cue's text, this does not assume that the text spreads evenly over the cue's time, which fails when a
cue holds two lines or a pause. The recognizer's own times are rough next to a word it missed: it
stretches the heard word beside it over the missed one. So each neighbour gives up what it lasts beyond
what its letters need at the speaking rate."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from video_beep_remover.detect.normalize import normalize_token, split_words
from video_beep_remover.detect.planner import FlaggedCue, FlaggedWord, cue_span
from video_beep_remover.models import Cue, SyncModel, Word

MIN_SPAN_S = 0.2  # a gap narrower than this is widened about its middle: neighbours' edges are rough
SLACK_S = 0.3  # a placement is kept within this of its own cue, plus three times the sync error
_NOT_WORD = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class _Token:
    key: str
    cue: int  # the cue's index
    start: int  # characters into the cue's text
    end: int


def _key(raw: str) -> str:
    return _NOT_WORD.sub("", normalize_token(raw))


def _tokens(cues: Sequence[Cue]) -> list[_Token]:
    return [
        _Token(key, cue.index, start, end)
        for cue in cues
        for raw, start, end in split_words(cue.text)
        if (key := _key(raw))
    ]


def _length(tokens: Sequence[_Token]) -> int:
    """Characters spoken for these tokens, with a space between each."""
    return sum(token.end - token.start + 1 for token in tokens)


def place(
    word: FlaggedWord,
    flag: FlaggedCue,
    cues: Sequence[Cue],
    heard: Sequence[Word],
    sync: SyncModel,
    pad: float,
) -> tuple[float, float] | None:
    """Where `word` of `flag` was said, from the words heard around its cue, or None when they do not
    line up with the subtitles.

    The cues near the flagged one are lined up with the words heard over the same stretch, so that
    the words of neighbouring lines are matched to their own cues. A word between two matched words
    is placed by its share of the characters between them, over the time between them, whatever was
    heard there instead. Past the last matched word, the speaking rate extends the gap."""
    low, high = cue_span(flag.cue, sync, pad)
    near = sorted(
        {cue.index: cue for cue in [*cues, flag.cue] if _overlap(cue_span(cue, sync), (low, high))}.values(),
        key=lambda cue: (cue.start, cue.index),
    )
    tokens = _tokens(near)
    targets = [
        i
        for i, token in enumerate(tokens)
        if token.cue == flag.cue.index and token.start < word.end and word.start < token.end
    ]
    words = sorted((w for w in heard if low <= (w.start + w.end) / 2 <= high and _key(w.text)), key=_start)
    if not targets or not words:
        return None
    matcher = SequenceMatcher(None, [t.key for t in tokens], [_key(w.text) for w in words], autojunk=False)
    blocks = matcher.get_opcodes()
    matched = [(i1 + k, j1 + k) for tag, i1, i2, j1, _ in blocks if tag == "equal" for k in range(i2 - i1)]
    if not matched:
        return None
    own = [(i, j) for i, j in matched if tokens[i].cue == flag.cue.index]
    rate = _rate(tokens, words, own) or _rate(tokens, words, matched) or _cue_rate(flag.cue, sync)

    def stretch(word: Word) -> float:
        """How much longer `word` lasts than its letters need at the speaking rate. The recognizer
        stretches a heard word over a sound it could not transcribe next to it."""
        return max(0.0, word.end - word.start - (len(_key(word.text)) + 1) * rate)

    def locate(index: int) -> tuple[float, float]:
        tag, i1, i2, j1, j2 = next(b for b in blocks if b[1] <= index < b[2])
        if tag == "equal":
            heard_word = words[j1 + index - i1]
            return heard_word.start, heard_word.end
        # Between the matched words either side (opcodes alternate with "equal" ones), each giving up
        # the part it was stretched over. Words heard in between ("heck") do not narrow it.
        before, through, total = (_length(tokens[i1:k]) for k in (index, index + 1, i2))
        start = words[j1 - 1].end - stretch(words[j1 - 1]) if j1 > 0 else None
        end = words[j2].start + stretch(words[j2]) if j2 < len(words) else None
        if start is None:
            start = words[j1].start if j2 > j1 else (end or 0.0) - total * rate
        if end is None:
            end = words[j2 - 1].end if j2 > j1 else start + total * rate
        span = max(0.0, end - start)
        return start + span * before / total, start + span * through / total

    start, end = locate(targets[0])[0], locate(targets[-1])[1]
    # A long gap (a pause, or words the recognizer dropped) says little: the cue's own time bounds it.
    first, last = cue_span(flag.cue, sync, SLACK_S + 3 * sync.error)
    if end <= first or last <= start:
        return None  # lined up with the wrong words
    start, end = max(start, first), min(end, last)
    if end - start < MIN_SPAN_S:
        middle = (start + end) / 2
        start, end = middle - MIN_SPAN_S / 2, middle + MIN_SPAN_S / 2
    return start, end


def _start(word: Word) -> float:
    return word.start


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _rate(
    tokens: Sequence[_Token], words: Sequence[Word], matched: Sequence[tuple[int, int]]
) -> float | None:
    """Seconds per character from the first matched word to the last."""
    if len(matched) < 2:
        return None
    (first, heard_first), (last, heard_last) = matched[0], matched[-1]
    seconds = words[heard_last].end - words[heard_first].start
    characters = _length(tokens[first : last + 1])
    return seconds / characters if last > first and seconds > 0 else None


def _cue_rate(cue: Cue, sync: SyncModel) -> float:
    start, end = cue_span(cue, sync)
    return max(0.0, end - start) / max(1, len(cue.text))
