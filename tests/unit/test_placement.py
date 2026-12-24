"""Placing a flagged word that speech recognition did not hear among the words it did (§6.9)."""

import pytest

from video_beep_remover.detect.confirm import placed_by, resolve_unconfirmed
from video_beep_remover.detect.placement import MIN_SPAN_S, place
from video_beep_remover.detect.planner import FlaggedCue, FlaggedWord
from video_beep_remover.models import Cue, SyncModel, Word

SYNC = SyncModel()
PAD = 1.5
RATE = 0.06  # seconds per character, a space included


def speak(text: str, start: float) -> list[Word]:
    """The words of `text` one after another, each as long as its letters need at RATE."""
    words, time = [], start
    for part in text.split():
        length = (len(part) + 1) * RATE
        words.append(Word(" " + part, time, time + length, 0.9))
        time += length
    return words


def flagged(cue: Cue, word: str, term: str = "hell", category: str = "mild") -> FlaggedCue:
    start = cue.text.index(word)
    return FlaggedCue(cue, frozenset({"lexicon"}), (FlaggedWord(start, start + len(word), term, category),))


def heard(words: list[Word], instead: dict[str, str]) -> list[Word]:
    """The words, with some heard differently ("" for not heard at all)."""
    return [
        Word(" " + instead.get(w.text.strip(), w.text.strip()), w.start, w.end, w.probability)
        for w in words
        if instead.get(w.text.strip(), w.text.strip())
    ]


def at(words: list[Word], text: str) -> tuple[float, float]:
    word = next(w for w in words if w.text.strip() == text)
    return word.start, word.end


LINE = "What the hell is going on over there"


def test_a_word_not_heard_lies_in_the_gap_it_left() -> None:
    cue = Cue(1, 10.0, 13.0, LINE)
    said = speak(LINE, 10.2)
    flag = flagged(cue, "hell")
    assert place(flag.words[0], flag, [cue], heard(said, {"hell": ""}), SYNC, PAD) == pytest.approx(
        at(said, "hell")
    )


def test_a_word_heard_as_another_is_placed_where_that_was_heard() -> None:
    cue = Cue(1, 10.0, 13.0, LINE)
    said = speak(LINE, 10.2)
    flag = flagged(cue, "hell")
    found = place(flag.words[0], flag, [cue], heard(said, {"hell": "heck"}), SYNC, PAD)
    assert found == pytest.approx(at(said, "hell"))


def test_a_stretch_heard_differently_is_shared_by_its_characters() -> None:
    text = "Get the f*** out of here"
    cue = Cue(1, 10.0, 13.0, text)
    said = speak(text, 10.0)
    flag = FlaggedCue(cue, frozenset({"masked"}), (FlaggedWord(8, 12, "f***", "masked"),))
    found = place(flag.words[0], flag, [cue], heard(said, {"the": "", "f***": "her"}), SYNC, PAD)
    assert found == pytest.approx(at(said, "f***"))


def test_a_neighbour_stretched_over_the_missed_word_gives_it_back() -> None:
    text = "That was a damn fine cup of coffee"
    cue = Cue(1, 10.0, 13.0, text)
    said = speak(text, 10.0)
    damn = at(said, "damn")
    # The recognizer made "fine" start where "damn" did.
    words = [
        Word(" fine", damn[0], w.end, w.probability) if w.text.strip() == "fine" else w
        for w in said
        if w.text.strip() != "damn"
    ]
    flag = flagged(cue, "damn", "damn")
    assert place(flag.words[0], flag, [cue], words, SYNC, PAD) == pytest.approx(damn)


def test_the_lines_around_the_cue_are_matched_to_their_own_cues() -> None:
    before = Cue(1, 8.0, 9.4, "We found the lantern")
    cue = Cue(2, 9.4, 10.8, "Hell it is late")
    said = speak("We found the lantern", 8.1) + speak("Hell it is late", 9.36)
    flag = flagged(cue, "Hell")
    found = place(flag.words[0], flag, [before, cue], heard(said, {"Hell": "Heck"}), SYNC, PAD)
    assert found == pytest.approx(at(said, "Hell"))


def test_a_cue_of_two_lines_does_not_spread_the_word_over_both() -> None:
    text = "Where are you going? Get the f*** out"
    cue = Cue(1, 10.0, 14.0, text)
    said = speak("Where are you going?", 10.1) + speak("Get the f*** out", 12.4)  # a pause in the cue
    flag = FlaggedCue(cue, frozenset({"masked"}), (FlaggedWord(29, 33, "f***", "masked"),))
    found = place(flag.words[0], flag, [cue], heard(said, {"f***": ""}), SYNC, PAD)
    assert found == pytest.approx(at(said, "f***"))


def test_a_long_gap_is_bounded_by_the_cue_itself() -> None:
    before = Cue(1, 2.0, 4.0, "We found the lantern")
    cue = Cue(2, 10.0, 10.6, "Damn!")
    after = Cue(3, 16.0, 18.0, "It is late again")
    words = speak("We found the lantern", 2.1) + speak("It is late again", 16.1)
    flag = flagged(cue, "Damn", "damn")
    found = place(flag.words[0], flag, [before, cue, after], words, SYNC, pad=8.0)
    assert found == pytest.approx((9.7, 10.9))  # the cue ± 0.3 s


def test_past_the_last_heard_word_the_speaking_rate_extends_the_gap() -> None:
    text = "I do not give a damn"
    cue = Cue(1, 10.0, 13.0, text)
    said = speak(text, 10.1)
    flag = flagged(cue, "damn", "damn")
    found = place(flag.words[0], flag, [cue], heard(said, {"damn": ""}), SYNC, PAD)
    assert found == pytest.approx(at(said, "damn"))


def test_a_narrow_gap_is_widened_about_its_middle() -> None:
    cue = Cue(1, 10.0, 13.0, LINE)
    said = speak(LINE, 10.2)
    hell = at(said, "hell")
    # Neighbours that close in on the missing word, and are no longer than their letters need.
    words = [w for w in said if w.text.strip() != "hell"]
    words = [
        Word(w.text, w.start + 0.1, w.end + 0.1, w.probability) if w.end <= hell[0] else w for w in words
    ]
    words = [
        Word(w.text, w.start - 0.15, w.end - 0.15, w.probability) if w.start >= hell[1] else w for w in words
    ]
    flag = flagged(cue, "hell")
    middle = (hell[0] + 0.1 + hell[1] - 0.15) / 2
    found = place(flag.words[0], flag, [cue], words, SYNC, PAD)
    assert found == pytest.approx((middle - MIN_SPAN_S / 2, middle + MIN_SPAN_S / 2), abs=0.01)


@pytest.mark.parametrize(
    "words",
    [
        [],
        speak("Completely different words entirely", 10.0),  # nothing lines up
        heard(speak(LINE, 30.0), {"hell": ""}),  # heard far from the cue
    ],
)
def test_words_that_do_not_line_up_place_nothing(words: list[Word]) -> None:
    cue = Cue(1, 10.0, 13.0, LINE)
    flag = flagged(cue, "hell")
    assert place(flag.words[0], flag, [cue], words, SYNC, PAD) is None


def test_the_sync_maps_the_cues_onto_the_heard_words() -> None:
    cue = Cue(1, 10.0, 13.0, LINE)
    said = speak(LINE, 22.2)
    flag = flagged(cue, "hell")
    found = place(flag.words[0], flag, [cue], heard(said, {"hell": ""}), SyncModel(offset=12.0), PAD)
    assert found == pytest.approx(at(said, "hell"))


def test_an_estimate_mutes_both_guesses_where_they_meet() -> None:
    text = "What the hell is going on I do not give a damn"
    cue = Cue(1, 10.0, 13.0, text)
    flag = FlaggedCue(
        cue,
        frozenset({"lexicon"}),
        (FlaggedWord(9, 13, "hell", "mild"), FlaggedWord(42, 46, "damn", "mild")),
    )
    said = speak(text, 10.4)  # the line starts 0.4 s into its cue and ends 0.2 s before it
    words = heard(said, {"hell": "", "damn": ""})
    hell, damn = resolve_unconfirmed(flag, "estimate", SYNC, 100.0, cues=[cue], heard=words, pad=PAD)
    per_char = 3.0 / len(text)
    for detection, word, offset in ((hell, "hell", 9), (damn, "damn", 42)):
        start, end = at(said, word)
        guess = (10.0 + offset * per_char, 10.0 + (offset + 4) * per_char)
        assert detection.start == pytest.approx(min(start, guess[0]) - 0.3)
        assert detection.end == pytest.approx(max(end, guess[1]) + 0.3)
    assert (hell.confidence, hell.source, hell.heard, placed_by(hell)) == (
        0.4,
        "estimate",
        "hell",
        "heard words",
    )
    guess, _ = resolve_unconfirmed(flag, "estimate", SYNC, 100.0, cues=[cue], heard=[], pad=PAD)
    assert (guess.confidence, placed_by(guess)) == (0.2, "cue text")
    assert (guess.start, guess.end) == (
        pytest.approx(10.0 + 9 * per_char - 0.3),
        pytest.approx(10.0 + 13 * per_char + 0.3),
    )


def test_an_estimate_trusts_the_heard_words_where_a_cue_holds_two_lines() -> None:
    text = "Where are you going? I have to see the old harbour before dark. Get the f*** out"
    cue = Cue(1, 10.0, 20.0, text)  # the reply comes right away, and the cue lingers long after it
    said = speak("Where are you going? I have to see the old harbour before dark.", 10.1) + speak(
        "Get the f*** out", 14.2
    )
    start = text.index("f***")
    flag = FlaggedCue(cue, frozenset({"masked"}), (FlaggedWord(start, start + 4, "f***", "masked"),))
    [estimate] = resolve_unconfirmed(
        flag, "estimate", SYNC, 100.0, cues=[cue], heard=heard(said, {"f***": ""}), pad=PAD
    )
    word = at(said, "f***")
    assert (estimate.start, estimate.end) == (pytest.approx(word[0] - 0.3), pytest.approx(word[1] + 0.3))
