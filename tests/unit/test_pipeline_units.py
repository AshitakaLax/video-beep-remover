import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from video_beep_remover import guided
from video_beep_remover.asr.base import Clip, build_prompt
from video_beep_remover.asr.faster_whisper import resolve_anchor_model, resolve_model
from video_beep_remover.config.schema import Category, LexiconConfig, TranscriptionConfig
from video_beep_remover.detect.lexicon import compile_lexicon
from video_beep_remover.detect.planner import FlaggedCue, FlaggedWord
from video_beep_remover.errors import ConfigError
from video_beep_remover.models import Cue, Detection, SyncModel
from video_beep_remover.outputs import resolve_output
from video_beep_remover.pipeline import KEEP_MARKER, STALE_AFTER_S, remove_stale_workdirs

MOVIE = Path("/videos/The Movie (2019).mkv")


def test_output_follows_the_template_next_to_the_input() -> None:
    assert resolve_output(MOVIE, "{stem}.clean{ext}", None, many=False) == Path(
        "/videos/The Movie (2019).clean.mkv"
    )


def test_explicit_output_file_or_directory(tmp_path: Path) -> None:
    assert resolve_output(MOVIE, "{stem}.clean{ext}", tmp_path / "x.mkv", many=False) == tmp_path / "x.mkv"
    assert (
        resolve_output(MOVIE, "{stem}.clean{ext}", tmp_path, many=False)
        == tmp_path / "The Movie (2019).clean.mkv"
    )
    assert resolve_output(MOVIE, "{stem}{ext}", tmp_path / "new", many=True) == tmp_path / "new" / MOVIE.name


def test_output_path_without_extension_is_a_new_directory(tmp_path: Path) -> None:
    target = tmp_path / "not-yet-created"
    assert (
        resolve_output(MOVIE, "{stem}.clean{ext}", target, many=False)
        == target / "The Movie (2019).clean.mkv"
    )


def test_absolute_templates_and_bad_placeholders() -> None:
    assert resolve_output(MOVIE, "/out/{stem}{ext}", None, many=False) == Path("/out/The Movie (2019).mkv")
    with pytest.raises(ConfigError, match="placeholder"):
        resolve_output(MOVIE, "{name}{ext}", None, many=False)


def test_prompt_settings() -> None:
    lexicon = compile_lexicon(
        LexiconConfig(
            categories={
                "strong": Category(
                    terms=["*fuck*", "son of a bitch", "re:^f+", "*shit*", "christ's", "tits|boobs"]
                ),
                "off": Category(enabled=False, terms=["damn"]),
            }
        )
    )
    assert build_prompt("", lexicon) is None
    assert build_prompt("Custom words.", lexicon) == "Custom words."
    assert build_prompt("auto", lexicon) == "Fuck, shit, tits."


def test_auto_model_depends_on_device_strategy_and_language(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = TranscriptionConfig(device="cpu")
    assert resolve_model(cpu, strategy="full", language="en").name == "small.en"
    assert resolve_model(cpu, strategy="full", language="de").name == "small"
    assert resolve_model(cpu, strategy="targeted", language="en").name == "large-v3-turbo"
    choice = resolve_model(cpu, strategy="full", language="en")
    assert (choice.compute_type, choice.batched) == ("int8", False)

    monkeypatch.setattr("video_beep_remover.asr.faster_whisper.cuda_available", lambda: True)
    gpu = resolve_model(TranscriptionConfig(), strategy="full", language="en")
    assert (gpu.name, gpu.device, gpu.compute_type, gpu.batched) == (
        "large-v3-turbo",
        "cuda",
        "float16",
        True,
    )

    explicit = TranscriptionConfig(device="cpu", model="medium", compute_type="float32")
    assert resolve_model(explicit, strategy="full", language="en").describe() == "medium (cpu, float32)"


def test_anchor_model_is_small_and_matches_the_language() -> None:
    cpu = TranscriptionConfig(device="cpu")
    assert resolve_anchor_model(cpu, language="en").describe() == "base.en (cpu, int8)"
    assert resolve_anchor_model(cpu, language="de").name == "base"
    assert not resolve_anchor_model(TranscriptionConfig(device="cuda"), language="en").batched


def test_temporary_folders_that_dead_runs_left_are_swept() -> None:
    """A run that is killed, or runs out of memory, cleans up nothing."""
    temp = Path(tempfile.gettempdir())  # the test's own (conftest.py)
    folders = {name: temp / name for name in ("vbr-old", "vbr-busy", "vbr-kept", "other-old")}
    for folder in folders.values():
        folder.mkdir()
        (folder / "audio.f32").write_bytes(b"\0" * 64)
    (folders["vbr-kept"] / KEEP_MARKER).touch()  # --keep-temp
    long_ago = time.time() - STALE_AFTER_S - 60
    for folder in folders.values():
        for path in (folder, *folder.iterdir()):
            os.utime(path, (long_ago, long_ago))
    os.utime(folders["vbr-busy"] / "audio.f32")  # still being written
    assert remove_stale_workdirs() == 1
    assert sorted(p.name for p in temp.iterdir()) == ["other-old", "vbr-busy", "vbr-kept"]


def _guided_context(prompt: str | None) -> "guided.Context":
    from video_beep_remover.config.schema import Config
    from video_beep_remover.ui import NullUI

    lexicon = compile_lexicon(LexiconConfig(categories={"strong": Category(terms=["*fuck*", "*shit*"])}))
    return guided.Context(
        config=Config(),
        lexicon=lexicon,
        prompt=prompt,
        ui=NullUI(),
        ff=None,  # type: ignore[arg-type]
        transcriber=lambda role: (None, None),  # type: ignore[arg-type,return-value]
        detect_speech=lambda audio, on_progress=None: [],
    )


def test_the_subtitle_prompt_spells_out_masked_words() -> None:
    cues = [Cue(1, 1.0, 2.0, "Get the F***ing truck!"), Cue(2, 3.0, 4.0, "Oh, sh*t...\nnot again (f***)")]
    context = _guided_context("Fuck, shit.")
    assert (
        guided.subtitle_prompt(context, cues)
        == "Fuck, shit. Get the Fucking truck! Oh, shit not again (fuck)"
    )
    # Masks that hide no letter, and words the list does not know, stay as they are.
    unknown = [Cue(1, 1.0, 2.0, "You *** b*****d")]
    assert guided.subtitle_prompt(_guided_context(None), unknown) == "You *** b*****d"
    assert guided.subtitle_prompt(_guided_context(None), []) is None


def test_clips_with_their_own_prompts_go_to_the_model_by_prompt() -> None:
    from helpers import FakeTranscriber, say

    model = FakeTranscriber(say("one two three four", 0.0, 4.0))
    clips = [Clip(start, np.zeros(16_000, np.float32)) for start in (0.0, 1.0, 2.0, 3.0)]
    done: list[float] = []
    heard = guided._transcribe(_guided_context(None), model, clips, ["a", None, "a", "b"], done.append)
    assert [[w.text.strip() for w in words] for words in heard] == [["one"], ["two"], ["three"], ["four"]]
    assert [(call["start"], call["prompt"]) for call in model.calls] == [
        (0.0, "a"),
        (2.0, "a"),
        (1.0, None),
        (3.0, "b"),
    ]
    assert done == [1.0, 2.0, 3.0, 4.0]  # progress over all the clips, never back


@pytest.mark.parametrize(
    ("token", "word"),
    [("f***", "fuck"), ("f***ing", "fucking"), ("sh*t", "shit"), ("***", None), ("d**n", None)],
)
def test_masked_tokens_are_spelled_out_from_the_enabled_words(token: str, word: str | None) -> None:
    lexicon = compile_lexicon(
        LexiconConfig(
            categories={
                "strong": Category(terms=["*fuck*", "*shit*"]),
                "mild": Category(enabled=False, terms=["damn"]),
            }
        )
    )
    assert lexicon.unmask(token) == word


def test_the_re_check_told_the_line_confirms_only_the_words_it_heard() -> None:
    two = FlaggedCue(
        Cue(1, 10.0, 12.0, "Fucking hell, man"),
        frozenset({"lexicon"}),
        (FlaggedWord(0, 7, "fuck*", "strong"), FlaggedWord(8, 12, "hell", "mild")),
    )
    masked = FlaggedCue(
        Cue(2, 12.5, 14.0, "Get the f*** out"), frozenset({"masked"}), (FlaggedWord(8, 12, "f***", "masked"),)
    )

    def heard(start: float, term: str) -> Detection:
        return Detection(start, start + 0.3, term, term, "strong", 0.9)

    def words(flags: list[FlaggedCue]) -> list[tuple[int, list[str]]]:
        return [(flag.cue.index, [word.term for word in flag.words]) for flag in flags]

    sync, pad = SyncModel(), 1.0
    assert words(guided.unheard_words([two, masked], [], sync, pad)) == [
        (1, ["fuck*", "hell"]),
        (2, ["f***"]),
    ]
    # "hell" alone: "Fucking" is still to estimate, and the cue after it is untouched by the detection
    # its padding reaches.
    assert words(guided.unheard_words([two, masked], [heard(11.0, "hell")], sync, pad)) == [
        (1, ["fuck*"]),
        (2, ["f***"]),
    ]
    # The masked word takes what no word of its term claims, and a cue counts each detection once.
    found = [heard(10.2, "fuck*"), heard(11.0, "hell"), heard(13.2, "fuck*")]
    assert words(guided.unheard_words([two, masked], found, sync, pad)) == []
    assert words(guided.unheard_words([two, masked], found[1:], sync, pad)) == [(1, ["fuck*"])]
