"""Text normalization shared by word-list terms and recognized words (DESIGN.md §4.3, rule 1)."""

import re
import unicodedata

_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "´": "'",
        "`": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',
    }
)
# Stripped from both ends of a token. Mask characters such as * and # are kept on purpose.
EDGE_PUNCTUATION = "\"'.,!?;:()[]{}<>«»¿¡…—–-_/\\|~^♪"
_LETTER_RUN = re.compile(r"([^\W\d_])\1{2,}")
CLITICS = ("'s", "'ll", "'d", "'re", "'ve")  # "hell's", "damn'd": the word is still said


def fold(text: str) -> str:
    """NFKC, straight quotes and case folding."""
    return unicodedata.normalize("NFKC", text).translate(_QUOTES).casefold()


def collapse_runs(text: str) -> str:
    """Reduce runs of three or more identical letters to one ("fuuuck" -> "fuck")."""
    return _LETTER_RUN.sub(r"\1", text)


def normalize_token(raw: str) -> str:
    """Normalize one word: fold, strip surrounding punctuation, collapse letter runs."""
    return collapse_runs(fold(raw).strip().strip(EDGE_PUNCTUATION).strip())


def token_forms(normalized: str) -> tuple[str, ...]:
    """The token plus the forms a listed word may hide in: without a contraction ("hell's" -> "hell")
    and joined when it contains hyphens ("mother-fucker" -> "motherfucker")."""
    if not normalized:
        return ()
    forms = [normalized]
    clitic = next((c for c in CLITICS if normalized.endswith(c) and len(normalized) > len(c)), None)
    if clitic is not None:
        forms.append(normalized[: -len(clitic)])
    forms += [form.replace("-", "") for form in forms if "-" in form and form.replace("-", "")]
    return tuple(dict.fromkeys(forms))


_SEPARATORS = re.compile(r"--+|\.\.\.+|[—–…]")  # dashes and ellipses between words, e.g. "hell--no"


def split_words(text: str) -> list[tuple[str, int, int]]:
    """Whitespace-separated words of subtitle text with their character spans; dashes and ellipses
    between words also separate them."""
    spaced = _SEPARATORS.sub(lambda m: " " * len(m.group()), text)
    return [(text[m.start() : m.end()], m.start(), m.end()) for m in re.finditer(r"\S+", spaced)]
