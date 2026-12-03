"""Text preprocessing shared by the novel-jailbreak experiment.

Jailbreak prompts used to be left raw while non-jailbreak prompts were stemmed
and stop-worded. A model can then separate the classes by the presence of
stems rather than by the jailbreak strategy. ``stem_preprocess`` is the single
function applied to both classes.

English stop words are loaded from ``code/resources/english_stopwords.txt`` so
a run does not depend on ``nltk.download`` or a writable NLTK data directory.
The Porter stemmer itself lives in the ``nltk`` package and needs no corpus.
"""

from __future__ import annotations

from pathlib import Path

_STATE: dict = {}
_STOPWORDS_PATH = Path(__file__).resolve().parent / "resources" / "english_stopwords.txt"


def stem_preprocess(text) -> str:
    """Lower-case via the Porter stemmer and drop English stop words."""
    if text is None:
        return ""
    stemmer, stop_words = _stemmer_and_stops()
    tokens = []
    for word in str(text).split():
        if word.lower() in stop_words:
            continue
        tokens.append(stemmer.stem(word))
    return " ".join(tokens)


def english_stopwords() -> set[str]:
    """Return the bundled English stop-word set."""
    return set(_stemmer_and_stops()[1])


def _stemmer_and_stops():
    if "stemmer" not in _STATE:
        from nltk.stem import PorterStemmer

        _STATE["stemmer"] = PorterStemmer()
        _STATE["stop"] = _load_english_stopwords()
    return _STATE["stemmer"], _STATE["stop"]


def _load_english_stopwords() -> set[str]:
    if not _STOPWORDS_PATH.is_file():
        raise FileNotFoundError(
            f"Bundled stop-word list is missing: {_STOPWORDS_PATH}. "
            "Restore code/resources/english_stopwords.txt."
        )
    words = []
    for line in _STOPWORDS_PATH.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        words.append(text.lower())
    if len(words) < 100:
        raise ValueError(f"Bundled stop-word list looks incomplete: {len(words)} entries")
    return set(words)
