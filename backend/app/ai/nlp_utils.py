"""Lightweight, negation-aware NLP utilities for PSYNERGY AI."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

NEGATION_TERMS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "nowhere",
        "neither",
        "nor",
        "cannot",
        "cant",
        "can't",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "wont",
        "won't",
        "wouldnt",
        "wouldn't",
        "shouldnt",
        "shouldn't",
        "couldnt",
        "couldn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "werent",
        "weren't",
        "havent",
        "haven't",
        "hasnt",
        "hasn't",
        "without",
        "hardly",
        "barely",
        "scarcely",
    }
)

# Minimal stopwords that explicitly EXCLUDE negation terms and modal/wellness cues.
LIGHT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "into",
        "about",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CLAUSE_BOUNDARY_RE = re.compile(r"[.!?;:\n]")
_QUOTED_SPAN_RE = re.compile(r'(["\'“”‘’])(?:(?=(\\?))\2.)*?\1')

_THIRD_PERSON_FRAMING_RE = re.compile(
    r"\b("
    r"in a movie|in the movie|in a book|in a novel|in the novel|in a story|"
    r"in a poem|song lyrics|lyrics say|character|fictional|research paper|"
    r"assignment about|essay about|studying about|psychology class|"
    r"what does|definition of|my friend said|someone wrote|article about|"
    r"hypothetical|hypothetically|just asking for a friend"
    r")\b",
    re.IGNORECASE,
)

_CONTRAST_CONJUNCTIONS_RE = re.compile(
    r"\b(but|however|although|though|yet|even though|on the other hand)\b",
    re.IGNORECASE,
)

_NEGATED_POSITIVE_RE = re.compile(
    r"\b(not|never|no longer|hardly|barely|don't|do not|doesn't|does not|can't|cannot)\s+"
    r"(happy|okay|ok|fine|good|great|calm|hopeful|relaxed|well|better|sleep|sleeping|resting)\b",
    re.IGNORECASE,
)

_NEGATED_NEGATIVE_RE = re.compile(
    r"\b(not|no longer|never)\s+"
    r"(stressed|anxious|sad|overwhelmed|lonely|angry|worried|depressed|hopeless|afraid)\b",
    re.IGNORECASE,
)

_ANALYZER: SentimentIntensityAnalyzer | None = None


def _get_analyzer() -> SentimentIntensityAnalyzer:
    global _ANALYZER
    if _ANALYZER is None:
        _ANALYZER = SentimentIntensityAnalyzer()
    return _ANALYZER


def normalise_text(text: Any, *, lowercase: bool = False) -> str:
    """Normalise unicode, strip edges, and collapse internal whitespace safely."""
    if not isinstance(text, str):
        return ""
    normalised = unicodedata.normalize("NFKC", text)
    # Normalise curly apostrophes/quotes to ASCII for consistent regex/token matching
    normalised = (
        normalised.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    collapsed = " ".join(normalised.split())
    return collapsed.lower() if lowercase else collapsed


def tokenise(
    text: Any,
    *,
    lowercase: bool = True,
    preserve_negations: bool = True,
    remove_stopwords: bool = False,
) -> list[str]:
    """Tokenise text into clean alphanumeric/contraction tokens."""
    cleaned = normalise_text(text, lowercase=lowercase)
    if not cleaned:
        return []
    tokens = _TOKEN_RE.findall(cleaned)
    if remove_stopwords:
        filtered: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if preserve_negations and low in NEGATION_TERMS:
                filtered.append(tok)
            elif low not in LIGHT_STOPWORDS:
                filtered.append(tok)
        return filtered
    return tokens


def split_sentences(text: Any) -> list[str]:
    """Split text into non-empty sentences."""
    cleaned = normalise_text(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def extract_keywords(text: Any, *, max_keywords: int = 12) -> list[str]:
    """Extract ordered unique content keywords while preserving negation tokens."""
    tokens = tokenise(text, lowercase=True, preserve_negations=True, remove_stopwords=True)
    seen: set[str] = set()
    keywords: list[str] = []
    for tok in tokens:
        if len(tok) <= 1 and tok not in NEGATION_TERMS:
            continue
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
        if len(keywords) >= max_keywords:
            break
    return keywords


def analyse_sentiment(text: Any) -> dict[str, Any]:
    """Run lightweight negation- and mixed-polarity-aware sentiment classification."""
    cleaned = normalise_text(text)
    if not cleaned:
        return {
            "sentiment": "unknown",
            "compound": 0.0,
            "pos": 0.0,
            "neg": 0.0,
            "neu": 1.0,
            "mixed": False,
        }

    analyzer = _get_analyzer()
    scores = analyzer.polarity_scores(cleaned)
    compound = float(scores.get("compound", 0.0))
    pos = float(scores.get("pos", 0.0))
    neg = float(scores.get("neg", 0.0))
    neu = float(scores.get("neu", 1.0))

    # Detect mixed polarity across clauses (e.g. "I'm relieved X ended, but still anxious")
    clauses = [c.strip() for c in _CONTRAST_CONJUNCTIONS_RE.split(cleaned) if c.strip()]
    clause_polarities: list[str] = []
    if len(clauses) >= 3:
        for clause in clauses:
            if _CONTRAST_CONJUNCTIONS_RE.fullmatch(clause):
                continue
            c_score = analyzer.polarity_scores(clause)["compound"]
            if c_score >= 0.15:
                clause_polarities.append("pos")
            elif c_score <= -0.15:
                clause_polarities.append("neg")

    is_mixed = (pos >= 0.18 and neg >= 0.18) or (
        "pos" in clause_polarities and "neg" in clause_polarities
    )

    if is_mixed:
        sentiment = "negative" if compound <= -0.1 else ("positive" if compound >= 0.2 else "neutral")
    elif compound >= 0.12:
        sentiment = "positive"
    elif compound <= -0.12:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    # Correct explicit negated-positive phrasing ("not okay", "not feeling good")
    if _NEGATED_POSITIVE_RE.search(cleaned) and sentiment == "positive":
        sentiment = "negative"
    elif _NEGATED_NEGATIVE_RE.search(cleaned) and sentiment == "negative" and not is_mixed:
        sentiment = "neutral"

    return {
        "sentiment": sentiment,
        "compound": round(compound, 4),
        "pos": round(pos, 4),
        "neg": round(neg, 4),
        "neu": round(neu, 4),
        "mixed": is_mixed,
    }


def is_negated_span(text: str, start_idx: int, window_words: int = 5) -> bool:
    """Check whether a matched span in text is preceded by a negation cue in the same clause."""
    prefix = text[:start_idx]
    # Restrict search to current clause
    last_boundary = -1
    for m in _CLAUSE_BOUNDARY_RE.finditer(prefix):
        last_boundary = m.end()
    clause_prefix = prefix[last_boundary + 1 :] if last_boundary >= 0 else prefix
    words = _TOKEN_RE.findall(clause_prefix.lower())
    recent = words[-window_words:]
    return any(w in NEGATION_TERMS for w in recent)


def is_quoted_span(text: str, start_idx: int, end_idx: int) -> bool:
    """Determine if a span lies inside quotation marks."""
    for match in _QUOTED_SPAN_RE.finditer(text):
        if match.start() <= start_idx and end_idx <= match.end():
            return True
    return False


def has_third_person_or_hypothetical_framing(text: str) -> bool:
    """Detect whether text contains explicit third-person, fictional, or academic framing."""
    return bool(_THIRD_PERSON_FRAMING_RE.search(text))


def find_phrase_matches(
    text: str,
    phrases: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Find phrase occurrences with negation and quotation context."""
    cleaned = normalise_text(text)
    if not cleaned:
        return []
    matches: list[dict[str, Any]] = []
    lowered = cleaned.lower()
    for phrase in phrases:
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)")
        for m in pattern.finditer(lowered):
            negated = is_negated_span(lowered, m.start())
            quoted = is_quoted_span(cleaned, m.start(), m.end())
            matches.append(
                {
                    "phrase": phrase,
                    "start": m.start(),
                    "end": m.end(),
                    "negated": negated,
                    "quoted": quoted,
                }
            )
    return matches


def sanitise_text_for_llm(text: Any, *, max_chars: int = 2000) -> str:
    """Clean text and redact obvious email addresses before sending to external LLM."""
    cleaned = normalise_text(text)
    if not cleaned:
        return ""
    redacted = _EMAIL_RE.sub("[redacted-email]", cleaned)
    if len(redacted) > max_chars:
        return redacted[: max_chars - 3].rstrip() + "..."
    return redacted


def validate_non_empty_string(value: Any) -> str | None:
    """Return stripped string if non-empty, else None."""
    if not isinstance(value, str):
        return None
    cleaned = normalise_text(value)
    return cleaned if cleaned else None
