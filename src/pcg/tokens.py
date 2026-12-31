"""Cheap, dependency-free token estimation and context-budget helpers.

The real tokenizer is Qwen's (BPE, ~150k vocab).  Installed tokenizers are not
guaranteed to be present, so we approximate:

* CJK / full-width character  -> ~1.0 token
* ASCII letters / digits      -> ~0.28 token
* everything else             -> ~0.5 token

This deliberately over-estimates a little, which keeps us safely inside the
context window instead of blowing past it.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, List

_CJK = re.compile(r"[\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]")
_ASCII = re.compile(r"[A-Za-z0-9]")
_MARKER_TOKENS = 3  # chat template overhead per message
_SURROGATES = re.compile("[\ud800-\udfff]")
# surrogateescape round-trips raw bytes as U+DC80..U+DCFF; any *other* lone
# surrogate (e.g. U+D800 from JSON/terminal) cannot be encoded that way
_NON_ESCAPE_SURROGATES = re.compile("[\ud800-\udc7f\udd00-\udfff]")
# replacement char, zero-width and control junk that has no place in a command
_JUNK = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f"
                   "\u200b-\u200f\u2028\u2029\ufeff\ufffd]")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
# terms the UI/archive legitimately contains; anything else in Latin script is
# treated as an English leak when the game speaks Chinese.
LATIN_ALLOW = frozenset({"npc", "llm", "hp", "lod", "id", "xp", "mp", "ui", "pcg", "api"})


def english_words(text: Any) -> List[str]:
    """Return Latin-script words (3+ letters) that leaked into Chinese prose."""
    hits: List[str] = []
    for word in _LATIN_WORD.findall(str(text or "")):
        if word.lower() not in LATIN_ALLOW:
            hits.append(word)
    return hits


def strip_english(text: Any) -> str:
    """Drop leaked English words from Chinese prose while keeping allowlisted terms.

    Used as a last-resort storage boundary when a model retry still leaves an
    English token inside otherwise good Chinese text.
    """
    raw = str(text or "")
    if not raw:
        return ""
    def _keep(word: Any) -> str:
        token = word.group(0)
        return token if token.lower() in LATIN_ALLOW else ""
    cleaned = _LATIN_WORD.sub(_keep, raw)
    if cleaned == raw:
        return raw
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([，。；：！？、）】》])", r"\1", cleaned)
    cleaned = re.sub(r"([（【《])[ \t]+", r"\1", cleaned)
    cleaned = re.sub(r"([，。；：！？、])(?:[ \t]*\1)+", r"\1", cleaned)
    return cleaned.strip()


def sanitize_text(text: str) -> str:
    """Make text safe to encode as UTF-8.

    On POSIX, Python configures stdin/stdout with ``errors='surrogateescape'``,
    so a stray or truncated byte from an IME, a bracketed paste or a terminal
    encoding mismatch arrives as a *lone surrogate* (``\\udce4``) instead of
    raising.  A lone surrogate is not a real character and cannot be encoded to
    UTF-8, so it becomes a landmine for every later ``.encode("utf-8")``, SQLite
    write or ``json.dumps``.  Recover the original bytes and replace the
    undecodable ones with U+FFFD.
    """
    if not text:
        return text
    if _SURROGATES.search(text):
        text = _NON_ESCAPE_SURROGATES.sub("\ufffd", text)
        text = text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    # Drop the junk entirely.  Leaving a U+FFFD in place would be worse than
    # dropping it: a stray byte before "talk" used to turn the command into
    # "�talk", which silently fell through to the free-form action branch.
    return _JUNK.sub("", text)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    ascii_n = len(_ASCII.findall(text))
    other = max(0, len(text) - cjk - ascii_n)
    return int(cjk * 1.0 + ascii_n * 0.28 + other * 0.5) + 1


def estimate_messages(messages: Iterable[dict]) -> int:
    return sum(estimate_tokens(str(m.get("content", ""))) + _MARKER_TOKENS for m in messages)


def clamp_text(text: str, max_tokens: int, keep: str = "head") -> str:
    """Truncate text to roughly max_tokens, preferring a newline boundary."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    # binary-ish search on characters (fast enough at these sizes)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        chunk = text[-mid:] if keep == "tail" else text[:mid]
        if estimate_tokens(chunk) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    cut = text[-lo:] if keep == "tail" else text[:lo]
    if keep == "head":
        nl = cut.rfind("\n")
        if nl > len(cut) * 0.5:
            cut = cut[:nl]
        return cut + "\n...[内容截断]..."
    nl = cut.find("\n")
    if 0 <= nl < len(cut) * 0.5:
        cut = cut[nl + 1:]
    return "...[内容截断]...\n" + cut
