"""
Text matching utilities with Chinese language support.

The naive `split()` approach fails catastrophically on Chinese because
Chinese text has no whitespace between words. "张伟负责技术架构评审" becomes
one token, making keyword overlap meaningless.

This module uses character bigrams for Chinese and word-level matching
for English, with a mixed-strategy approach for bilingual text.
"""

import re
from typing import Optional


# Unicode ranges for CJK characters
_CJK_RANGES = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
    (0x2F800, 0x2FA1F), # CJK Compatibility Ideographs Supplement
]


def _is_cjk(char: str) -> bool:
    """Check if a character is in the CJK range."""
    cp = ord(char)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text into matchable units.

    Strategy:
    - Chinese: character bigrams (captures word-like units like 技术, 架构, 评审)
    - English: whole words (split on whitespace/punctuation)
    - Numbers: kept as-is
    - Named entities (e.g. "AWS", "CTO"): kept as full tokens

    Returns list of lowercase tokens.
    """
    tokens = []
    text = text.lower().strip()

    # Extract English words and numbers
    eng_words = re.findall(r'[a-z0-9]+', text)
    tokens.extend(eng_words)

    # Extract Chinese character sequences and create bigrams
    chinese_chunks = re.findall(r'[一-鿿㐀-䶿豈-﫿]+', text)
    for chunk in chinese_chunks:
        # Add individual characters (for single-char matches like 张, 李)
        tokens.extend(chunk)
        # Add character bigrams (for word-like units like 架构, 评审, 预算)
        for i in range(len(chunk) - 1):
            tokens.append(chunk[i:i+2])

    # Deduplicate while preserving order (for consistent scoring)
    seen = set()
    unique = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def text_contains(text: Optional[str], target: str, threshold: float = 0.35) -> bool:
    """Check if `target` content is present in `text`.

    Uses Chinese-aware tokenization + token overlap ratio.
    Works on both pure Chinese, pure English, and mixed text.

    Args:
        text: The text to search in (e.g., retrieved context, answer).
        target: The fact or phrase to look for.
        threshold: Minimum fraction of target tokens that must match (0.0-1.0).

    Returns:
        True if the target is substantially present in the text.
    """
    if not text:
        return False

    target_tokens = _tokenize(target)
    if not target_tokens:
        # Fallback: raw substring match
        return target.lower() in text.lower()

    text_lower = text.lower()
    matched = sum(1 for t in target_tokens if t in text_lower)

    # If a single token matches fully (e.g. "120" in "120万"), count it
    # For Chinese bigrams, partial overlap is enough
    ratio = matched / len(target_tokens)
    return ratio >= threshold


def text_contains_detail(text: Optional[str], target: str) -> dict:
    """Like text_contains but returns diagnostic info.

    Returns:
        {"matched": bool, "ratio": float, "matched_tokens": [...], "missing_tokens": [...]}
    """
    if not text:
        return {"matched": False, "ratio": 0.0, "matched_tokens": [], "missing_tokens": []}

    target_tokens = _tokenize(target)
    if not target_tokens:
        raw_match = target.lower() in text.lower()
        return {
            "matched": raw_match, "ratio": 1.0 if raw_match else 0.0,
            "matched_tokens": [target] if raw_match else [],
            "missing_tokens": [] if raw_match else [target],
        }

    text_lower = text.lower()
    matched_tokens = [t for t in target_tokens if t in text_lower]
    missing_tokens = [t for t in target_tokens if t not in text_lower]
    ratio = len(matched_tokens) / len(target_tokens)

    return {
        "matched": ratio >= 0.35,
        "ratio": ratio,
        "matched_tokens": matched_tokens,
        "missing_tokens": missing_tokens,
    }
