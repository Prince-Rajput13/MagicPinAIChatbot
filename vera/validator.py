"""Deterministic post-generation validator and sanitizer (<5ms per check)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from rapidfuzz import fuzz

from vera.grounding import GroundedBrief

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
INTERNAL_JARGON = (
    "merchantcontext",
    "categorycontext",
    "triggercontext",
    "customercontext",
    "suppression_key",
    "lapsed_soft",
    "lapsed_hard",
    "merchant_on_behalf",
    "send_as",
    "payload.",
)
QUALIFYING_PHRASES = (
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
    "could you share",
    "which one do you prefer",
)


@dataclass
class ValidationResult:
    passed: bool
    issues: list[str] = field(default_factory=list)


def _clean_taboo_phrase(raw: str) -> str:
    # Strip parenthetical notes like "best price (without supporting data)" -> "best price"
    base = re.sub(r"\([^)]*\)", "", raw).strip()
    return base.lower()


def validate_composed_message(
    body: str,
    brief: GroundedBrief,
    strict_numbers: bool = True,
) -> ValidationResult:
    issues: list[str] = []
    text = (body or "").strip()
    if not text:
        return ValidationResult(False, ["Body is empty"])

    lower = text.lower()

    # 1. URL prohibition (Meta reject / -3 penalty)
    if URL_PATTERN.search(text):
        issues.append("Contains a URL (http/https/www), which is forbidden in WhatsApp body")

    # 2. Taboo vocabulary check
    for raw_taboo in brief.vocab_taboo:
        phrase = _clean_taboo_phrase(raw_taboo)
        if phrase and len(phrase) >= 3 and phrase in lower:
            issues.append(f"Contains taboo phrase: '{phrase}'")

    # 3. Internal jargon check
    for jargon in INTERNAL_JARGON:
        if jargon in lower:
            issues.append(f"Exposes internal system jargon: '{jargon}'")

    # 4. Anti-repetition check
    for prev in brief.previous_bot_messages:
        prev_clean = (prev or "").strip()
        if not prev_clean:
            continue
        if text == prev_clean or fuzz.ratio(lower, prev_clean.lower()) >= 92:
            issues.append("Repeats or nearly duplicates a previous message in this conversation")
            break

    # 5. Number grounding check (catch hallucinated metrics/prices)
    if strict_numbers and brief.raw_allowed_numbers:
        normalized_allowed = set()
        for tok in brief.raw_allowed_numbers:
            normalized_allowed.add(tok)
            normalized_allowed.add(tok.lstrip("0") or "0")

        # Also extract numeric tokens from verified_facts strings (includes computed percentages like 2.1, 3.0)
        for fact in brief.verified_facts:
            for num in re.findall(r"\d+(?:[.,]\d+)?", fact):
                cleaned = num.replace(",", "")
                normalized_allowed.add(cleaned)
                normalized_allowed.add(cleaned.lstrip("0") or "0")

        found_nums = re.findall(r"\d+(?:[.,]\d+)?", text)
        ungrounded = []
        for num in found_nums:
            cleaned = num.replace(",", "")
            no_zero = cleaned.lstrip("0") or "0"
            if cleaned not in normalized_allowed and no_zero not in normalized_allowed:
                ungrounded.append(num)
        if ungrounded:
            issues.append(f"Contains ungrounded numbers not found in contexts: {', '.join(ungrounded[:5])}")

    return ValidationResult(passed=(len(issues) == 0), issues=issues)


def validate_reply_message(
    body: str,
    stage: str,
    previous_sent_bodies: list[str],
    taboos: list[str] | None = None,
) -> ValidationResult:
    issues: list[str] = []
    text = (body or "").strip()
    if not text:
        return ValidationResult(False, ["Reply body is empty"])

    lower = text.lower()
    if URL_PATTERN.search(text):
        issues.append("Contains a URL (forbidden in WhatsApp body)")

    for jargon in INTERNAL_JARGON:
        if jargon in lower:
            issues.append(f"Exposes internal jargon: '{jargon}'")

    for raw_t in taboos or []:
        phrase = _clean_taboo_phrase(raw_t)
        if phrase and len(phrase) >= 3 and phrase in lower:
            issues.append(f"Contains taboo phrase: '{phrase}'")

    for prev in previous_sent_bodies:
        if text == prev.strip() or fuzz.ratio(lower, prev.strip().lower()) >= 92:
            issues.append("Repeats a previous reply verbatim or near-verbatim")
            break

    if stage == "committed":
        for qp in QUALIFYING_PHRASES:
            if qp in lower:
                issues.append(f"Still asking qualifying question ('{qp}') after merchant commitment")
                break

    return ValidationResult(passed=(len(issues) == 0), issues=issues)


def sanitize_body_hard(body: str) -> str:
    """Last-resort deterministic cleanup to prevent hard penalties (URLs, whitespace)."""
    cleaned = URL_PATTERN.sub("", body or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
