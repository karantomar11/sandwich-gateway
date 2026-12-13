"""Sub-millisecond, zero-bloat local PII & stylometry scrubber + reversible vault.

Translates the `llm.asm` philosophy (zero heavy runtime overhead, deterministic speed,
tiny memory footprint) into a safe, cross-platform (macOS + Linux + Windows) engine:
  - Strips PII (emails, phones, IBANs, SSNs, IPs/CIDRs, currencies, dates, IDs, codenames)
    into numbered placeholders ([EMAIL_1], [AMOUNT_1], ...) in <1ms.
  - Flattens personal conversational stylometry ("hey so the thing is that...", filler words).
  - Returns a per-request reversible Vault so Bottom-Bread re-hydration can restore exact
    private values deterministically in <1ms without spiking CPU/RAM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import settings


# Runtime-mutable custom redaction terms (can also be populated via CUSTOM_REDACT_TERMS or redact_terms.json)
_RUNTIME_CUSTOM_TERMS: dict[str, str] = {}


def _redact_terms_path() -> Path:
    backend_dir = Path(__file__).resolve().parent.parent
    path = Path(settings.REDACT_TERMS_FILE or "./redact_terms.json")
    if not path.is_absolute():
        path = (backend_dir / path).resolve()
    return path


def set_runtime_custom_terms(
    terms: dict[str, str] | list[str],
    persist: bool = True,
) -> dict[str, str]:
    """Update runtime custom redaction blocklist (e.g. {'VaultMesh-Core': 'PROJECT'}) and persist to disk."""
    _RUNTIME_CUSTOM_TERMS.clear()
    if isinstance(terms, list):
        for item in terms:
            cleaned = str(item).strip()
            if cleaned:
                _RUNTIME_CUSTOM_TERMS[cleaned] = "PROJECT"
    else:
        for term, label in terms.items():
            cleaned = str(term).strip()
            lbl = re.sub(r"[^A-Z0-9_]", "", str(label or "PROJECT").upper()) or "PROJECT"
            if cleaned:
                _RUNTIME_CUSTOM_TERMS[cleaned] = lbl

    if persist and settings.REDACT_TERMS_FILE:
        try:
            path = _redact_terms_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_RUNTIME_CUSTOM_TERMS, indent=2), encoding="utf-8")
        except OSError:
            pass

    return dict(_RUNTIME_CUSTOM_TERMS)


def get_custom_redact_terms(extra_terms: dict[str, str] | list[str] | None = None) -> dict[str, str]:
    """Collect custom redaction terms from .env, optional redact_terms.json, runtime map, and caller."""
    merged: dict[str, str] = {}

    # 1. From .env CUSTOM_REDACT_TERMS ("VaultMesh-Core:PROJECT,ClientX:CLIENT" or "VaultMesh-Core")
    if settings.CUSTOM_REDACT_TERMS:
        for raw_entry in settings.CUSTOM_REDACT_TERMS.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            if ":" in entry:
                term, lbl = entry.split(":", 1)
                term = term.strip()
                lbl = re.sub(r"[^A-Z0-9_]", "", lbl.strip().upper()) or "PROJECT"
            else:
                term, lbl = entry, "PROJECT"
            if term:
                merged[term] = lbl

    # 2. From optional local redact_terms.json
    if settings.REDACT_TERMS_FILE:
        backend_dir = Path(__file__).resolve().parent.parent
        path = Path(settings.REDACT_TERMS_FILE)
        if not path.is_absolute():
            path = (backend_dir / path).resolve()
        if path.exists() and path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    for item in loaded:
                        s = str(item).strip()
                        if s:
                            merged[s] = "PROJECT"
                elif isinstance(loaded, dict):
                    for term, lbl in loaded.items():
                        s = str(term).strip()
                        clean_lbl = re.sub(r"[^A-Z0-9_]", "", str(lbl or "PROJECT").upper()) or "PROJECT"
                        if s:
                            merged[s] = clean_lbl
            except Exception:
                pass

    # 3. Runtime terms (via API/UI)
    merged.update(_RUNTIME_CUSTOM_TERMS)

    # 4. Per-call override terms (useful in tests)
    if extra_terms:
        if isinstance(extra_terms, list):
            for item in extra_terms:
                s = str(item).strip()
                if s:
                    merged[s] = "PROJECT"
        else:
            for term, lbl in extra_terms.items():
                s = str(term).strip()
                clean_lbl = re.sub(r"[^A-Z0-9_]", "", str(lbl or "PROJECT").upper()) or "PROJECT"
                if s:
                    merged[s] = clean_lbl

    return merged


@dataclass
class ScrubResult:
    """Output of sub-millisecond deterministic scrubbing."""

    sanitized_text: str
    vault: dict[str, str] = field(default_factory=dict)
    entities_redacted: list[str] = field(default_factory=list)


# Ordered from most specific to most general so overlapping patterns don't collide
_PII_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("REPO_URL", re.compile(r"(?:https?://)?(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org|git\.[A-Za-z0-9.-]+\.[A-Za-z]{2,})/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?", re.IGNORECASE)),
    ("SECRET", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){2,7}(?:[\s-]?[A-Z0-9]{1,4})?\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CIDR", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}/\d{1,2}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("REF_ID", re.compile(r"\b[A-Z]{2,5}-\d{2,6}(?:-\d{2,6})?\b")),
    ("PHONE", re.compile(r"(?:\+\d{1,3}[\s.-]?)(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}\b")),
    (
        "AMOUNT",
        re.compile(
            r"(?:(?:[$€£]|CHF|EUR|USD|GBP|Fr\.)\s?\d[\d,']*(?:\.\d+)?(?:\s?[KMBkmb]|/hr|/mo)?|"
            r"\b\d[\d,']*(?:\.\d+)?\s?(?:CHF|EUR|USD|GBP|Fr\.)(?:/hr|/mo)?\b)"
        ),
    ),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
    (
        "ORG",
        re.compile(
            r"\b[A-Z][A-Za-z0-9&-]+(?:\s+[A-Z][A-Za-z0-9&-]+){0,3}\s+(?:GmbH|AG|Corp\.?|Inc\.?|LLC|Ltd\.?|BV|SA)\b"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"\b(?:Dr\.|Mr\.|Ms\.|Mrs\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"(?:(?<=\bme\s\()|(?<=\bmy name is\s)|(?<=\bI am\s)|(?<=\bcontact:\s)|(?<=\bcontact\s))[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"\b[A-Z][a-z]+\s+[A-Z][a-z]+(?=\s*(?:,\s*\[EMAIL_|\(\s*\[EMAIL_|\(\s*(?:CTO|CEO|CFO|VP|General Counsel)))"
        ),
    ),
]

# Conversational stylometry openers & filler phrases stripped to neutralize writing fingerprint
_STYLOMETRY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*(?:hey|hi|hello|okay|ok)\s+(?:so\s+)?(?:the\s+thing\s+is\s+(?:that\s+)?)?", re.IGNORECASE), ""),
    (re.compile(r"\b(?:so\s+like|basically|literally|honestly|you\s+know|kind\s+of|sort\s+of)\b,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\b(?:and\s+then\s+the\s+thing\s+is(?:\s+that)?|so\s+that\s+is\s+the\s+thing)\b,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\s{2,}"), " "),
]


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DECORATIVE_LINE = re.compile(r"^[\s\-=_~*#|+]{4,}$")
_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "your", "are",
    "was", "were", "will", "would", "could", "should", "into", "about", "there",
    "their", "which", "when", "what", "where", "how", "can", "all", "any", "our",
}


def compress_context_rtk_style(
    context: str,
    query: str = "",
    max_chars: int = 750,
) -> str:
    """RTK-inspired deterministic token compressor (<1ms, 60-90% reduction on verbose docs/logs).

    1. Strips ANSI escape codes, decorative divider lines, and redundant blank lines.
    2. Deduplicates repeated lines (`... (xN)`).
    3. Scores lines by query-term overlap + structural signal (numbers, clauses, errors,
       headings, bullet points) and keeps only the highest-signal lines within `max_chars`.
    """
    if not context or not context.strip():
        return ""

    cleaned = _ANSI_ESCAPE.sub("", context)
    raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]

    # Collapse consecutive & global duplicate lines (classic RTK log/doc compression)
    deduped: list[str] = []
    seen_counts: dict[str, int] = {}
    for ln in raw_lines:
        if not ln or _DECORATIVE_LINE.match(ln):
            continue
        key = ln.lower()
        seen_counts[key] = seen_counts.get(key, 0) + 1
        if seen_counts[key] == 1:
            deduped.append(ln)

    if not deduped:
        return ""

    # If already compact, just join cleanly
    joined = " | ".join(deduped)
    if len(joined) <= max_chars:
        return joined

    query_terms = {
        w for w in re.findall(r"[a-z0-9]{3,}", query.lower()) if w not in _STOPWORDS
    }

    scored: list[tuple[float, int, str]] = []
    for idx, ln in enumerate(deduped):
        lower = ln.lower()
        score = 0.0
        # Query keyword relevance
        if query_terms:
            hits = sum(1 for t in query_terms if t in lower)
            score += hits * 3.0
        # High-signal structural markers (headings, bullets, placeholders, numbers, errors)
        if ln.startswith(("[", "#", "-", "•", "*")):
            score += 1.2
        if re.search(r"\[[A-Z_]+_\d+\]|\b(?:error|fail|risk|cap|sla|rpo|rto|deadline|penalty|clause)\b", ln, re.IGNORECASE):
            score += 2.0
        if re.search(r"\d", ln):
            score += 0.8
        # Slight preference for earlier context headers
        score += max(0.0, 0.5 - idx * 0.02)
        scored.append((score, idx, ln))

    # Pick highest-signal lines until budget is full, then restore original order
    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[int, str]] = []
    used = 0
    for _score, idx, ln in scored:
        piece_len = len(ln) + 3
        if used + piece_len > max_chars and chosen:
            continue
        chosen.append((idx, ln))
        used += piece_len
        if used >= max_chars:
            break

    chosen.sort(key=lambda item: item[0])
    return " | ".join(ln for _, ln in chosen)[:max_chars]


def fast_scrub_text(
    raw_prompt: str,
    local_context: str = "",
    max_context_chars: int = 750,
    custom_terms: dict[str, str] | list[str] | None = None,
) -> ScrubResult:
    """Deterministically scrub custom codenames, PII, secrets & stylometry + RTK-compress context in <1ms."""
    vault: dict[str, str] = {}
    reverse_map: dict[str, str] = {}
    counters: dict[str, int] = {}
    entity_types: set[str] = set()

    def _replace_with_token(label: str, match: re.Match[str]) -> str:
        original = match.group(0)
        if original in reverse_map:
            return reverse_map[original]
        idx = counters.get(label, 0) + 1
        counters[label] = idx
        placeholder = f"[{label}_{idx}]"
        vault[placeholder] = original
        reverse_map[original] = placeholder
        entity_types.add(label)
        return placeholder

    # Build compiled custom blocklist rules (longest terms first to prevent partial overlaps)
    active_custom = get_custom_redact_terms(custom_terms)
    custom_rules: list[tuple[str, re.Pattern[str]]] = [
        (lbl, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE))
        for term, lbl in sorted(active_custom.items(), key=lambda kv: len(kv[0]), reverse=True)
    ]

    def _apply_pii(text: str) -> str:
        out = text
        for label, pattern in custom_rules:
            out = pattern.sub(lambda m, lbl=label: _replace_with_token(lbl, m), out)
        for label, pattern in _PII_RULES:
            out = pattern.sub(lambda m, lbl=label: _replace_with_token(lbl, m), out)
        return out

    cleaned_prompt = _apply_pii(raw_prompt.strip())
    for pat, repl in _STYLOMETRY_PATTERNS:
        cleaned_prompt = pat.sub(repl, cleaned_prompt)
    cleaned_prompt = cleaned_prompt.strip()
    if cleaned_prompt:
        cleaned_prompt = cleaned_prompt[0].upper() + cleaned_prompt[1:]

    if local_context:
        scrubbed_ctx = _apply_pii(local_context)
        compressed_ctx = compress_context_rtk_style(
            scrubbed_ctx,
            query=cleaned_prompt,
            max_chars=max_context_chars,
        )
        sanitized = f"{cleaned_prompt}\n\n[Compressed Context]: {compressed_ctx}"
    else:
        sanitized = cleaned_prompt

    return ScrubResult(
        sanitized_text=sanitized,
        vault=vault,
        entities_redacted=sorted(entity_types),
    )


def fast_rehydrate_text(generic_text: str, vault: dict[str, str]) -> str:
    """Deterministically restore vaulted private values in <1ms."""
    if not vault or not generic_text:
        return generic_text
    restored = generic_text
    for placeholder, original in vault.items():
        restored = restored.replace(placeholder, original)
    return restored


class StreamingVaultRestorer:
    """32-character lookbehind buffer so split placeholders (`[PRO` + `JECT_1]`) restore cleanly."""

    def __init__(self, vault: dict[str, str], lookbehind: int = 32) -> None:
        self._vault = vault
        self._lookbehind = max(lookbehind, max((len(k) for k in vault), default=0))
        self._buffer = ""

    def feed(self, delta: str) -> str:
        """Accept a streaming token delta and return the safe-to-emit restored prefix."""
        if not delta:
            return ""
        if not self._vault:
            return delta
        self._buffer += delta
        self._buffer = fast_rehydrate_text(self._buffer, self._vault)
        if len(self._buffer) <= self._lookbehind:
            return ""
        emit = self._buffer[: -self._lookbehind]
        self._buffer = self._buffer[-self._lookbehind :]
        return emit

    def flush(self) -> str:
        """Flush and restore any remaining buffered tail at end-of-stream."""
        if not self._buffer:
            return ""
        out = fast_rehydrate_text(self._buffer, self._vault)
        self._buffer = ""
        return out
