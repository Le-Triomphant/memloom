"""High-confidence secret detection and safe redaction helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SecretFinding:
    """A detected secret with a masked preview and source span."""

    rule_name: str
    severity: Literal["high", "medium"]
    matched_preview: str
    start: int
    end: int


@dataclass(frozen=True)
class GuardResult:
    """Secret scan outcome and text suitable for safe logging."""

    allowed: bool
    sanitized_text: str
    findings: list[SecretFinding]


class SecretDetectedError(ValueError):
    """Raised when secret-bearing text is rejected for vault storage."""

    def __init__(self, findings: list[SecretFinding]) -> None:
        self.findings = findings
        super().__init__(f"Secret content blocked ({len(findings)} finding(s)).")


_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_api_key", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{30,}(?![0-9A-Za-z_-])")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9])(?:github_pat_|ghp_|gho_|ghs_)[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])")),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
            re.DOTALL,
        ),
    ),
    (
        "secret_assignment",
        re.compile(
            r"""(?i)(?<![A-Za-z0-9])(?:[A-Za-z0-9_]*_)?(?:api_key|apikey|secret_key|password|passwd|access_token|auth_token|cookie)[ \t]*[:=][ \t]*['"]?[^\s'"\x60]{8,}"""
        ),
    ),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{20,}")),
)

_PLACEHOLDER_VALUES = {
    "your_api_key",
    "your-api-key",
    "your-api-key-here",
    "your_key_here",
    "your-secret-here",
    "example",
    "placeholder",
    "redacted",
    "changeme",
    "change-me",
    "not-a-real-key",
    "dummy",
    "***",
}


def _placeholder(value: str) -> bool:
    candidate = value.strip().strip("<>()[]{}" + chr(34) + "'" + chr(96)).casefold()
    if not candidate:
        return True
    if candidate in _PLACEHOLDER_VALUES:
        return True
    if re.fullmatch(r"sk-[x*_ -]{4,}", candidate):
        return True
    if candidate and all(char in "*x" for char in candidate) and len(candidate) <= 80:
        return True
    if re.fullmatch(r"x{2,}(?:[-_ ]?(?:here|key|token))?", candidate):
        return True
    return False


def _secret_value(rule_name: str, matched: str) -> str:
    if rule_name == "secret_assignment":
        value_match = re.search(r"""[:=]\s*['"]?([^\s'"\x60]+)""", matched)
        return value_match.group(1) if value_match else ""
    if rule_name == "bearer_token":
        return matched.split(None, 1)[1]
    return matched


def _masked_preview(rule_name: str, matched: str) -> str:
    value = _secret_value(rule_name, matched)
    suffix = value[-4:] if len(value) >= 4 else "****"
    prefix = ""
    for known in ("github_pat_", "ghp_", "gho_", "ghs_", "xoxb-", "xoxp-", "xoxa-", "xoxr-", "xoxs-", "sk-", "AIza", "AKIA"):
        if value.startswith(known):
            prefix = known
            break
    if rule_name == "bearer_token":
        prefix = "Bearer "
    return f"{prefix}****...{suffix}"


def scan_and_guard(text: str, mode: Literal["block", "redact"] = "block") -> GuardResult:
    """Find likely secrets and return text with every finding redacted."""
    if mode not in ("block", "redact"):
        raise ValueError("mode must be 'block' or 'redact'")

    candidates: list[tuple[int, int, str, str]] = []
    for rule_name, pattern in _RULES:
        for match in pattern.finditer(text):
            matched = match.group(0)
            secret_value = _secret_value(rule_name, matched)
            if _placeholder(secret_value):
                continue
            candidates.append((match.start(), match.end(), rule_name, matched))

    # Prefer the earliest enclosing assignment or PEM block and avoid duplicate findings
    # when a credential also matches a more specific token rule inside that span.
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str, str]] = []
    for candidate in candidates:
        start, end, _, _ = candidate
        if selected and start < selected[-1][1]:
            continue
        selected.append(candidate)

    findings = [
        SecretFinding(
            rule_name=rule_name,
            severity="high",
            matched_preview=_masked_preview(rule_name, matched),
            start=start,
            end=end,
        )
        for start, end, rule_name, matched in selected
    ]

    sanitized = text
    for finding in reversed(findings):
        sanitized = (
            sanitized[: finding.start]
            + f"[REDACTED:{finding.rule_name}]"
            + sanitized[finding.end :]
        )
    return GuardResult(allowed=(mode == "redact" or not findings), sanitized_text=sanitized, findings=findings)


def assert_safe_for_vault(text: str) -> None:
    """Raise when text contains a high-confidence secret."""
    result = scan_and_guard(text, mode="block")
    if not result.allowed:
        raise SecretDetectedError(result.findings)
