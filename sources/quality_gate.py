"""
sources/quality_gate.py
---------------------------------------------------------------------
Deterministic Quality Gate for Source Extraction in Noesis.

Evaluates raw extracted text quality using deterministic metrics:
  - Minimum character count
  - Text density & whitespace ratio
  - Garbage character ratio (replacement chars \ufffd, non-ASCII noise)
  - Repeated line ratio (header/footer loops or OCR repetition)
  - Page coverage
---------------------------------------------------------------------
"""

import re
from typing import Dict, Any
from sources.models import QualityGateResult


class QualityGate:
    """
    Deterministic quality gate inspector for extracted source text.
    Returns QualityGateResult with score, pass/fail status, reason, and metrics.
    """

    def __init__(
        self,
        min_chars: int = 40,
        max_garbage_ratio: float = 0.15,
        max_repeated_line_ratio: float = 0.40,
        min_text_density: float = 0.30,
    ):
        self.min_chars = min_chars
        self.max_garbage_ratio = max_garbage_ratio
        self.max_repeated_line_ratio = max_repeated_line_ratio
        self.min_text_density = min_text_density

    def evaluate(self, text: str, num_pages: int = 1, metadata: Dict[str, Any] = None) -> QualityGateResult:
        meta = metadata or {}
        if not text or not isinstance(text, str):
            return QualityGateResult(
                score=0.0,
                passed=False,
                reason="Extracted text is empty or None",
                metrics={"char_count": 0}
            )

        stripped = text.strip()
        char_count = len(stripped)

        if char_count < self.min_chars:
            return QualityGateResult(
                score=0.1,
                passed=False,
                reason=f"Extracted character count ({char_count}) is below minimum threshold ({self.min_chars})",
                metrics={"char_count": char_count}
            )

        # 1. Replacement and Garbage Character Ratio
        replacement_chars = text.count("\ufffd") + text.count("\x00")
        non_printable = len(re.findall(r"[^\x20-\x7E\s\u00A0-\u024F\u0370-\u03FF]", text))
        garbage_ratio = (replacement_chars + non_printable) / max(len(text), 1)

        # 2. Repeated Line Ratio
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        unique_lines = set(lines)
        repeated_line_ratio = (len(lines) - len(unique_lines)) / max(len(lines), 1) if lines else 0.0

        # 3. Text Density (alpha-numeric chars / total chars)
        alphanumeric_chars = len(re.findall(r"[a-zA-Z0-9]", text))
        text_density = alphanumeric_chars / max(len(text), 1)

        # 4. Page Coverage Metric
        chars_per_page = char_count / max(num_pages, 1)

        # Compute overall quality score (0.0 to 1.0)
        score = 1.0
        reasons = []

        if garbage_ratio > self.max_garbage_ratio:
            score -= 0.4
            reasons.append(f"High garbage character ratio ({garbage_ratio:.2f})")

        if repeated_line_ratio > self.max_repeated_line_ratio:
            score -= 0.3
            reasons.append(f"High repeated line ratio ({repeated_line_ratio:.2f})")

        if text_density < self.min_text_density:
            score -= 0.3
            reasons.append(f"Low text density ({text_density:.2f})")

        score = max(0.0, round(score, 2))
        passed = score >= 0.60 and garbage_ratio <= self.max_garbage_ratio

        metrics = {
            "char_count": char_count,
            "garbage_ratio": round(garbage_ratio, 4),
            "repeated_line_ratio": round(repeated_line_ratio, 4),
            "text_density": round(text_density, 4),
            "chars_per_page": round(chars_per_page, 1),
            "num_pages": num_pages
        }

        reason_str = "; ".join(reasons) if reasons else "Passed deterministic quality checks"
        return QualityGateResult(
            score=score,
            passed=passed,
            reason=reason_str,
            metrics=metrics
        )
