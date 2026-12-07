"""
src/ocr/extractor.py
-----------------------
FEATURE 3 — OCR.

Wraps PaddleOCR to extract raw text from uploaded PAN / Aadhaar / salary
slip images, then applies light regex parsing on top to auto-fill the
customer profile fields used by the AI interview (FEATURE 2).

UPDATED: Uses @st.cache_resource so the heavy PaddleOCR engine loads only
ONCE and stays in memory, making the app instantly responsive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
import streamlit as st

from src.utils.logger import get_logger

logger = get_logger(__name__)

PAN_PATTERN = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
AADHAAR_PATTERN = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
INCOME_PATTERN = re.compile(r"(?:net pay|net salary|take[- ]home)[^\d]{0,15}([\d,]+)", re.IGNORECASE)


@dataclass
class OCRResult:
    raw_text: str = ""
    confidence: float = 0.0
    extracted_fields: dict = field(default_factory=dict)
    engine_available: bool = True


# 1. New Cached Function for PaddleOCR
@st.cache_resource(show_spinner="Loading OCR Engine (First time only)...")
def get_ocr_engine():
    """Loads PaddleOCR once and caches it in Streamlit memory."""
    try:
        from paddleocr import PaddleOCR  # heavy import, done lazily

        engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        logger.info("PaddleOCR engine initialized and cached.")
        return engine
    except Exception as exc:  # noqa: BLE001 — any init failure should degrade, not crash
        logger.warning("PaddleOCR unavailable (%s) — OCR will be disabled.", exc)
        return None


class OCRExtractor:
    def extract(self, image_path: str | Path) -> OCRResult:
        # 2. Call the cached engine here
        engine = get_ocr_engine()
        
        if engine is None:
            return OCRResult(engine_available=False)

        result = engine.ocr(str(image_path), cls=True)
        lines = []
        confidences = []
        for page in result or []:
            for _box, (text, conf) in page:
                lines.append(text)
                confidences.append(conf)

        raw_text = "\n".join(lines)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        ocr_result = OCRResult(
            raw_text=raw_text,
            confidence=round(avg_confidence, 4),
            extracted_fields=self._parse_fields(raw_text),
            engine_available=True,
        )
        logger.info("OCR extracted %d lines, avg confidence=%.2f", len(lines), avg_confidence)
        return ocr_result

    @staticmethod
    def _parse_fields(raw_text: str) -> dict:
        fields: dict = {}

        pan_match = PAN_PATTERN.search(raw_text.upper())
        if pan_match:
            fields["pan"] = pan_match.group(0)

        aadhaar_match = AADHAAR_PATTERN.search(raw_text)
        if aadhaar_match:
            fields["aadhaar"] = re.sub(r"\s", "", aadhaar_match.group(0))

        income_match = INCOME_PATTERN.search(raw_text)
        if income_match:
            fields["monthly_income"] = float(income_match.group(1).replace(",", ""))

        return fields