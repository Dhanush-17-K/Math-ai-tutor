"""OCR and LaTeX conversion helpers — fully open-source, no cloud API required.

Pipeline:
  1. Image preprocessing — adaptive threshold + denoise for better OCR accuracy
  2. EasyOCR (preferred) or pytesseract → raw text from multiple passes
  3. Heuristic parser → clean math / LaTeX expression with proper operator insertion
"""
import logging
import re

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import cv2

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional OCR backends
# ---------------------------------------------------------------------------
try:
    import easyocr
    _have_easyocr = True
except Exception:
    _have_easyocr = False

try:
    import pytesseract
    _have_tesseract = True
except Exception:
    _have_tesseract = False

from utils.image_utils import to_bytes  # noqa: F401 (kept for callers)


# ---------------------------------------------------------------------------
# Image pre-processing for OCR
# ---------------------------------------------------------------------------
def _prepare_for_ocr(pil_image: Image.Image) -> list[np.ndarray]:
    """Return multiple enhanced versions of the image for multi-pass OCR.

    Returns a list of numpy arrays so EasyOCR can try each.
    Variants:
      0 — grayscale + autocontrast + sharpened  (default)
      1 — adaptive threshold (best for handwriting on white paper)
      2 — inverted adaptive threshold            (dark-background images)
    """
    variants = []

    # --- Convert to grayscale ---
    gray = pil_image.convert("L")

    # Variant 0: autocontrast + unsharp mask
    v0 = ImageOps.autocontrast(gray, cutoff=1)
    v0 = v0.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=3))
    # Upscale small images for better OCR
    w, h = v0.size
    if max(w, h) < 800:
        scale = 800 / max(w, h)
        v0 = v0.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    variants.append(np.array(v0))

    # Variant 1: adaptive threshold (good for handwritten equations)
    try:
        gray_cv = np.array(gray)
        thresh = cv2.adaptiveThreshold(
            gray_cv, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10
        )
        variants.append(thresh)
    except Exception:
        pass

    # Variant 2: dilate + erode to thicken thin strokes
    try:
        kernel = np.ones((2, 2), np.uint8)
        thick = cv2.dilate(np.array(gray), kernel, iterations=1)
        variants.append(thick)
    except Exception:
        pass

    return variants


# ---------------------------------------------------------------------------
# OCR Engine
# ---------------------------------------------------------------------------
class OCREngine:
    def __init__(self, lang_list=None):
        if lang_list is None:
            lang_list = ["en"]
        self.lang_list = lang_list
        self.reader = None
        if _have_easyocr:
            try:
                self.reader = easyocr.Reader(lang_list, gpu=False)
                logger.info("EasyOCR reader initialised.")
            except Exception as exc:
                logger.warning("EasyOCR init failed: %s", exc)

    def extract_text(self, pil_image: Image.Image) -> str:
        """Return raw OCR text from pil_image using multi-pass recognition."""
        img_variants = _prepare_for_ocr(pil_image)

        # ── EasyOCR: try each variant, keep the best result ───────────────
        if self.reader is not None:
            best = ""
            for variant in img_variants:
                try:
                    result = self.reader.readtext(variant)
                    text = "\n".join(r[1] for r in result)
                    # Pick the variant with the most characters (more content = better read)
                    if len(text) > len(best):
                        best = text
                except Exception as exc:
                    logger.debug("EasyOCR variant failed: %s", exc)
            if best:
                return best

        # ── Tesseract fallback ────────────────────────────────────────────
        if _have_tesseract:
            try:
                # PSM 6: Assume a single uniform block of text (good for equations)
                config = "--psm 6 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-*/=()^. "
                return pytesseract.image_to_string(
                    pil_image.convert("L"), config=config
                )
            except Exception as exc:
                logger.exception("Tesseract failed: %s", exc)

        return ""

    def extract_math(self, pil_image: Image.Image) -> str:
        """Return a cleaned math expression derived from OCR output."""
        raw = self.extract_text(pil_image)
        try:
            math = _extract_math_from_text(raw)
            if math:
                return math
        except Exception:
            logger.exception("Math extraction failed; falling back to raw OCR")
        return raw


# ---------------------------------------------------------------------------
# Text cleaning — carefully avoids destroying variable names
# ---------------------------------------------------------------------------
# Safe character-level substitutions: only apply when the character
# is clearly a digit context, NOT when it could be a variable
_SYMBOL_MAP = {
    "×": "*",
    "÷": "/",
    "—": "-",
    "–": "-",
    "²": "**2",
    "³": "**3",
    "½": "(1/2)",
    "¼": "(1/4)",
    "¾": "(3/4)",
}


def _clean_ocr_text(ocr_text: str) -> str:
    """Apply conservative cleaning to raw OCR output."""
    if not ocr_text:
        return ""
    text = ocr_text.strip()
    for src, dst in _SYMBOL_MAP.items():
        text = text.replace(src, dst)
    # Remove non-math characters (preserve letters for variables!)
    text = re.sub(r"[^0-9a-zA-Z\s=+\-*/()\^.\\{}_,]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _fix_implicit_ops(s: str) -> str:
    """Insert * where implicit multiplication is likely intended.

    Applied as the LAST step, after spaces are resolved, so we don't
    break parenthesis-balancing (which must come before this).
    """
    s = re.sub(r"(?<=\d)(?=[A-Za-z(])", "*", s)   # 2x → 2*x
    s = re.sub(r"(?<=[A-Za-z])(?=\()", "*",  s)   # x( → x*(
    s = re.sub(r"(?<=\))(?=[A-Za-z0-9(])", "*", s) # )x → )*x
    return s


def _pick_best_math_line(lines: list[str]) -> str:
    """Score candidate lines and return the most equation-like one."""
    def score(s: str) -> float:
        math_syms = sum(1 for ch in s if ch in "=+-*/^()[]{}")
        has_eq  = 5 if "=" in s else 0
        has_num = 3 if re.search(r"\d", s) else 0
        has_var = 2 if re.search(r"[a-zA-Z]", s) else 0
        return len(s) * 0.5 + math_syms * 3 + has_eq + has_num + has_var

    return max(lines, key=score)


def _extract_math_from_text(ocr_text: str) -> str:
    """Pick and clean the most equation-like content from OCR output.

    Key improvements over the original:
    - Does NOT blindly replace S→5 or O→0 (breaks variable names)
    - Merges equation-like lines instead of dropping them
    - Preserves spaces while removing clearly non-math words
    - Applies implicit multiplication insertion as a final step
    """
    if not ocr_text:
        return ""

    # Remove obviously non-math English words but keep math words
    cleaned = re.sub(
        r"\b(Algebra|Problems?|Exercises?|Solve|Find|Answer|Question|Example|No\.?)\b",
        "",
        ocr_text,
        flags=re.IGNORECASE,
    )

    # Allowed characters in a math expression
    allowed = set(
        "0123456789abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "=+-*/^()[]{}. \\_%"
    )

    math_lines = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        filtered = "".join(ch for ch in line if ch in allowed)
        filtered = re.sub(r"\s+", " ", filtered).strip()
        # Must contain at least one digit or operator/equals to be considered math
        if filtered and re.search(r"[\d=+\-*/^()\\]", filtered):
            math_lines.append(filtered)

    if not math_lines:
        return _clean_ocr_text(ocr_text)

    # If we have a single "=" present across lines, try joining them first
    all_joined = " ".join(math_lines)
    eq_count = all_joined.count("=")
    if 0 < eq_count <= 2:
        candidate = all_joined
    else:
        candidate = _pick_best_math_line(math_lines)

    # Apply symbol map
    for src, dst in _SYMBOL_MAP.items():
        candidate = candidate.replace(src, dst)

    # Compact internal whitespace where it's clearly in the middle of an expression
    # (e.g. "x + 2 = 7" → keep spaces, they are helpful)
    # But remove spaces around =, +, -, *, /
    candidate = re.sub(r"\s*([=+\-*/^])\s*", r"\1", candidate)
    # Restore single space around = for readability
    candidate = candidate.replace("=", " = ")

    # Apply implicit multiplication insertion
    candidate = _fix_implicit_ops(candidate)

    # Strip leading/trailing whitespace
    return candidate.strip()


# ---------------------------------------------------------------------------
# Public helper — kept for backward compatibility
# ---------------------------------------------------------------------------
def llm_convert_to_latex(ocr_text: str, image=None, model=None) -> str:  # noqa: ARG001
    """Convert OCR output to a clean math expression using local heuristics only."""
    logger.info("Using local heuristic LaTeX conversion (no cloud API).")
    math = _extract_math_from_text(ocr_text)
    return math if math else _clean_ocr_text(ocr_text)
