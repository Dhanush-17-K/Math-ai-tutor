"""Image utility functions — Activity 3.4.

Functions
---------
validate_image       — Check image dimensions and mode before OCR.
estimate_ocr_confidence — Heuristic confidence score for raw OCR text.
preprocess_for_ocr   — Resize, denoise, enhance contrast.
to_bytes             — Convert PIL image to PNG bytes.
load_image           — Load PIL image and convert to OpenCV BGR array.
"""
from PIL import Image, ImageFilter, ImageOps
import numpy as np
import cv2
import io
import re
import logging

logger = logging.getLogger(__name__)

# Minimum image dimensions to be useful for OCR
MIN_WIDTH = 50
MIN_HEIGHT = 50


# ---------------------------------------------------------------------------
# Image Validation  (Activity 3.4)
# ---------------------------------------------------------------------------
def validate_image(pil_image) -> tuple[bool, str]:
    """Validate that an image is suitable for OCR processing.

    Returns
    -------
    (is_valid, reason)
        is_valid : bool
        reason   : str — human-readable explanation if invalid, or "OK" if valid.
    """
    if pil_image is None:
        return False, "No image provided."

    try:
        w, h = pil_image.size
    except Exception:
        return False, "Cannot read image dimensions. The file may be corrupt."

    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return False, (
            f"Image is too small ({w}×{h} px). "
            f"Please upload a clearer image (at least {MIN_WIDTH}×{MIN_HEIGHT} px)."
        )

    allowed_modes = {"RGB", "RGBA", "L", "LA", "1", "P"}
    if pil_image.mode not in allowed_modes:
        return False, (
            f"Unsupported image mode '{pil_image.mode}'. "
            "Please upload a standard PNG or JPG image."
        )

    return True, "OK"


# ---------------------------------------------------------------------------
# OCR Confidence Scoring  (Activity 3.4)
# ---------------------------------------------------------------------------
def estimate_ocr_confidence(raw_text: str) -> int:
    """Estimate how likely the OCR output is correct (0–100).

    Heuristics used:
    - Ratio of alphanumeric + math-operator characters to total
    - Presence of at least one digit or known operator
    - Penalise very short or very long outputs
    """
    if not raw_text or not raw_text.strip():
        return 0

    text = raw_text.strip()
    total_chars = len(text)

    # Count useful characters: letters, digits, math operators
    useful = len(re.findall(r"[a-zA-Z0-9+\-*/=^().²³]", text))
    ratio = useful / total_chars if total_chars > 0 else 0

    score = int(ratio * 70)  # max 70 points from character quality

    # Bonus: equation-like content detected
    has_number = bool(re.search(r"\d", text))
    has_operator = bool(re.search(r"[+\-*/=^]", text))
    has_variable = bool(re.search(r"[a-zA-Z]", text))

    if has_number:
        score += 10
    if has_operator:
        score += 10
    if has_variable:
        score += 10

    # Penalty: too short or too long (likely noise / truncation)
    if total_chars < 3:
        score = max(0, score - 30)
    if total_chars > 500:
        score = max(0, score - 20)

    return min(score, 100)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess_for_ocr(pil_image, max_dim: int = 1600):
    """Resize, denoise, and enhance contrast for OCR."""
    try:
        w, h = pil_image.size
        scale = min(1.0, float(max_dim) / max(w, h))
        if scale < 1.0:
            new_size = (int(w * scale), int(h * scale))
            pil_image = pil_image.resize(new_size, Image.LANCZOS)

        gray = pil_image.convert("L")
        enhanced = ImageOps.autocontrast(gray)
        enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
        return enhanced
    except Exception:
        return pil_image.convert("L")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_bytes(pil_image, fmt: str = "PNG") -> bytes:
    """Encode a PIL image as bytes in the given format."""
    buf = io.BytesIO()
    pil_image.save(buf, format=fmt)
    buf.seek(0)
    return buf.getvalue()


def load_image(pil_image):
    """Ensure PIL.Image instance and return OpenCV image (BGR)."""
    if not isinstance(pil_image, Image.Image):
        pil_image = Image.open(pil_image)
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
