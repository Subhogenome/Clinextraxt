"""
utils/image_enhancer.py
-----------------------
Pre-process image bytes before sending to OCR to improve accuracy.
Applies contrast and sharpness enhancement using Pillow.

If Pillow is not installed, the original bytes are returned unchanged.
"""

import logging

log = logging.getLogger(__name__)


def enhance(raw_bytes: bytes) -> bytes:
    """
    Enhance image quality for better OCR results.
    Returns the enhanced image as JPEG bytes,
    or the original bytes if enhancement fails.
    """
    try:
        import io
        from PIL import Image, ImageEnhance

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img = ImageEnhance.Contrast(img).enhance(1.8)
        img = ImageEnhance.Sharpness(img).enhance(1.8)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    except ImportError:
        log.debug("Pillow not installed — skipping image enhancement.")
        return raw_bytes

    except Exception as exc:
        log.warning("Image enhancement failed: %s — using original bytes.", exc)
        return raw_bytes
