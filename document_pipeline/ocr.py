"""Notebook comparator. All inputs to recognize_bgr use OpenCV channel order."""

import os
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
import pytesseract

from .results import PageResult
from .spatial import spatial_text


if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif os.name == "nt" and not shutil.which("tesseract"):
    for directory in (Path(os.environ["ProgramFiles"]), Path(os.environ["LOCALAPPDATA"]) / "Programs"):
        candidate = directory / "Tesseract-OCR" / "tesseract.exe"
        if candidate.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            break


DEFAULT_OCR_TIMEOUT = 60.0
DEFAULT_PSM = 3
SUPPORTED_PSM = (3, 6)


class OCRDependencyError(RuntimeError):
    failure_kind = "dependency"


class OCRTimeoutError(TimeoutError):
    failure_kind = "timeout"


def validate_timeout(seconds):
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("ocr_timeout must be finite and positive")


def validate_psm(psm):
    if type(psm) is not int or psm not in SUPPORTED_PSM:
        raise ValueError("psm must be 3 or 6")


def recognize_bgr(image, timeout=DEFAULT_OCR_TIMEOUT, psm=DEFAULT_PSM):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    try:
        return pytesseract.image_to_string(Image.fromarray(gray), config=f"--psm {psm}", timeout=timeout)
    except (pytesseract.TesseractNotFoundError, PermissionError) as exc:
        raise OCRDependencyError(str(exc)) from exc
    except pytesseract.TesseractError as exc:
        if "Error opening data file" in str(exc) or "Could not initialize tesseract" in str(exc):
            raise OCRDependencyError(str(exc)) from exc
        raise
    except RuntimeError as exc:
        if str(exc) == "Tesseract process timeout":
            raise OCRTimeoutError(f"Tesseract exceeded {timeout:g} seconds") from exc
        raise


def run_text_and_tsv(image, timeout, psm, engine):
    """Emit raw text and geometry from one Tesseract process."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    with TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "input.png", Path(tmp) / "ocr"
        Image.fromarray(gray).save(source)
        try:
            subprocess.run([engine, str(source), str(target), "--psm", str(psm),
                            "-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1"],
                           timeout=timeout, capture_output=True, check=True)
        except (FileNotFoundError, PermissionError) as exc:
            raise OCRDependencyError(str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise OCRTimeoutError(f"Tesseract exceeded {timeout:g} seconds") from exc
        except subprocess.CalledProcessError as exc:
            message = exc.stderr.decode(errors="replace").strip()
            if "Error opening data file" in message or "Could not initialize tesseract" in message:
                raise OCRDependencyError(message) from exc
            raise pytesseract.TesseractError(exc.returncode, message) from exc
        text = target.with_suffix(".txt").read_bytes().decode("utf-8")
        try:
            tsv = target.with_suffix(".tsv").read_bytes().decode("utf-8")
        except (OSError, UnicodeError):
            tsv = None
        return text, tsv, gray.shape[1], gray.shape[0]


def recognize_page(image, page, timeout, psm, footer_correction):
    if footer_correction:
        page.raw_text, tsv, width, height = run_text_and_tsv(
            image, timeout, psm, pytesseract.pytesseract.tesseract_cmd)
        page.spatial = spatial_text(page.raw_text, tsv, width, height)
    else:
        page.raw_text = recognize_bgr(image, timeout, psm)
    page.status = "ok" if page.raw_text.strip() else "empty_text"


def read_image(path, page: PageResult, timeout, psm, footer_correction=False):
    page.method = "tesseract"
    page.metadata["psm"] = psm
    with Image.open(path) as source:
        expected = "PNG" if path.suffix.lower() == ".png" else "JPEG"
        if source.format != expected:
            raise ValueError(f"Expected {expected} image, found {source.format}")
        page.metadata.update(width_px=source.width, height_px=source.height)
        if expected == "JPEG":
            source.load()  # Detect truncated JPEGs tolerated by some OpenCV builds.
        else:
            source.verify()
    image = cv2.imread(str(path))
    if image is None:  # Some Windows OpenCV builds cannot open Unicode paths.
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV could not decode the image")
    recognize_page(image, page, timeout, psm, footer_correction)
