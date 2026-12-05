import importlib.util
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"

# Keep the suite hermetic: a developer's .env must never switch tests online or spend their Gemini quota.
# load_dotenv() does not override variables that are already set, so pinning them here wins over .env.
os.environ["GEMINI_API_KEY"] = ""
os.environ["DUCO_MODE"] = "offline"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def inputs_dir() -> Path:
    return INPUTS


def copy_without_planned_date(folder: Path) -> Path:
    """The sample case with the planned-date line painted out of the estimate photo, so no reading can find it."""
    import pytesseract
    from PIL import Image, ImageDraw

    for f in INPUTS.iterdir():
        if f.is_file():
            shutil.copy(f, folder / f.name)
    img = Image.open(INPUTS / "surgeon_estimate.jpg").convert("RGB")
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    i = next(k for k, w in enumerate(data["text"]) if w.lower().startswith("planned"))
    top, height = data["top"][i], data["height"][i]
    ImageDraw.Draw(img).rectangle([0, top - 6, img.width, top + height + 6], fill="white")
    img.save(folder / "surgeon_estimate.jpg", "JPEG", quality=95)
    return folder
