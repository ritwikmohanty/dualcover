import importlib.util
import os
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
