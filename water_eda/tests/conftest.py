import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

DEFAULT_SAMPLE = APP_ROOT.parent / "synthetic_dft_structures"
SAMPLE_DIR = Path(os.environ.get("WATER_EDA_SAMPLE_DIR", DEFAULT_SAMPLE))
