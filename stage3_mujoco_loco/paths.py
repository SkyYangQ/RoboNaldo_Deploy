"""Repository code and externally stored experiment data paths."""
import os
from pathlib import Path
DEPLOY_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ROBONALDO_DATA_ROOT", str(DEPLOY_ROOT.parent))).expanduser().resolve()
