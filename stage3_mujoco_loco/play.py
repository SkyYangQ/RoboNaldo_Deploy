"""Launch the standalone Stage3 MuJoCo adapter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_mujoco_loco.app import main
if __name__ == "__main__":
    main()
