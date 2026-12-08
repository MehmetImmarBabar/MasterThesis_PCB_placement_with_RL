"""Launch the 20k greedy-start PPO refinement experiment (30-minute limit)."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if "--refine" not in sys.argv:
        sys.argv.append("--refine")
    runpy.run_path(str(Path(__file__).with_name("main_gnn_ppo_20k.py")), run_name="__main__")
