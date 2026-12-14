"""Run deterministic per-question seeded random routing with the shared evaluator."""
from pathlib import Path
import sys

directory = Path(__file__).resolve().parent
# Do not let this file shadow the Python standard-library random module.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != directory]
sys.path.insert(0, str(directory.parent / "archive/hf_eval"))
from evaluate import main

if __name__ == "__main__":
    main(default_policy="random")
