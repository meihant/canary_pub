"""vLLM-Duo v1.4 resolves this exact module path under router_source."""

from pathlib import Path
import sys

root = str(Path(__file__).resolve().parents[6])
if root not in sys.path:
    sys.path.insert(0, root)

from tools.evaluation import load_checkpoint as load

__all__ = ["load"]
