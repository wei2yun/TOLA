"""Locate the pinned DiffTSR checkout without installing or modifying it."""
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

REVISION = "f9839633f5dbcd7cd80ed0a7609edd6ff5d3b5f5"


@lru_cache(maxsize=1)
def difftsr_root() -> Path:
    path = os.environ.get("DIFFTSR_ROOT", "").strip()
    if not path:
        raise RuntimeError("Set DIFFTSR_ROOT to the DiffTSR checkout. See README.md.")
    root = Path(path).expanduser().resolve()
    if not (root / "model/DiffTSR_config.yaml").is_file():
        raise FileNotFoundError(f"Missing model/DiffTSR_config.yaml under {root}")
    git = ["git", "-C", str(root)]
    try:
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output([*git, "diff", "--name-only", "HEAD", "--", "model", "train"])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot verify DiffTSR at {root}. Use a Git checkout.") from exc
    if head != REVISION or changes:
        raise RuntimeError(f"Use a clean DiffTSR checkout at {REVISION}. See README.md.")
    sys.path.insert(0, str(root))
    return root
