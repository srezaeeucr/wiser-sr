"""Lightweight helper for writing/updating run_metadata.json across pipeline stages.

Each pipeline stage (create_paired_dataset, preprocess_data, subsample,
train, evaluate) calls update_metadata() to append a section to the JSON,
so a single file under each output directory captures the full provenance
of the run.
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def get_git_sha(repo_root: Optional[str] = None) -> str:
    """Return the short git SHA of HEAD, or '<no-git>' if not available."""
    cwd = repo_root or Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=2,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "<no-git>"


def update_metadata(metadata_path: str, stage: str, payload: Dict[str, Any]) -> None:
    """Append `payload` under metadata[stage] in the JSON file at metadata_path.

    Creates the file if it doesn't exist. Adds an entry for the call (timestamp,
    git SHA, python invocation) plus the user-supplied payload.
    """
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if metadata_path.exists():
        with open(metadata_path) as f:
            blob = json.load(f)
    else:
        blob = {"created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "stages": {}}

    if "stages" not in blob:
        blob["stages"] = {}

    entry = {
        "completed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "git_sha": get_git_sha(),
        "argv": " ".join(sys.argv),
        "python": sys.version.split()[0],
    }
    entry.update(payload)
    blob["stages"][stage] = entry

    with open(metadata_path, "w") as f:
        json.dump(blob, f, indent=2)
