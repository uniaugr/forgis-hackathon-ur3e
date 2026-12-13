"""Connection settings shared by the cell command-line tools."""

import os
from pathlib import Path


DEFAULT_HOST = "192.168.252.40"


def read_cell_token() -> str:
    token = os.environ.get("CELL_TOKEN", "").strip()
    if token:
        return token

    token_path = Path(__file__).resolve().parents[2] / "key.txt"
    try:
        token = token_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"Set CELL_TOKEN or provide a readable token file at {token_path}.") from exc
    if not token:
        raise ValueError(f"Token file is empty: {token_path}")
    return token
