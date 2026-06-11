"""
Utility helpers for DocQuery.
"""

from pathlib import Path
from typing import List, Dict


def make_dirs(paths: List[str]):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def load_markdown(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def save_json(data: Dict, path: str):
    import json

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
