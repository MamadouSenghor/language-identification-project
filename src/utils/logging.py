# src/utils/logging.py

import json
import os
from datetime import datetime


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(data: dict, output_path: str) -> None:
    ensure_dir(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")