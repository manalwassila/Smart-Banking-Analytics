"""Numeric masker representation retaining a reversible original-feature map."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

MISSING = "__MISSING__"
UNKNOWN = "__UNKNOWN__"


def make_codebook(*frames: pd.DataFrame) -> dict[str, dict[str, int]]:
    result = {}
    for column in frames[0].columns:
        values = set()
        for frame in frames:
            if column in frame and not pd.api.types.is_numeric_dtype(frame[column]):
                values.update(frame[column].dropna().astype(str).unique())
        if values:
            result[column] = {value: i for i, value in enumerate(sorted(values))}
            result[column][MISSING] = len(result[column])
            result[column][UNKNOWN] = len(result[column])
    return result


def encode_frame(frame: pd.DataFrame, codebook: dict[str, dict[str, int]]) -> pd.DataFrame:
    output = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        if column not in codebook:
            output[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        else:
            mapping = codebook[column]
            output[column] = frame[column].map(lambda v: mapping.get(str(v), mapping[UNKNOWN]) if pd.notna(v) else mapping[MISSING]).astype(float)
    return output


def decode_frame(frame: pd.DataFrame | np.ndarray, columns: list[str],
                 codebook: dict[str, dict[str, int]]) -> pd.DataFrame:
    numeric = pd.DataFrame(frame, columns=columns)
    output = pd.DataFrame(index=numeric.index)
    for column in columns:
        if column not in codebook:
            output[column] = pd.to_numeric(numeric[column], errors="coerce")
        else:
            reverse = {float(code): value for value, code in codebook[column].items()}
            output[column] = numeric[column].map(lambda x: np.nan if reverse.get(float(x)) == MISSING else reverse.get(float(x)))
    return output


def save_codebook(codebook: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(codebook, indent=2, ensure_ascii=False), encoding="utf-8")
