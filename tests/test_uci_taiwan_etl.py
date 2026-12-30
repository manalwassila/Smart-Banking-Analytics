from pathlib import Path

import pandas as pd
import pytest

from src.data_pipeline.uci_taiwan_etl import RAW, engineer, read_source, validate_source


def test_uci_source_schema_quality_and_target():
    df = read_source()
    result = validate_source(df)
    assert result["rows"] == 30_000
    assert result["columns"] == 25
    assert result["missing_cells"] == 0
    assert result["duplicate_profiles_excluding_id"] == 35
    assert result["target_counts"] == {"0": 23_364, "1": 6_636}


def test_duplicate_profiles_are_retained():
    df = read_source()
    assert len(df) == 30_000
    assert df.drop(columns="ID").duplicated().sum() == 35


def test_engineering_matches_artifact_input_width_and_excludes_target():
    df = read_source()
    x = engineer(df)
    assert len(x) == len(df)
    assert len(x.columns) == 67
    assert "TARGET" not in x.columns and "ID" not in x.columns
    assert x.columns[:len(RAW)].tolist() == RAW


def test_validation_rejects_modified_target():
    df = read_source()
    df.loc[df.index[0], "TARGET"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_source(df)
