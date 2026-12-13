import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "dashboard" / "Smart_Banking_Analytics_Project"
REPORT = PROJECT / "Smart_Banking_Analytics.Report" / "definition"
MODEL = PROJECT / "Smart_Banking_Analytics.SemanticModel" / "definition"


def _semantic_fields():
    fields = {}
    for path in (MODEL / "tables").glob("*.tmdl"):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^table (.+)$", text, re.MULTILINE)
        if not match:
            continue
        table = match.group(1).strip("'")
        columns = {a or b for a, b in re.findall(r"^\s+column (?:'([^']+)'|(\w+))", text, re.MULTILINE)}
        measures = {a or b for a, b in re.findall(r"^\s+measure (?:'([^']+)'|(\w+))", text, re.MULTILINE)}
        fields[table] = {"columns": columns, "measures": measures}
    return fields


def test_pbip_has_six_ordered_pages_and_expected_deliverables():
    assert (PROJECT / "Smart_Banking_Analytics.pbip").is_file()
    assert (REPORT / "report.json").is_file()
    assert (MODEL / "model.tmdl").is_file()
    assert (MODEL / "relationships.tmdl").is_file()
    metadata = json.loads((REPORT / "pages" / "pages.json").read_text(encoding="utf-8"))
    assert len(metadata["pageOrder"]) == 6
    page_names = {
        json.loads((REPORT / "pages" / page_id / "page.json").read_text(encoding="utf-8"))["displayName"]
        for page_id in metadata["pageOrder"]
    }
    assert page_names == {
        "01 - Vue globale bancaire",
        "02 - Analyse des clients",
        "03 - Risque de crédit",
        "04 - Performance Machine Learning",
        "05 - Explainable AI SHAP",
        "06 - Analyse des remboursements",
    }


def test_all_visual_json_and_field_references_are_valid():
    fields = _semantic_fields()
    page_ids = json.loads((REPORT / "pages" / "pages.json").read_text(encoding="utf-8"))["pageOrder"]
    visual_ids = set()
    for page_id in page_ids:
        page_dir = REPORT / "pages" / page_id
        json.loads((page_dir / "page.json").read_text(encoding="utf-8"))
        boxes = []
        for visual_path in (page_dir / "visuals").glob("*/visual.json"):
            visual = json.loads(visual_path.read_text(encoding="utf-8"))
            assert visual["name"] not in visual_ids
            visual_ids.add(visual["name"])
            position = visual["position"]
            assert position["x"] >= 0 and position["y"] >= 0
            assert position["x"] + position["width"] <= 1920
            assert position["y"] + position["height"] <= 1080
            boxes.append((visual["name"], position))
            if visual.get("visual", {}).get("visualType") in {
                "clusteredBarChart", "lineChart", "pieChart", "donutChart", "scatterChart", "tableEx"
            }:
                assert visual["visual"].get("visualContainerObjects", {}).get("title"), f"Missing visible title: {visual_path}"
            for role in visual.get("visual", {}).get("query", {}).get("queryState", {}).values():
                for projection in role.get("projections", []):
                    field = projection["field"]
                    kind, definition = next(iter(field.items()))
                    if kind == "Aggregation":
                        definition = definition["Expression"]["Column"]
                        entity = definition["Expression"]["SourceRef"]["Entity"]
                        prop = definition["Property"]
                        field_type = "columns"
                    elif kind == "HierarchyLevel":
                        variation = definition["Expression"]["Hierarchy"]["Expression"]["PropertyVariationSource"]
                        entity, prop = variation["Expression"]["SourceRef"]["Entity"], variation["Property"]
                        field_type = "columns"
                    elif kind == "Measure":
                        entity = definition["Expression"]["SourceRef"]["Entity"]
                        prop = definition["Property"]
                        field_type = "measures"
                    else:
                        entity = definition["Expression"]["SourceRef"]["Entity"]
                        prop = definition["Property"]
                        field_type = "columns"
                    assert entity in fields, f"Unknown table {entity}: {visual_path}"
                    assert prop in fields[entity][field_type], f"Unknown {field_type[:-1]} {entity}.{prop}: {visual_path}"
        for index, (left_id, left) in enumerate(boxes):
            for right_id, right in boxes[index + 1 :]:
                overlap = (
                    left["x"] < right["x"] + right["width"]
                    and left["x"] + left["width"] > right["x"]
                    and left["y"] < right["y"] + right["height"]
                    and left["y"] + left["height"] > right["y"]
                )
                assert not overlap, f"Visuals overlap on {page_id}: {left_id}, {right_id}"
    assert len(visual_ids) == 53


def test_chart_value_fields_are_measures_or_explicit_aggregations():
    from dashboard.scripts import build_pbip_dashboards as generator

    projection = generator.chart_value_projection("S6 Model Comparison Validation", "f2_default")
    assert "Aggregation" in projection["field"]
    assert projection["field"]["Aggregation"]["Function"] == 1

    projection = generator.chart_value_projection("bi dim_client", "Nombre de demandes")
    assert "Measure" in projection["field"]

    with pytest.raises(ValueError, match="Champ Y non agrégable ou absent"):
        generator.chart_value_projection("bi fact_repayment", "is_late_payment")


def test_calculated_table_numeric_column_type_comes_from_datatable_schema():
    from dashboard.scripts import build_pbip_dashboards as generator

    projection = generator.chart_value_projection("S6 Model Comparison Validation", "f2_default")
    assert projection["field"]["Aggregation"]["Function"] == 1
    with pytest.raises(ValueError, match="Champ Y non agrégable ou absent"):
        generator.chart_value_projection("S6 Model Comparison Validation", "model")


def test_visual_container_objects_are_nested_and_generator_preserves_settings():
    from dashboard.scripts import build_pbip_dashboards as generator

    page_ids = json.loads((REPORT / "pages" / "pages.json").read_text(encoding="utf-8"))["pageOrder"]
    visual_paths = [
        path
        for page_id in page_ids
        for path in (REPORT / "pages" / page_id / "visuals").glob("*/visual.json")
    ]
    assert len(visual_paths) == 53
    for path in visual_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "visualContainerObjects" not in data, f"Misplaced PBIR property: {path}"

    candidate = {
        "visualContainerObjects": {
            "stylePreset": [{"properties": {"name": {"expr": "root"}, "keep": True}}],
            "title": [{"properties": {"show": {"expr": "root"}}}],
        },
        "visual": {"visualContainerObjects": {
            "stylePreset": [{"properties": {"name": {"expr": "nested"}}}],
        }},
    }
    assert generator.normalize_visual_container_objects(candidate)
    assert "visualContainerObjects" not in candidate
    objects = candidate["visual"]["visualContainerObjects"]
    assert objects["stylePreset"][0]["properties"]["name"]["expr"] == "nested"
    assert objects["stylePreset"][0]["properties"]["keep"] is True
    assert objects["title"][0]["properties"]["show"]["expr"] == "root"

    table_template = next(
        json.loads(path.read_text(encoding="utf-8"))
        for path in visual_paths
        if json.loads(path.read_text(encoding="utf-8"))["visual"]["visualType"] == "tableEx"
    )
    generator.TEMPLATES = {"tableEx": table_template}
    table_visual = generator.new_visual("regression", 1, "tableEx", (0, 0, 100, 100))
    assert "visualContainerObjects" not in table_visual
    assert table_visual["visual"]["visualContainerObjects"]["stylePreset"]


def test_calculated_table_generator_uses_one_tab_indentation_level(tmp_path, monkeypatch):
    from dashboard.scripts import build_pbip_dashboards as generator

    monkeypatch.setattr(generator, "TABLES_DIR", tmp_path)
    generator.write_calculated_table(
        "Regression Table",
        "Regression Table.tmdl",
        [{"model": "lr", "accuracy": "0.8"}, {"model": "rf", "accuracy": "0.7"}],
        ["model", "accuracy"],
    )
    lines = (tmp_path / "Regression Table.tmdl").read_text(encoding="utf-8").splitlines()
    source_line = lines.index("\t\tsource =")
    expression_lines = []
    for line in lines[source_line + 1 :]:
        if line.startswith("\tannotation PBI_ResultType"):
            break
        expression_lines.append(line)
    assert expression_lines
    assert all(not line or (line.startswith("\t\t\t") and not line.startswith(" ")) for line in expression_lines)
    columns = [line.split()[1] for line in lines if line.startswith("\tcolumn ")]
    for column in columns:
        start = lines.index(f"\tcolumn {column}")
        section = []
        for line in lines[start + 1 :]:
            if line.startswith("\tcolumn ") or line.startswith("\tpartition "):
                break
            section.append(line)
        source_column = next(line.split(":", 1)[1].strip() for line in section if line.startswith("\t\tsourceColumn:"))
        assert source_column == column


def test_model_deserializes_with_microsoft_power_bi_parsers():
    import shutil

    import pytest

    from dashboard.scripts.validate_tmdl import DEFAULT_PBI_BIN, validate

    if not shutil.which("powershell.exe") or not (DEFAULT_PBI_BIN / "Microsoft.PowerBI.Tabular.dll").is_file():
        pytest.skip("Microsoft Power BI Desktop TMDL parser is not installed on this machine")
    result = validate(MODEL, DEFAULT_PBI_BIN)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Microsoft TmdlSerializer: OK" in result.stdout
    assert "TOM metadata validation: OK" in result.stdout
    assert "TOM column metadata: OK" in result.stdout
    assert "Microsoft DAX parser: OK" in result.stdout

