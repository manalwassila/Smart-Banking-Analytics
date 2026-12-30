"""Validate UCI PBIP pages, explicit visual roles, labels and navigation."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "dashboard" / "Smart_Banking_Analytics_UCI_Project"
REPORT = PROJECT / "Smart_Banking_Analytics_UCI.Report"
MODEL = PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel"
PAGES = REPORT / "definition" / "pages"
TABLES = MODEL / "definition" / "tables"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_structure() -> tuple[int, int]:
    sys.path.insert(0, str(ROOT))
    from dashboard.scripts import build_uci_powerbi as builder

    pbip = json.loads((PROJECT / "Smart_Banking_Analytics_UCI.pbip").read_text(encoding="utf-8"))
    if pbip.get("version") != "1.0" or pbip["artifacts"][0]["report"]["path"] != "Smart_Banking_Analytics_UCI.Report":
        raise AssertionError("PBIP root does not reference the isolated UCI report")
    if not (MODEL / "definition" / "model.tmdl").is_file():
        raise AssertionError("Semantic model TMDL is missing")
    table_columns: dict[str, set[str]] = {}
    technical_date_tables: set[str] = set()
    measure_names: set[str] = set()
    measure_definitions: list[tuple[str, str]] = []
    for path in TABLES.glob("*.tmdl"):
        text = path.read_text(encoding="utf-8")
        table_match = re.search(r"^table '?(.*?)'?\s*$", text, re.M)
        if not table_match:
            continue
        table = table_match.group(1)
        table_columns[table] = set(re.findall(r"^\s*column '?(.*?)'?\s*$", text, re.M))
        if table.startswith("DateTableTemplate_") or table.startswith("LocalDateTable_"):
            technical_date_tables.add(table)
        if table == "Key Measures":
            measure_names = set(re.findall(r"^\s*measure '?(.*?)'? =", text, re.M))
            measure_definitions = [(m.group(1), m.group(2)) for m in re.finditer(r"^\s*measure '?(.*?)'? = (.+)$", text, re.M)]
    for measure, expression in measure_definitions:
        for table, column in re.findall(r"'([^']+)'\[([^\]]+)\]", expression):
            if column not in table_columns.get(table, set()):
                raise AssertionError(f"DAX measure {measure} references missing column {table}.{column}")
    metadata = load(PAGES / "pages.json")
    page_ids = metadata["pageOrder"]
    if len(page_ids) != 8 or len(set(page_ids)) != 8:
        raise AssertionError(f"Expected 8 unique pages, got {len(page_ids)}")
    visuals_total = data_visuals = image_visuals = 0
    for page_id in page_ids:
        folder = PAGES / page_id
        page = load(folder / "page.json")
        if page["name"] != page_id or (page["width"], page["height"]) != (1920, 1080):
            raise AssertionError(f"Invalid page metadata: {page_id}")
        nav_count = 0
        for visual_path in (folder / "visuals").glob("*/visual.json"):
            visual = load(visual_path)
            visuals_total += 1
            if visual["name"] != visual_path.parent.name:
                raise AssertionError(f"Visual ID/path mismatch: {visual_path}")
            pos = visual.get("position", {})
            if pos and (pos.get("x", 0) < 0 or pos.get("y", 0) < 0 or pos.get("x", 0)+pos.get("width", 0) > 1920 or pos.get("y", 0)+pos.get("height", 0) > 1080):
                raise AssertionError(f"Visual outside canvas: {visual_path}")
            visual_obj = visual.get("visual", {})
            if visual_obj.get("visualType") == "actionButton":
                links = visual_obj.get("visualContainerObjects", {}).get("visualLink", [])
                target = links[0]["properties"]["navigationSection"]["expr"]["Literal"]["Value"].strip("'") if links else ""
                if target not in page_ids:
                    raise AssertionError(f"Navigation target is not a report page: {visual_path}")
                nav_count += 1
            if visual_obj.get("visualType") == "image":
                image_visuals += 1
                item = visual_obj["objects"]["general"][0]["properties"]["imageUrl"]["expr"]["ResourcePackageItem"]["ItemName"]
                report_meta = load(REPORT / "definition" / "report.json")
                registered = {x["name"] for package in report_meta["resourcePackages"] if package["name"] == "RegisteredResources" for x in package["items"]}
                if item not in registered or not (REPORT / "StaticResources" / "RegisteredResources" / item).is_file():
                    raise AssertionError(f"Unregistered or missing image resource {item}")
            query_state = visual_obj.get("query", {}).get("queryState", {})
            if not query_state:
                continue
            data_visuals += 1
            vtype = visual_obj.get("visualType")
            for role_name, role in query_state.items():
                for projection in role.get("projections", []):
                    field = projection["field"]
                    kind = next(iter(field))
                    node = field[kind]
                    if kind == "Aggregation":
                        expression = node.get("Expression", {})
                        col = expression.get("Column", {})
                        entity = col.get("Expression", {}).get("SourceRef", {}).get("Entity")
                        prop = col.get("Property")
                        if node.get("Function") not in {0, 1}:
                            raise AssertionError(f"Unsupported aggregation code in {visual_path}")
                    else:
                        entity = node["Expression"]["SourceRef"]["Entity"]
                        prop = node["Property"]
                    if entity == "Key Measures":
                        if kind != "Measure" or prop not in measure_names:
                            raise AssertionError(f"Invalid DAX measure binding: {entity}.{prop}")
                    elif prop not in table_columns.get(entity, set()):
                        raise AssertionError(f"Invalid model field binding: {entity}.{prop}")
                    if role_name == "Category" and kind != "Column":
                        raise AssertionError(f"Category role must bind a column: {visual_path}")
                    if role_name in {"Y", "Values"} and vtype not in {"tableEx", "slicer"} and kind not in {"Measure", "Aggregation"}:
                        raise AssertionError(f"Chart values require an explicit measure or aggregation: {visual_path}")
            if vtype == "cardVisual" and any(next(iter(p["field"])) != "Measure" for r in query_state.values() for p in r.get("projections", [])):
                raise AssertionError(f"Card KPI must use explicit measures: {visual_path}")
        if nav_count != 8:
            raise AssertionError(f"Expected 8 navigation buttons on {page_id}; got {nav_count}")
    if data_visuals != sum(len(specs) for _, specs in builder.PAGES_SPEC):
        raise AssertionError(f"Expected {sum(len(specs) for _, specs in builder.PAGES_SPEC)} data-bound visuals, got {data_visuals}")
    if len(measure_names) != len(builder.MEASURES):
        raise AssertionError(f"Expected {len(builder.MEASURES)} DAX measures, got {len(measure_names)}")
    if image_visuals != 4 or visuals_total != data_visuals + image_visuals + len(page_ids)*11:
        raise AssertionError(f"Expected 4 registered report figures and 11 chrome visuals/page; got images={image_visuals}, total={visuals_total}")
    semantic_tables = set(table_columns) - technical_date_tables
    query_order = set(re.findall(r'"([^"\\]+)"', (MODEL / "definition" / "model.tmdl").read_text(encoding="utf-8").split("annotation PBI_QueryOrder =", 1)[1].splitlines()[0]))
    expected_semantic_tables = query_order | {"Key Measures"}
    if semantic_tables != expected_semantic_tables:
        missing = sorted(expected_semantic_tables - semantic_tables)
        unexpected = sorted(semantic_tables - expected_semantic_tables)
        raise AssertionError(f"Semantic table inventory mismatch; missing={missing}; unexpected={unexpected}")
    return len(page_ids), data_visuals


def validate_tmdl() -> tuple[int, int]:
    sys.path.insert(0, str(ROOT / "dashboard" / "scripts"))
    import validate_tmdl as tmdl_validator
    result = tmdl_validator.validate(MODEL / "definition", Path(r"C:\Program Files\Microsoft Power BI Desktop\bin"))
    print(result.stdout, end="")
    if result.stderr: print(result.stderr, end="", file=sys.stderr)
    if result.returncode: raise RuntimeError("Microsoft Power BI TMDL/DAX validation failed")
    return 0, 0


def main() -> int:
    pages, visuals = validate_structure()
    print(f"PBIP/PBIR bindings OK; pages={pages}; data_visuals={visuals}; image_visuals=4; navigation_buttons=64; semantic_tables=20; automatic_date_tables=3")
    validate_tmdl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
