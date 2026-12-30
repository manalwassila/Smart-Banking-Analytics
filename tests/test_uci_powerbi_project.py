import json
from pathlib import Path

from dashboard.scripts.validate_uci_powerbi import PROJECT, validate_structure


def test_uci_pbip_has_eight_pages_and_forty_analytical_visuals():
    pages, visuals = validate_structure()
    assert pages == 8
    assert visuals == 36
    inventory = json.loads((PROJECT / "source_inventory.json").read_text(encoding="utf-8"))
    assert inventory["image_visual_count"] == 4
    assert inventory["analytical_visual_count"] == 40
    assert inventory["total_visual_count"] == 128


def test_uci_powerbi_is_isolated_from_synthetic_schema():
    inventory = json.loads((PROJECT / "source_inventory.json").read_text(encoding="utf-8"))
    assert inventory["schema"] == "uci_taiwan"
    assert inventory["database"] == "smart_banking_db"
    assert inventory["sql_verified"]["clients"] == 30_000
    assert inventory["sql_verified"]["monthly_history"] == 180_000
    assert inventory["sql_verified"]["defaults"] == 6_636
    for path in (PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition").rglob("*.tmdl"):
        text = path.read_text(encoding="utf-8")
        assert 'Schema="bi"' not in text
        assert "MAD" not in text


def test_uci_report_theme_uses_smart_banking_palette():
    report = PROJECT / "Smart_Banking_Analytics_UCI.Report"
    metadata = json.loads((report / "definition" / "report.json").read_text(encoding="utf-8"))
    theme_name = metadata["themeCollection"]["customTheme"]["name"]
    theme = json.loads((report / "StaticResources" / "RegisteredResources" / theme_name).read_text(encoding="utf-8"))
    assert theme["dataColors"][:4] == ["#16866B", "#C75B63", "#287D8E", "#D4A853"]
    assert theme["background"] == "#F4F6FA"
    assert theme["foreground"] == "#14283F"
    assert theme["good"] == "#16866B" and theme["bad"] == "#C75B63"
    assert theme["visualStyles"]["cardVisual"]["*"][0]["value"][0]["fontFamily"] == "Segoe UI"


def test_uci_report_has_registered_real_oof_and_shap_figures():
    report = PROJECT / "Smart_Banking_Analytics_UCI.Report"
    metadata = json.loads((report / "definition" / "report.json").read_text(encoding="utf-8"))
    items = metadata["resourcePackages"][1]["items"]
    names = {x["name"] for x in items if x["type"] == "Image"}
    assert names == {"roc_oof_fr.png", "precision_recall_oof_fr.png", "calibration_oof_fr.png", "shap_beeswarm_raw.png"}
    for name in names:
        assert (report / "StaticResources" / "RegisteredResources" / name).is_file()


def test_uci_visuals_use_french_display_names_and_category_labels():
    model = PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition" / "tables"
    client = (model / "Client Profile.tmdl").read_text(encoding="utf-8")
    assert "column 'Niveau d’études'" in client
    assert "column 'Tranche d’âge'" in client
    assert "column 'Limite de crédit (TWD)'" in client
    # TMDL represents a true Boolean annotation as a bare property line.
    # Check that a real model column block owns that property instead of
    # assuming a JSON-like `isHidden: true` spelling.
    blocks = client.split("\n\tcolumn ")
    hidden_columns = [block.splitlines()[0] for block in blocks[1:] if "\n\t\tisHidden\n" in block]
    assert hidden_columns
    assert any("Identifiant" in name or "Code" in name for name in hidden_columns)


def test_uci_powerquery_converts_integral_decimals_without_truncation():
    tables = PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition" / "tables"
    client = (tables / "Client Profile.tmdl").read_text(encoding="utf-8")
    payment = (tables / "Payment Status Distribution.tmdl").read_text(encoding="utf-8")
    for text in (client, payment):
        assert "Number.FromText(Text.From(_), \"en-US\")" in text
        assert "Number.RoundDown(n) = n" in text
        assert "Int64.From(n)" in text
        assert "Valeur non entière" in text


def test_uci_global_oof_kpis_use_pooled_rf_b_metrics_not_fold_means():
    tables = PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition" / "tables"
    measures = (tables / "Key Measures.tmdl").read_text(encoding="utf-8")
    assert "measure 'ROC-AUC OOF global RF-B brut' = CALCULATE(MAX('Model Comparison Summary'[ROC-AUC])" in measures
    assert "measure 'Average Precision OOF global RF-B brut' = CALCULATE(MAX('Model Comparison Summary'[Average Precision])" in measures
    assert "uci-rf-b-nested-oof-raw" in measures
    assert '"nested_grouped_oof"' in measures
    pages = PROJECT / "Smart_Banking_Analytics_UCI.Report" / "definition" / "pages"
    governance = json.loads((pages / "4370c93efdda5208a162" / "visuals" / "7d122618b66b5b82b03b" / "visual.json").read_text(encoding="utf-8"))
    refs = {x["queryRef"] for x in governance["visual"]["query"]["queryState"]["Data"]["projections"]}
    assert "Key Measures.ROC-AUC OOF global RF-B brut" in refs
    assert "Key Measures.Average Precision OOF global RF-B brut" in refs


def test_uci_shap_global_query_bypasses_cyclic_presentation_view():
    tables = PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition" / "tables"
    shap_global = (tables / "SHAP Global.tmdl").read_text(encoding="utf-8")
    assert "Value.NativeQuery(Source" in shap_global
    assert "FROM uci_taiwan.shap_importance" in shap_global
    assert 'Item="v_shap_global"' not in shap_global


def test_uci_powerbi_uses_one_way_fact_to_dimension_relationships():
    relationship_text = (PROJECT / "Smart_Banking_Analytics_UCI.SemanticModel" / "definition" / "relationships.tmdl").read_text(encoding="utf-8")
    relations = relationship_text.strip().split("\n\n")
    business_relations = [block for block in relations if "joinOnDateBehavior:" not in block]
    automatic_date_relations = [block for block in relations if "joinOnDateBehavior: datePartOnly" in block]
    assert len(business_relations) == 4
    assert len(automatic_date_relations) == 2
    assert "Monthly History" in relationship_text and "Client Profile" in relationship_text
    assert "OOF Predictions" in relationship_text and "Model Registry" in relationship_text
    assert "bothDirections" not in relationship_text
    assert all("fromColumn:" in block and "toColumn:" in block for block in relations)


def test_uci_executive_filter_context_uses_client_level_visual_fields():
    pages = PROJECT / "Smart_Banking_Analytics_UCI.Report" / "definition" / "pages"
    page = pages / "dc18c10d261e55778b3d" / "visuals"
    donut = json.loads((page / "5a6c3e169d1f5460852d" / "visual.json").read_text(encoding="utf-8"))
    donut_state = donut["visual"]["query"]["queryState"]
    assert donut_state["Category"]["projections"][0]["field"]["Column"]["Expression"]["SourceRef"]["Entity"] == "Client Profile"
    assert donut_state["Y"]["projections"][0]["field"]["Measure"]["Property"] == "Nombre de clients"
    age = json.loads((page / "58f1e46c5305572a8fa2" / "visual.json").read_text(encoding="utf-8"))
    age_state = age["visual"]["query"]["queryState"]
    assert age_state["Category"]["projections"][0]["field"]["Column"]["Expression"]["SourceRef"]["Entity"] == "Client Profile"
    assert age_state["Y"]["projections"][0]["field"]["Measure"]["Property"] == "Taux de défaut observé"
    monthly = json.loads((page / "9b49065401015cbe87d6" / "visual.json").read_text(encoding="utf-8"))
    monthly_state = monthly["visual"]["query"]["queryState"]
    assert monthly_state["Category"]["projections"][0]["field"]["Column"]["Expression"]["SourceRef"]["Entity"] == "Monthly History"
    assert all(item["field"]["Aggregation"]["Expression"]["Column"]["Expression"]["SourceRef"]["Entity"] == "Monthly History" for item in monthly_state["Y"]["projections"])


def test_uci_builder_preserves_redesign_and_filter_aware_specs():
    source = (Path(__file__).resolve().parents[1] / "dashboard" / "scripts" / "build_uci_powerbi.py").read_text(encoding="utf-8")
    assert '"#16866B"' in source and '"#14283F"' in source and '"#D4A853"' in source
    assert '"fontFamily":"Segoe UI"' in source
    assert '("Client Profile", "default_label")' in source
    assert '("Monthly History", "bill_amount", "average")' in source
    assert '("Client Profile", "age_band_label")' in source


def test_uci_filters_are_compact_dropdowns_and_card_values_are_exact():
    pages = PROJECT / "Smart_Banking_Analytics_UCI.Report" / "definition" / "pages"
    report_meta = json.loads((PROJECT / "Smart_Banking_Analytics_UCI.Report" / "definition" / "report.json").read_text(encoding="utf-8"))
    theme = json.loads((PROJECT / "Smart_Banking_Analytics_UCI.Report" / "StaticResources" / "RegisteredResources" / report_meta["themeCollection"]["customTheme"]["name"]).read_text(encoding="utf-8"))
    assert theme["visualStyles"]["cardVisual"]["*"][0]["value"][0]["labelDisplayUnits"] == 0
    assert theme["visualStyles"]["cardVisual"]["*"][0]["label"][0]["wordWrap"] is True
    slicers = []
    for p in pages.glob("*/visuals/*/visual.json"):
        visual = json.loads(p.read_text(encoding="utf-8"))["visual"]
        if visual.get("visualType") == "slicer":
            slicers.append(visual)
    assert len(slicers) == 7
    assert all(v["objects"]["data"][0]["properties"]["mode"]["expr"]["Literal"]["Value"] == "'Dropdown'" for v in slicers)
    assert all(v["drillFilterOtherVisuals"] is True for v in slicers)


def test_uci_builder_keeps_dropdowns_and_unabbreviated_card_counts():
    source = (Path(__file__).resolve().parents[1] / "dashboard" / "scripts" / "build_uci_powerbi.py").read_text(encoding="utf-8")
    assert "Dropdown" in source
    assert '"labelDisplayUnits":0' in source
    assert '"wordWrap":True' in source


def test_uci_navigation_uses_premium_active_and_inactive_colors():
    pages = PROJECT / "Smart_Banking_Analytics_UCI.Report" / "definition" / "pages"
    page_order = json.loads((pages / "pages.json").read_text(encoding="utf-8"))["pageOrder"]
    for page_id in page_order:
        active_count = 0
        for path in (pages / page_id / "visuals").glob("*/visual.json"):
            visual = json.loads(path.read_text(encoding="utf-8"))["visual"]
            if visual.get("visualType") != "actionButton":
                continue
            target = visual["visualContainerObjects"]["visualLink"][0]["properties"]["navigationSection"]["expr"]["Literal"]["Value"].strip("'")
            fill = visual["objects"]["fill"][1]["properties"]["fillColor"]["solid"]["color"]["expr"]["Literal"]["Value"]
            if target == page_id:
                active_count += 1
                assert fill == "'#D4A853'"
            else:
                assert fill == "'#14283F'"
        assert active_count == 1
