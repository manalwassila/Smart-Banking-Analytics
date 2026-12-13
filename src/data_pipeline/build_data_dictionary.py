"""Build a machine-readable dictionary for the nine source CSV tables."""

from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TABLES = [
    "clients", "financial_profiles", "credit_applications", "credit_history",
    "repayments", "bureau_monthly", "assets", "insurance", "decision_scenarios",
]
BASELINE = {
    "CREDIT_TYPE", "AMOUNT_REQUESTED_MAD", "CREDIT_TERM_MONTHS",
    "MONTHLY_INCOME_MAD", "MONTHLY_EXPENSES_MAD", "EXISTING_DEBT_MAD",
    "OTHER_MONTHLY_PAYMENTS_MAD", "SAVINGS_MAD", "AVG_ACCOUNT_BALANCE_MAD",
    "INCOME_SOURCE", "MONTHLY_FAMILY_EXPENSES_MAD", "ADDITIONAL_MONTHLY_INCOME_MAD",
}
DERIVED = {
    "HOUSEHOLD_MONTHLY_INCOME_MAD": "MONTHLY_INCOME_MAD + ADDITIONAL_MONTHLY_INCOME_MAD (observed identity in the current synthetic CSV; generation source absent)",
    "TOTAL_MONTHLY_COMMITMENTS_MAD": "MONTHLY_EXPENSES_MAD + OTHER_MONTHLY_PAYMENTS_MAD (observed identity in the current synthetic CSV; generation source absent)",
    "DISPOSABLE_INCOME_MAD": "HOUSEHOLD_MONTHLY_INCOME_MAD - TOTAL_MONTHLY_COMMITMENTS_MAD (identity verified on the current CSV)",
    "SAVINGS_TO_MONTHLY_INCOME": "SAVINGS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD (matches current CSV within 0.00005; field name is ambiguous)",
    "HOUSEHOLD_EXPENSE_RATIO": "Observed identity in current CSV: round(TOTAL_MONTHLY_COMMITMENTS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD, 4); commitment composition and generation provenance are documented only by the current source fields, not an external generator.",
    "CREDIT_TO_ANNUAL_INCOME": "Formula not documented; denominator/annualisation convention unknown.",
    "PAYMENT_TO_INCOME_RATIO": "Formula not documented; timing of the payment value is unknown.",
    "DEBT_TO_INCOME_RATIO": "Formula not documented; denominator and debt components are unknown.",
    "ESTIMATED_MONTHLY_INSTALLMENT_MAD": "Formula and calculation time not documented.",
    "TARGET_LABEL": "Textual mapping of TARGET in this dataset; direct label leakage if used as a feature.",
    "DEMO_RISK_SCORE": "Illustrative rule-generated scenario field; not an ML probability; precise formula is not present.",
    "DEMO_RISK_LEVEL": "Illustrative risk band; precise rule thresholds are not present.",
    "RECOMMENDED_DECISION": "Illustrative decision output; generated rule is not present and this is not observed ground truth.",
    "POLICY_SCENARIO_VERSION": "Version label for the illustrative decision scenario.",
}
TABLE_DESCRIPTION = {
    "clients": "Profil démographique, professionnel, logement et composition familiale du client.",
    "financial_profiles": "Revenus, dépenses, dettes, épargne et indicateurs financiers du foyer.",
    "credit_applications": "Demande principale de crédit et cible synthétique de défaut.",
    "credit_history": "Éléments d'historique des crédits, statut et solde.",
    "repayments": "Échéances et paiements, avec dates et retards observés.",
    "bureau_monthly": "Observations mensuelles de comportement et de solde bancaire.",
    "assets": "Patrimoine déclaré, immobilier et autres actifs.",
    "insurance": "Couvertures contractuelles et primes ; aucune donnée médicale documentée.",
    "decision_scenarios": "Sorties illustratives d'une règle de décision synthétique.",
}
FIELD_DESCRIPTION = {
    "SK_ID_CURR": "Identifiant technique du client ; clé de rapprochement, jamais une variable prédictive.",
    "SK_ID_BUREAU": "Identifiant technique d'une ligne d'historique de crédit.",
    "SK_ID_MONTH": "Identifiant technique d'une observation bancaire mensuelle.",
    "SK_ID_INSTALMENT": "Identifiant technique d'une échéance de remboursement.",
    "APPLICATION_DATE": "Date de la demande ; utilisée pour la séparation temporelle, exclue des features du baseline.",
    "TARGET": "Cible binaire synthétique : 1 = défaut observé dans le scénario, 0 = aucun défaut observé.",
    "TARGET_LABEL": "Libellé textuel de TARGET ; à exclure des features.",
    "CREDIT_TYPE": "Catégorie du crédit demandé.",
    "AMOUNT_REQUESTED_MAD": "Montant du crédit demandé, en dirhams marocains.",
    "CREDIT_TERM_MONTHS": "Durée de crédit en mois.",
    "INTEREST_RATE_ANNUAL_PCT": "Taux annuel en pourcentage ; disponibilité avant décision non démontrée.",
    "ESTIMATED_MONTHLY_INSTALLMENT_MAD": "Mensualité estimée en MAD ; formule et disponibilité à l'instant d'intake non documentées.",
    "CREDIT_TO_ANNUAL_INCOME": "Ratio crédit/revenu annuel ; définition exacte non documentée.",
    "PAYMENT_TO_INCOME_RATIO": "Ratio paiement/revenu ; composantes et moment du calcul à confirmer.",
    "DEBT_TO_INCOME_RATIO": "Ratio dette/revenu ; composantes et formule à confirmer.",
    "MONTHLY_INCOME_MAD": "Revenu mensuel déclaré, en MAD.",
    "MONTHLY_EXPENSES_MAD": "Dépenses mensuelles déclarées, en MAD.",
    "EXISTING_DEBT_MAD": "Dette existante, en MAD ; périodicité exacte à confirmer par la source.",
    "OTHER_MONTHLY_PAYMENTS_MAD": "Autres paiements mensuels, en MAD.",
    "SAVINGS_MAD": "Épargne déclarée, en MAD.",
    "AVG_ACCOUNT_BALANCE_MAD": "Solde moyen de compte, en MAD ; période de calcul non précisée.",
    "INCOME_SOURCE": "Catégorie de la source principale de revenu.",
    "MONTHLY_FAMILY_EXPENSES_MAD": "Dépenses familiales mensuelles, en MAD.",
    "ADDITIONAL_MONTHLY_INCOME_MAD": "Revenu mensuel additionnel du foyer, en MAD.",
    "HOUSEHOLD_MONTHLY_INCOME_MAD": "Revenu mensuel total du foyer, en MAD.",
    "TOTAL_MONTHLY_COMMITMENTS_MAD": "Engagements mensuels totaux en MAD ; égaux aux dépenses mensuelles + autres paiements mensuels dans le CSV courant.",
    "DISPOSABLE_INCOME_MAD": "Revenu disponible après engagements, en MAD.",
    "HOUSEHOLD_EXPENSE_RATIO": "Part des engagements mensuels totaux dans le revenu mensuel du foyer ; ratio observé et vérifié sur le CSV courant, sans date de validité source.",
    "SAVINGS_TO_MONTHLY_INCOME": "Ratio épargne/revenu ; formule observée, nom à clarifier.",
    "CREDIT_START_DATE": "Date de début du crédit ; à filtrer selon la date de la demande et les règles métier.",
    "DUE_DATE": "Date d'échéance d'un remboursement ; événement pouvant être postérieur à la demande.",
    "PAYMENT_DATE": "Date réelle de paiement ; indisponible avant paiement.",
    "MONTH_DATE": "Date d'observation mensuelle ; ne peut être utilisée qu'après filtrage temporel strict.",
    "CREDIT_STATUS": "Statut observé du crédit ; date d'observation exacte non indiquée.",
    "OVERDUE_DAYS_MAX": "Retard maximal observé en jours ; fenêtre d'observation à préciser.",
    "PAYMENT_DELAY_DAYS": "Retard de paiement en jours, calculé ou fourni ; postérieur à l'échéance.",
    "IS_LATE_PAYMENT": "Indicateur 0/1 de paiement en retard.",
    "IS_PARTIAL_PAYMENT": "Indicateur 0/1 de paiement partiel.",
    "DEMO_RISK_SCORE": "Score de risque démonstratif issu d'une règle synthétique ; pas une probabilité calibrée.",
    "RECOMMENDED_DECISION": "Décision de démonstration, non vérité terrain et non décision bancaire validée.",
}
TOKEN_FR = {
    "AGE": "âge", "GENDER": "genre", "MARITAL": "situation matrimoniale", "EDUCATION": "niveau d'études",
    "CITY": "ville", "EMPLOYMENT": "situation professionnelle", "CONTRACT": "type de contrat",
    "HOUSING": "situation de logement", "HOUSEHOLD": "foyer", "DEPENDENT": "personne à charge",
    "CHILDREN": "enfant", "FAMILY": "familial", "RESPONSIBILITY": "responsabilité",
    "BANK_TENURE": "ancienneté bancaire", "ACCOUNT_TYPE": "type de compte", "PROPERTY": "propriété immobilière",
    "PROPERTIES": "nombre de propriétés", "OWNS": "détention d'un bien", "FULLY_PAID": "bien entièrement payé",
    "OUTSTANDING": "solde restant dû", "MORTGAGE": "hypothèque", "RENTAL": "revenu locatif",
    "FINANCIAL_ASSETS": "autres actifs financiers", "NET": "net", "COVERAGE": "couverture d'assurance",
    "INSURANCE": "assurance contractuelle", "PREMIUM": "prime", "CONTRACT_STATUS": "statut du contrat",
    "CREDIT": "crédit", "AMOUNT": "montant", "TERM": "durée", "START": "début",
    "STATUS": "statut", "OVERDUE": "impayé/en retard", "DAYS": "jours", "BALANCE": "solde",
    "INSTALMENT": "échéance", "NUMBER": "nombre", "DUE": "dû", "PAYMENT": "paiement",
    "PAID": "payé", "LATE": "en retard", "PARTIAL": "partiel", "UTILIZATION": "taux d'utilisation",
    "ACTIVE": "actif", "MISSED": "manqué", "MONTH": "mensuel", "SCENARIO": "scénario",
    "RISK": "risque", "LEVEL": "niveau", "MAX": "maximum", "AFFORDABLE": "abordable",
    "RECOMMENDED": "recommandé", "FINANCING": "financement", "RATIO": "ratio", "PROPOSED": "proposé",
    "ANNUAL": "annuel", "INTEREST": "intérêt", "ESTIMATED": "estimé", "NEW": "nouveau",
    "HUMAN": "humain", "VALIDATION": "validation", "POLICY": "politique", "VERSION": "version",
    "INCOME": "revenu", "EXPENSES": "dépenses", "DEBT": "dette", "SAVINGS": "épargne",
    "SOURCE": "source", "ADDITIONAL": "additionnel", "COMMITMENTS": "engagements",
    "DISPOSABLE": "disponible", "ASSETS": "actifs", "LIFE": "vie", "LOAN": "prêt",
    "INSURANCE": "assurance", "TARGET": "cible",
}


def _schema_types(schema_path: Path) -> dict[tuple[str, str], str]:
    contents = schema_path.read_text(encoding="utf-8")
    result: dict[tuple[str, str], str] = {}
    table_pattern = re.compile(r"CREATE TABLE IF NOT EXISTS\s+(\w+)\s*\((.*?)\);", re.I | re.S)
    column_pattern = re.compile(
        r"^\s{2,8}(\w+)\s+((?:BIGINT|SMALLINT|INTEGER|INT|DATE|NUMERIC(?:\s*\(\d+\s*,\s*\d+\))?|VARCHAR(?:\s*\(\d+\))?|TEXT|BOOLEAN))(?=\s|,|$)", re.I
    )
    for table_name, body in table_pattern.findall(contents):
        for line in body.splitlines():
            match = column_pattern.match(line)
            if match:
                result[(table_name.lower(), match.group(1).lower())] = match.group(2).strip()
    return result


def _unit(name: str, sql_type: str) -> str:
    if name.endswith("_MAD") or name.endswith("_MAD"): return "MAD; périodicité selon le nom du champ"
    if name.endswith("_PCT"): return "%"
    if name.endswith("_RATIO"): return "Sans unité (ratio)"
    if name.endswith("_MONTHS"): return "mois"
    if name.endswith("_YEARS"): return "années"
    if name.endswith("_DAYS"): return "jours"
    if name.endswith("_DATE"): return "date"
    if name.startswith("SK_ID_"): return "identifiant technique"
    if name.startswith(("IS_", "HAS_", "OWNS_")) or name.endswith("_PAID"):
        return "indicateur 0/1 (à confirmer pour la colonne)"
    if name in {"AGE"}: return "années"
    if any(token in name for token in ("NUMBER_", "COUNT", "SIZE", "DEPENDENTS")): return "nombre"
    if "SCORE" in name: return "échelle synthétique, unité non documentée"
    if name.endswith("_RATE"): return "taux; unité non documentée"
    if sql_type.upper().startswith(("NUMERIC", "INTEGER", "BIGINT", "SMALLINT", "INT")): return "valeur numérique; unité non spécifiée"
    return "catégorie/texte"


def _description(name: str, table: str) -> str:
    if name in FIELD_DESCRIPTION:
        return FIELD_DESCRIPTION[name]
    tokens = name.split("_")
    translated = " ".join(TOKEN_FR.get(token, token.lower()) for token in tokens)
    return f"{translated.capitalize()} associé à la table {TABLE_DESCRIPTION[table]}"


def _availability(name: str, table: str) -> tuple[str, str]:
    if name in {"TARGET", "TARGET_LABEL"}:
        return "Après observation de l'issue", "Cible seulement ; exclue des features"
    if name.startswith("SK_ID_"):
        return "Métadonnée technique", "Exclu des features"
    if name == "APPLICATION_DATE":
        return "Date de l'événement", "Utilisée pour le split temporel uniquement"
    if table == "credit_applications":
        if name in {"CREDIT_TYPE", "AMOUNT_REQUESTED_MAD", "CREDIT_TERM_MONTHS"}:
            return "À l'intake selon la sémantique du champ", "Feature du baseline"
        return "Moment de calcul non établi (potentiellement après intake/décision)", "Exclu du baseline jusqu'à validation métier"
    if table == "financial_profiles":
        usage = (
            "Feature du baseline sous l'hypothèse de snapshot à l'intake"
            if name in BASELINE
            else "Exclu du baseline; disponibilité temporelle non démontrée"
        )
        return "Snapshot supposé fourni à l'intake ; aucune date as-of dans le CSV", usage
    if table == "decision_scenarios":
        return "Sortie de scénario après analyse", "Exclu des features"
    if table in {"repayments", "bureau_monthly", "credit_history"}:
        return "Événement/historique daté ; disponibilité antérieure à APPLICATION_DATE non vérifiée", "Exclu ; nécessite agrégation as-of"
    if table in {"clients", "assets", "insurance"}:
        return "Snapshot sans date de validité", "Exclu du baseline tant que l'instantané n'est pas justifié"
    return "À confirmer", "Exclu tant que la disponibilité n'est pas justifiée"


def build_dictionary(raw_dir: Path = ROOT / "data" / "raw", output_path: Path = ROOT / "docs" / "data_dictionary.csv") -> int:
    schema = _schema_types(ROOT / "database" / "schema.sql")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for table in TABLES:
        csv_path = raw_dir / f"{table}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        with csv_path.open(encoding="utf-8-sig", newline="") as source:
            columns = next(csv.reader(source))
        for name in columns:
            sql_type = schema.get((table, name.lower()), "Type non trouvé dans le schéma de référence")
            availability, model_use = _availability(name, table)
            formula = DERIVED.get(name, "Non documentée dans les fichiers du projet")
            if name in BASELINE:
                model_use = "Feature du baseline, sous l'hypothèse temporelle indiquée"
            rows.append({
                "table": table,
                "variable": name,
                "type_sql": sql_type,
                "description": _description(name, table),
                "unite": _unit(name, sql_type),
                "formule_ou_regle": formula,
                "disponibilite_a_intake": availability,
                "usage_baseline": model_use,
            })
    with output_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    count = build_dictionary()
    print(f"Dictionnaire créé : {count} variables dans docs/data_dictionary.csv")
