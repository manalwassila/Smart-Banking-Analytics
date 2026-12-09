"""Validate CSV/schema compatibility or safely append the source tables to PostgreSQL.

The loader never drops, truncates, replaces, or updates an existing row. Existing
rows with the same key must match the CSV; only new keys are inserted.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import sqlparse
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.schema import MetaData, Table


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SCHEMA_PATH = ROOT / "database" / "schema.sql"
TABLE_ORDER = [
    "clients", "financial_profiles", "credit_applications", "assets", "insurance",
    "decision_scenarios", "credit_history", "repayments", "bureau_monthly",
]
PRIMARY_KEYS = {
    "clients": "sk_id_curr", "financial_profiles": "sk_id_curr",
    "credit_applications": "sk_id_curr", "assets": "sk_id_curr", "insurance": "sk_id_curr",
    "decision_scenarios": "sk_id_curr", "credit_history": "sk_id_bureau",
    "repayments": "sk_id_instalment", "bureau_monthly": "sk_id_month",
}
FOREIGN_KEY_TABLES = {name for name in TABLE_ORDER if name != "clients"}
DATE_COLUMNS = {
    "credit_applications": ["application_date"],
    "credit_history": ["credit_start_date"],
    "repayments": ["due_date", "payment_date"],
    "bureau_monthly": ["month_date"],
}
TABLE_PATTERN = re.compile(r"CREATE TABLE IF NOT EXISTS\s+(\w+)\s*\((.*?)\);", re.I | re.S)
COLUMN_PATTERN = re.compile(
    r"^\s{2,8}(\w+)\s+(BIGINT|SMALLINT|INTEGER|INT|DATE|BOOLEAN|NUMERIC(?:\s*\(\d+\s*,\s*\d+\))?|VARCHAR(?:\s*\(\d+\))?|TEXT)(?=\s|,|$)", re.I
)
BOOLEAN_COLUMNS = {"repayments": ["is_late_payment", "is_partial_payment"]}


def schema_columns(schema_path: Path = SCHEMA_PATH) -> dict[str, list[str]]:
    contents = schema_path.read_text(encoding="utf-8")
    tables: dict[str, list[str]] = {}
    for table, body in TABLE_PATTERN.findall(contents):
        columns = []
        for line in body.splitlines():
            match = COLUMN_PATTERN.match(line)
            if match:
                columns.append(match.group(1).lower())
        tables[table.lower()] = columns
    return tables


def schema_types(schema_path: Path = SCHEMA_PATH) -> dict[str, dict[str, str]]:
    contents = schema_path.read_text(encoding="utf-8")
    tables: dict[str, dict[str, str]] = {}
    for table, body in TABLE_PATTERN.findall(contents):
        columns: dict[str, str] = {}
        for line in body.splitlines():
            match = COLUMN_PATTERN.match(line)
            if match:
                columns[match.group(1).lower()] = match.group(2).split("(", 1)[0].upper()
        tables[table.lower()] = columns
    return tables


def validate_files(raw_dir: Path = RAW_DIR, schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    """Read all CSVs and validate column order, keys, foreign keys, and row integrity."""
    ddl_columns = schema_columns(schema_path)
    expected_tables = set(TABLE_ORDER)
    if set(ddl_columns) != expected_tables:
        raise ValueError(f"Le schéma doit définir exactement neuf tables: {sorted(ddl_columns)}")
    frames: dict[str, pd.DataFrame] = {}
    report = {"schema": str(schema_path), "tables": {}}
    for table in TABLE_ORDER:
        csv_path = raw_dir / f"{table}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        frame = pd.read_csv(csv_path, low_memory=False)
        columns = [str(name).lower() for name in frame.columns]
        if columns != ddl_columns[table]:
            missing = sorted(set(ddl_columns[table]) - set(columns))
            extra = sorted(set(columns) - set(ddl_columns[table]))
            raise ValueError(f"Colonnes CSV/SQL incompatibles pour {table}: manquantes={missing}, supplémentaires={extra}")
        pk = PRIMARY_KEYS[table].upper()
        if frame[pk].isna().any() or frame[pk].duplicated().any():
            raise ValueError(f"Clé primaire CSV absente ou dupliquée dans {table}.{pk}")
        frames[table] = frame
        for column in BOOLEAN_COLUMNS.get(table, []):
            source_values = frame[column.upper()]
            values = pd.to_numeric(source_values, errors="coerce")
            invalid = values.notna() & ~values.isin([0, 1])
            if invalid.any() or (source_values.notna() & values.isna()).any():
                raise ValueError(f"Valeurs booléennes hors 0/1 dans {table}.{column}")
        report["tables"][table] = {
            "rows": int(len(frame)), "columns": len(frame.columns),
            "missing_cells": int(frame.isna().sum().sum()), "primary_key": pk,
            "primary_key_unique": True,
        }
    parent_ids = set(frames["clients"]["SK_ID_CURR"])
    for table in FOREIGN_KEY_TABLES:
        orphan_rows = int((~frames[table]["SK_ID_CURR"].isin(parent_ids)).sum())
        report["tables"][table]["orphan_client_rows"] = orphan_rows
        if orphan_rows:
            raise ValueError(f"{orphan_rows} clés étrangères sans client parent dans {table}")
    return report


def _check_database_schema(connection: Any) -> None:
    inspector = inspect(connection)
    definitions = schema_types()
    for table, columns in schema_columns().items():
        if not inspector.has_table(table):
            raise RuntimeError(f"Table absente après création/vérification du schéma: {table}")
        actual = [column["name"].lower() for column in inspector.get_columns(table)]
        if actual != columns:
            raise RuntimeError(f"Schéma existant incompatible pour {table}; aucune donnée n'a été remplacée")
        actual_types = {column["name"].lower(): re.match(r"\w+", str(column["type"])).group(0).upper()
                        for column in inspector.get_columns(table)}
        mismatches = {name: (expected, actual_types.get(name)) for name, expected in definitions[table].items()
                      if actual_types.get(name) != expected}
        if mismatches:
            raise RuntimeError(f"Types incompatibles dans {table}: {mismatches}; aucune donnée n'a été remplacée")


def append_safely(raw_dir: Path = RAW_DIR, schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    """Create missing tables, verify existing schema, and append only nonconflicting rows."""
    load_dotenv(ROOT / ".env")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL n'est pas défini. Configurez un .env local à partir de .env.example.")
    engine = create_engine(database_url, pool_pre_ping=True, echo=False)
    try:
        result: dict[str, Any] = {"tables": {}}
        # A single transaction means schema creation/import rolls back on any error.
        with engine.begin() as connection:
            for statement in sqlparse.split(schema_path.read_text(encoding="utf-8")):
                statement = sqlparse.format(statement, strip_comments=True).strip()
                if statement:
                    connection.exec_driver_sql(statement)
            _check_database_schema(connection)
            metadata = MetaData()
            for table in TABLE_ORDER:
                frame = pd.read_csv(raw_dir / f"{table}.csv", low_memory=False)
                frame.columns = [column.lower() for column in frame.columns]
                for date_column in DATE_COLUMNS.get(table, []):
                    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise").dt.date
                for boolean_column in BOOLEAN_COLUMNS.get(table, []):
                    values = pd.to_numeric(frame[boolean_column], errors="raise")
                    frame[boolean_column] = values.map({0: False, 1: True}).astype(object)
                pk = PRIMARY_KEYS[table]
                stage = f"_codex_stage_{table}"
                connection.exec_driver_sql(f'CREATE TEMP TABLE "{stage}" (LIKE "{table}" INCLUDING DEFAULTS) ON COMMIT DROP')
                frame.to_sql(stage, con=connection, if_exists="append", index=False, chunksize=2000, method="multi")

                target = Table(table, metadata, autoload_with=connection)
                table_columns = [column.name for column in target.columns]
                join = f's."{pk}" = t."{pk}"'
                comparison = ", ".join(f's."{name}"' for name in table_columns)
                target_comparison = ", ".join(f't."{name}"' for name in table_columns)
                mismatch_sql = text(
                    f'SELECT COUNT(*) FROM "{stage}" s JOIN "{table}" t ON {join} '
                    f'WHERE ROW({comparison}) IS DISTINCT FROM ROW({target_comparison})'
                )
                mismatches = int(connection.execute(mismatch_sql).scalar_one())
                if mismatches:
                    raise RuntimeError(f"{table}: {mismatches} clés existantes ont un contenu différent du CSV; import annulé")

                quoted_columns = ", ".join(f'"{name}"' for name in table_columns)
                insert_sql = (
                    f'INSERT INTO "{table}" ({quoted_columns}) '
                    f'SELECT {quoted_columns} FROM "{stage}" '
                    f'ON CONFLICT ("{pk}") DO NOTHING'
                )
                inserted = int(connection.exec_driver_sql(insert_sql).rowcount or 0)
                result["tables"][table] = {
                    "csv_rows": int(len(frame)), "inserted_rows": inserted,
                    "existing_identical_rows_skipped": int(len(frame) - inserted),
                }
        return result
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--load", action="store_true", help="Effectuer l'import append-only après validation; aucun DROP/TRUNCATE/UPDATE")
    args = parser.parse_args()
    validation = validate_files(args.raw_dir, args.schema)
    print(f"Validation locale OK : {len(validation['tables'])} tables, {sum(x['rows'] for x in validation['tables'].values()):,} lignes.")
    if args.load:
        try:
            imported = append_safely(args.raw_dir, args.schema)
        except Exception as exc:
            # SQLAlchemy hides URL passwords in reprs; do not print URLs or environment values.
            if isinstance(exc, RuntimeError) and "DATABASE_URL" in str(exc):
                print("Import non réalisé : DATABASE_URL absent. Configurez un .env local à partir de .env.example.")
            else:
                print(f"Import non réalisé; transaction annulée si elle avait commencé ({type(exc).__name__}).")
            raise SystemExit(2) from None
        for table, detail in imported["tables"].items():
            print(f"{table}: insérées={detail['inserted_rows']}, lignes identiques déjà présentes={detail['existing_identical_rows_skipped']}")
    else:
        print("Mode vérification uniquement; aucune connexion ni écriture PostgreSQL. Ajouter --load pour importer.")


if __name__ == "__main__":
    main()
