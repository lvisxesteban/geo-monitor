"""Utilidades de conexión e inicialización de esquema en DuckDB."""

from pathlib import Path

import duckdb


def init_database(db_path: Path) -> None:
    """Crea el directorio de BD y ejecuta schema.sql de forma idempotente."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")

    with duckdb.connect(str(db_path)) as con:
        con.execute(schema_sql)