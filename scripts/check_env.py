"""Smoke test de cierre para Fase 0: valida librerías, configuración y DuckDB."""

import importlib
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "polars",
    "duckdb",
    "pyarrow",
    "numpy",
    "scipy",
    "statsmodels",
    "sklearn",
    "ruptures",
    "httpx",
    "tenacity",
    "yaml",
    "pydantic",
    "streamlit",
    "plotly",
]


def check_imports() -> bool:
    print("1. Verificando importaciones de librerías...")
    failed = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"   [OK] {pkg}")
        except ImportError as exc:
            print(f"   [FAIL] {pkg} -> {exc}")
            failed.append(pkg)
    return len(failed) == 0


def check_config(config_path: Path) -> bool:
    print(f"\n2. Verificando configuración en {config_path}...")
    if not config_path.exists():
        print(f"   [FAIL] No se encontró {config_path}")
        return False

    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_keys = ["project", "storage", "geography", "sources", "analysis_defaults"]
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        print(f"   [FAIL] Faltan claves principales en settings.yaml: {missing}")
        return False

    stations = cfg["geography"]["target_stations"]
    print(f"   [OK] settings.yaml válido ({len(stations)} estaciones configuradas)")
    return True


def check_duckdb_polars(db_dir: Path) -> bool:
    print("\n3. Verificando integración DuckDB + Polars...")
    import duckdb
    import polars as pl

    db_dir.mkdir(parents=True, exist_ok=True)
    test_db = db_dir / "_smoke_test.duckdb"

    try:
        df_in = pl.DataFrame({"station": ["IQQE", "PB01"], "east_mm": [1.25, -0.85]}) # noqa: F841
        with duckdb.connect(str(test_db)) as con:
            con.execute("CREATE TABLE test_gnss AS SELECT * FROM df_in")
            df_out = con.sql("SELECT COUNT(*) AS n FROM test_gnss").pl()

        row_count = df_out["n"][0]
        assert row_count == 2, f"Se esperaban 2 filas, se obtuvieron {row_count}"
        print("   [OK] DuckDB creó, escribió y consultó vía Polars correctamente")
        return True
    except Exception as exc:
        print(f"   [FAIL] Error en prueba DuckDB/Polars: {exc}")
        return False
    finally:
        if test_db.exists():
            test_db.unlink()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    checks = [
        check_imports(),
        check_config(root / "config" / "settings.yaml"),
        check_duckdb_polars(root / "data" / "db"),
    ]

    print("\n" + "=" * 50)
    if all(checks):
        print("FASE 0 VERIFICADA: Entorno 100% operativo.")
        sys.exit(0)
    else:
        print("FASE 0 INCOMPLETA: Revisa los errores marcados con [FAIL].")
        sys.exit(1)


if __name__ == "__main__":
    main()