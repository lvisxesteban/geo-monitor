"""CLI para validar catálogo vs DuckDB, pre-calcular caché y medir frío vs caliente."""

from __future__ import annotations

import argparse
import logging
import time

import polars as pl

from geo_monitor.app.catalog import list_signals_by_role, load_signals_catalog
from geo_monitor.app.data_layer import _existing_tables, _table_columns, open_readonly_duckdb
from geo_monitor.app.event_auditor import (
    _cache_dir,
    audit_earthquake_window,
    precompute_catalog_audits,
)
from geo_monitor.config import load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def validate_catalog_against_duckdb() -> None:
    """Valida que tablas y columnas de signals_catalog.yaml existan en DuckDB."""
    cfg = load_settings()
    cat = load_signals_catalog()
    missing: list[str] = []

    with open_readonly_duckdb(cfg) as con:
        tables = _existing_tables(con)
        col_cache: dict[str, set[str]] = {}
        for sig in cat.signals:
            tbl = cfg.storage.tables.get(sig.table_name, sig.table_name)
            if tbl not in tables:
                missing.append(f"{sig.signal_id} -> tabla faltante '{tbl}'")
                continue
            if tbl not in col_cache:
                col_cache[tbl] = _table_columns(con, tbl)
            if sig.column_name not in col_cache[tbl]:
                missing.append(f"{sig.signal_id} -> columna faltante '{tbl}.{sig.column_name}'")

    if missing:
        logger.warning("Advertencias al validar catálogo contra DuckDB (%d):", len(missing))
        for item in missing:
            logger.warning("  - %s", item)
    else:
        logger.info("[OK] Catálogo validado 100%% contra el esquema real de DuckDB.")


def _find_iquique_2014_event_id(min_mag: float = 5.5) -> str | None:
    """Busca el evento de Iquique 2014 (Mw ~ 8.2, 2014-04-01) en el catálogo."""
    cfg = load_settings()
    eq_tbl = cfg.storage.tables.get("earthquakes", "earthquakes")
    with open_readonly_duckdb(cfg) as con:
        df = con.sql(
            f"""
            SELECT event_id, magnitude, time_utc, place
            FROM {eq_tbl}
            WHERE CAST(time_utc AS DATE) BETWEEN DATE '2014-03-31' AND DATE '2014-04-02'
              AND magnitude >= {float(min_mag)}
            ORDER BY magnitude DESC
            LIMIT 1
            """
        ).pl()
    if df.is_empty():
        return None
    return str(df["event_id"][0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-cálculo de caché y smoke test del backend (Paso 2, Fase 5)."
    )
    parser.add_argument("--min-mag", type=float, default=5.5)
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument("--post-days", type=int, default=15)
    parser.add_argument("--alert-pct", type=float, default=90.0)
    args = parser.parse_args()

    cfg = load_settings()
    cat = load_signals_catalog()

    # 1. Validar YAML contra DuckDB
    validate_catalog_against_duckdb()

    # 2. Pre-calcular resumen del catálogo
    t0 = time.perf_counter()
    df_summary = precompute_catalog_audits(
        min_magnitude=args.min_mag,
        window_days=args.window_days,
        post_days=args.post_days,
        alert_pct=args.alert_pct,
        settings=cfg,
    )
    precomp_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "[OK] Pre-cálculo completado (%d eventos en %.1f ms) -> %s",
        df_summary.height,
        precomp_ms,
        _cache_dir(cfg) / f"catalog_summary_{args.window_days}d.parquet",
    )

    # 3. Benchmark frío vs caliente sobre Iquique 2014
    iq_id = _find_iquique_2014_event_id(min_mag=args.min_mag)
    if iq_id is not None:
        # Borrar archivo previo si existiera para medir frío real
        from geo_monitor.app.event_auditor import _event_cache_path

        c_path = _event_cache_path(
            _cache_dir(cfg), iq_id, args.window_days, args.post_days, args.alert_pct
        )
        if c_path.exists():
            c_path.unlink()

        t_cold0 = time.perf_counter()
        res_cold = audit_earthquake_window(
            event_id=iq_id,
            window_days=args.window_days,
            post_days=args.post_days,
            alert_pct=args.alert_pct,
            use_cache=True,
            settings=cfg,
        )
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        t_hot0 = time.perf_counter()
        _ = audit_earthquake_window(
            event_id=iq_id,
            window_days=args.window_days,
            post_days=args.post_days,
            alert_pct=args.alert_pct,
            use_cache=True,
            settings=cfg,
        )
        hot_ms = (time.perf_counter() - t_hot0) * 1000.0

        print("\n=== BENCHMARK CACHÉ PRE-SISMO (IQUIQUE 2014) ===")
        print(f"Evento           : {res_cold.event_id} | Mw {res_cold.magnitude} | {res_cold.place}")
        print(f"Ventana causal   : [{res_cold.causal_start_date}, {res_cold.causal_end_date}]")
        print(f"Caché en frío    : {cold_ms:7.2f} ms")
        print(f"Caché en caliente: {hot_ms:7.2f} ms")
        print(
            f"Estricto p>=90%  : captured={res_cold.strict.captured_p90} | "
            f"max_pct={res_cold.strict.max_pre_pct} | lead_time={res_cold.strict.lead_time_days}d"
        )
    else:
        logger.warning("No se encontró evento de Iquique 2014 con Mw >= %.1f.", args.min_mag)

    # 4. Resumen por rol
    by_role = list_signals_by_role(catalog=cat)
    print("\n=== SEÑALES CATALOGADAS POR ROL ===")
    for role_name in ("strict", "exploratory", "context", "discarded"):
        sigs = by_role.get(role_name, [])  # type: ignore[union-attr]
        print(f"  {role_name:12s}: {len(sigs)}")

    # 5. Tabla de captura sismos Mw >= 6.0 someros
    if not df_summary.is_empty():
        df_m60_shallow = df_summary.filter(
            (pl.col("magnitude") >= 6.0) & (pl.col("depth_class") == "shallow")
        ).sort("event_date")
        print(
            f"\n=== CAPTURA SISMOS SOMEROS (<=60 km) Mw >= 6.0 (N={df_m60_shallow.height}, "
            f"ventana {args.window_days}d, p>={args.alert_pct:g}%) ==="
        )
        if not df_m60_shallow.is_empty():
            print(
                df_m60_shallow.select(
                    "event_date",
                    "magnitude",
                    "depth_km",
                    "is_declustered_m60",
                    "captured_strict_p90",
                    "max_pre_pct_strict",
                    "lead_time_days",
                )
            )


if __name__ == "__main__":
    main()