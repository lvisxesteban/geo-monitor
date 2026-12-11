"""Orquestador diario automatizado del Monitor Geodésico Norte Grande (Fase 5, Paso 7).

Ejecuta el pipeline completo en orden estricto de dependencias con:
- Lock de exclusión mutua (`data/logs/update_daily.lock`) y manejo de bloqueo DuckDB.
- Separación entre etapas críticas (abortan en fallo) y exploratorias (tolerantes a fallo de API).
- Logging dual (consola + `data/logs/update_daily_YYYYMMDD.log`).
- Estado persistido en `data/logs/last_update_status.json` para consumo del dashboard.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

from geo_monitor.config import Settings, load_settings

logger = logging.getLogger("geo_monitor.update_daily")


@dataclass
class StageResult:
    name: str
    status: str  # OK | WARN | SKIP | FAIL
    duration_s: float
    critical: bool
    detail: str = ""


def _project_root(cfg: Settings) -> Path:
    return Path(cfg.storage.duckdb_path).resolve().parents[2]


def _setup_logging(log_dir: Path, dry_run: bool) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    today_tag = datetime.now(UTC).strftime("%Y%m%d")
    log_path = log_dir / f"update_daily_{today_tag}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    stream_h = logging.StreamHandler(sys.stdout)
    stream_h.setFormatter(fmt)
    root_logger.addHandler(stream_h)

    if not dry_run:
        file_h = logging.FileHandler(log_path, encoding="utf-8")
        file_h.setFormatter(fmt)
        root_logger.addHandler(file_h)

    # Reducir ruido HTTP en logs diarios
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return log_path


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@contextmanager
def _acquire_lock(lock_path: Path):
    """Adquiere un archivo lock exclusivo para evitar ejecuciones concurrentes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            old_pid = int(existing.get("pid", -1))
            started = str(existing.get("started_at_utc", "desconocido"))
        except (OSError, ValueError, TypeError):
            old_pid = -1
            started = "desconocido"

        if _is_pid_running(old_pid):
            msg = (
                f"Otra instancia de update_daily.py ya está en ejecución "
                f"(PID={old_pid}, inicio={started}, lock={lock_path})."
            )
            raise RuntimeError(msg)

        logger.warning(
            "Lock huérfano detectado (PID=%s ya no existe). Limpiando %s...",
            old_pid,
            lock_path,
        )
        lock_path.unlink(missing_ok=True)

    payload = {
        "pid": os.getpid(),
        "started_at_utc": datetime.now(UTC).isoformat(),
        "argv": sys.argv,
    }
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        msg = f"No se pudo adquirir lock exclusivo en {lock_path} (posible carrera concurrente)."
        raise RuntimeError(msg) from exc

    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def _is_duckdb_lock_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, duckdb.IOException) and (
        "lock" in text or "cannot open file" in text or "being used by another process" in text
    )


def _table_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    row = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [table_name],
    ).fetchone()
    return bool(row and row[0] > 0)


def _iso_or_none(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    return str(val)


def take_db_snapshot(cfg: Settings) -> dict[str, Any]:
    """Lee métricas clave de frescura en DuckDB (modo read_only=True)."""
    db_path = cfg.storage.duckdb_path
    tbl_comp = cfg.storage.tables.get("composite_daily_scores", "composite_daily_scores")
    tbl_gnss = cfg.storage.tables.get("gnss_raw", "gnss_raw")
    tbl_eq = cfg.storage.tables.get("earthquakes", "earthquakes")

    snap: dict[str, Any] = {
        "composite_max_date": None,
        "composite_rows": 0,
        "gnss_max_date": None,
        "gnss_rows": 0,
        "eq_max_date": None,
        "eq_rows": 0,
    }
    if not db_path.exists():
        return snap

    with duckdb.connect(str(db_path), read_only=True) as con:
        if _table_exists(con, tbl_comp):
            row = con.execute(f"SELECT MAX(obs_date), COUNT(*) FROM {tbl_comp}").fetchone()
            if row:
                snap["composite_max_date"] = _iso_or_none(row[0])
                snap["composite_rows"] = int(row[1] or 0)

        if _table_exists(con, tbl_gnss):
            row = con.execute(f"SELECT MAX(obs_date), COUNT(*) FROM {tbl_gnss}").fetchone()
            if row:
                snap["gnss_max_date"] = _iso_or_none(row[0])
                snap["gnss_rows"] = int(row[1] or 0)

        if _table_exists(con, tbl_eq):
            row = con.execute(
                f"SELECT CAST(MAX(time_utc) AS DATE), COUNT(*) FROM {tbl_eq}"
            ).fetchone()
            if row:
                snap["eq_max_date"] = _iso_or_none(row[0])
                snap["eq_rows"] = int(row[1] or 0)

    return snap


def read_monitor_current_state(cfg: Settings) -> dict[str, Any]:
    """Lee la fila más reciente de composite_daily_scores para el resumen final."""
    db_path = cfg.storage.duckdb_path
    tbl_comp = cfg.storage.tables.get("composite_daily_scores", "composite_daily_scores")
    if not db_path.exists():
        return {}

    with duckdb.connect(str(db_path), read_only=True) as con:
        if not _table_exists(con, tbl_comp):
            return {}
        row = con.execute(
            f"""
            SELECT
                obs_date,
                pct_strict,
                pct_mixed,
                pct_exploratory,
                domain_coherence
            FROM {tbl_comp}
            ORDER BY obs_date DESC
            LIMIT 1
            """
        ).fetchone()
        if not row:
            return {}

        return {
            "latest_date": _iso_or_none(row[0]),
            "pct_strict": round(float(row[1]), 2) if row[1] is not None else None,
            "pct_mixed": round(float(row[2]), 2) if row[2] is not None else None,
            "pct_exploratory": round(float(row[3]), 2) if row[3] is not None else None,
            "domain_coherence": round(float(row[4]), 4) if row[4] is not None else None,
        }


def _invoke_module_fn(module_path: str, func_name: str, **kwargs: Any) -> Any:
    """Importa dinámicamente un pipeline y pasa solo los kwargs aceptados por su firma."""
    mod = importlib.import_module(module_path)
    fn = getattr(mod, func_name)
    sig = inspect.signature(fn)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**accepted)


def _refresh_dashboard_cache(
    cfg: Settings,
    date_changed: bool,
) -> str:
    """Refresca catalog_summary_30d.parquet y limpia cachés individuales vencidos si avanzó la fecha."""
    from geo_monitor.app.event_auditor import _cache_dir, precompute_catalog_audits

    cache_dir = _cache_dir(cfg)
    removed = 0
    if date_changed and cache_dir.exists():
        for stale in cache_dir.iterdir():
            if stale.is_file() and stale.suffix in {".parquet", ".json"}:
                stale.unlink(missing_ok=True)
                removed += 1

    df_summary = precompute_catalog_audits(
        min_magnitude=5.5,
        window_days=30,
        post_days=15,
        alert_pct=90.0,
        settings=cfg,
    )
    msg = f"{df_summary.height} eventos cacheados (30d)"
    if removed > 0:
        msg += f" | {removed} archivos vencidos purgados"
    return msg


def _run_stage(
    name: str,
    critical: bool,
    skip_reason: str | None,
    fn: Callable[[], Any],
) -> StageResult:
    if skip_reason is not None:
        logger.info("[SKIP] %-34s (%s)", name, skip_reason)
        return StageResult(
            name=name,
            status="SKIP",
            duration_s=0.0,
            critical=critical,
            detail=skip_reason,
        )

    logger.info("[START] %s ...", name)
    t0 = time.perf_counter()
    try:
        ret = fn()
        elapsed = round(time.perf_counter() - t0, 2)
        detail = ret if isinstance(ret, str) else ""
        logger.info("[OK]   %-34s (%.2fs)%s", name, elapsed, f" | {detail}" if detail else "")
        return StageResult(
            name=name,
            status="OK",
            duration_s=elapsed,
            critical=critical,
            detail=detail,
        )
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        if _is_duckdb_lock_error(exc):
            logger.error(
                "[FAIL] %s: DuckDB está bloqueada por otro proceso de escritura. "
                "Cierra sesiones abiertas (Streamlit/Jupyter/DBeaver) y reintenta. Error: %s",
                name,
                exc,
            )
            return StageResult(
                name=name,
                status="FAIL",
                duration_s=elapsed,
                critical=True,
                detail=f"DuckDB lock error: {exc}",
            )

        if critical:
            logger.exception("[FAIL] Etapa crítica fallida (%s)", name)
            return StageResult(
                name=name,
                status="FAIL",
                duration_s=elapsed,
                critical=True,
                detail=str(exc),
            )

        logger.warning(
            "[WARNING] Etapa exploratoria fallida (%s) — continuando con últimos datos válidos "
            "en DuckDB. Error: %s",
            name,
            exc,
            exc_info=True,
        )
        return StageResult(
            name=name,
            status="WARN",
            duration_s=elapsed,
            critical=False,
            detail=str(exc),
        )


def _date_delta_days(before_iso: str | None, after_iso: str | None) -> int | None:
    if not before_iso or not after_iso:
        return None
    try:
        return (date.fromisoformat(after_iso) - date.fromisoformat(before_iso)).days
    except ValueError:
        return None


def _print_summary(
    results: list[StageResult],
    snap_before: dict[str, Any],
    snap_after: dict[str, Any],
    monitor_state: dict[str, Any],
    total_s: float,
    overall_status: str,
) -> None:
    print("\n" + "=" * 78)
    print(f"RESUMEN ACTUALIZACIÓN DIARIA — ESTADO: {overall_status} ({total_s:.2f}s)")
    print("=" * 78)
    print(f"{'Etapa':<36} {'Estado':<8} {'Duración':>10}  Detalle")
    print("-" * 78)
    for r in results:
        dur = f"{r.duration_s:.2f}s" if r.status != "SKIP" else "-"
        det = (r.detail[:32] + "...") if len(r.detail) > 35 else r.detail
        print(f"{r.name:<36} {r.status:<8} {dur:>10}  {det}")

    print("\n--- Avance de Datos (DuckDB) ---")
    comp_delta = _date_delta_days(
        snap_before.get("composite_max_date"), snap_after.get("composite_max_date")
    )
    gnss_delta = _date_delta_days(
        snap_before.get("gnss_max_date"), snap_after.get("gnss_max_date")
    )
    eq_delta_rows = int(snap_after.get("eq_rows", 0)) - int(snap_before.get("eq_rows", 0))

    print(
        f"  composite_daily_scores : {snap_before.get('composite_max_date')} -> "
        f"{snap_after.get('composite_max_date')} (delta={comp_delta}d)"
    )
    print(
        f"  gnss_raw               : {snap_before.get('gnss_max_date')} -> "
        f"{snap_after.get('gnss_max_date')} (delta={gnss_delta}d)"
    )
    print(
        f"  earthquakes            : {snap_before.get('eq_max_date')} -> "
        f"{snap_after.get('eq_max_date')} (sismos nuevos={eq_delta_rows:+d})"
    )

    if monitor_state:
        print("\n--- Estado Actual del Monitor ---")
        print(f"  Última fecha     : {monitor_state.get('latest_date')}")
        print(f"  pct_strict       : {monitor_state.get('pct_strict')}%")
        print(f"  pct_mixed        : {monitor_state.get('pct_mixed')}%")
        print(f"  pct_exploratory  : {monitor_state.get('pct_exploratory')}%")
        print(f"  domain_coherence : {monitor_state.get('domain_coherence')}")
    print("=" * 78 + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orquestador diario automatizado del Monitor Geodésico Norte Grande."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra el plan de etapas y flags activos sin modificar DuckDB ni descargar nada.",
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Salta descargas UNR/USGS y recalcula desde los datos ya almacenados en DuckDB.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Fuerza refresco de cachés externos en Bloques C, D y E (IERS, ERA5, ISC, UHSLC).",
    )
    parser.add_argument(
        "--with-molchan",
        action="store_true",
        help="Recalcula Molchan + IAAFT (500 surrogates) en composite.pipeline (uso mensual).",
    )
    parser.add_argument(
        "--include-ambient-noise",
        action="store_true",
        help="Incluye Bloque F (ambient_noise), omitido por defecto por ser pesado en red.",
    )
    parser.add_argument(
        "--strict-all",
        action="store_true",
        help="Aborta el pipeline ante fallos en Bloques C/E/F (en lugar de continuar con WARNING).",
    )
    parser.add_argument(
        "--only-composite",
        action="store_true",
        help="Salta Fases 1-3 y Bloques A-E; solo refresca composite.pipeline y caché dashboard.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    cfg = load_settings()
    root = _project_root(cfg)
    logs_dir = root / "data" / "logs"
    lock_path = logs_dir / "update_daily.lock"
    status_path = logs_dir / "last_update_status.json"
    log_path = _setup_logging(logs_dir, dry_run=args.dry_run)

    # Plan de etapas (nombre, crítico, skip_reason)
    skip_ing = "flag --only-composite" if args.only_composite else (
        "flag --skip-ingestion" if args.skip_ingestion else None
    )
    skip_pre_sig = "flag --only-composite" if args.only_composite else None
    skip_block_f = (
        "flag --only-composite"
        if args.only_composite
        else (None if args.include_ambient_noise else "omitido por defecto (--include-ambient-noise)")
    )
    expl_critical = bool(args.strict_all)

    plan: list[tuple[str, bool, str | None]] = [
        ("1a. Ingesta UNR (GNSS + steps)", True, skip_ing),
        ("1b. Ingesta USGS (earthquakes)", True, skip_ing),
        ("2.  Preprocesamiento (Fase 2)", True, skip_pre_sig),
        ("3.  Features Base (Fase 3)", True, skip_pre_sig),
        ("4A. Bloque A (geodesy_strain)", True, skip_pre_sig),
        ("4B. Bloque B (seismic_stats)", True, skip_pre_sig),
        ("4C. Bloque C (external_forcing)", expl_critical, skip_pre_sig),
        ("4D. Bloque D (local_catalog)", True, skip_pre_sig),
        ("4E. Bloque E (sea_level)", expl_critical, skip_pre_sig),
        ("4F. Bloque F (ambient_noise)", expl_critical, skip_block_f),
        ("5.  Motor Compuesto v2", True, None),
        ("6.  Caché Auditoría Dashboard", True, None),
    ]

    if args.dry_run:
        print("\n=== DRY-RUN: PLAN DE ACTUALIZACIÓN DIARIA ===")
        print(f"DuckDB          : {cfg.storage.duckdb_path}")
        print(f"Lockfile        : {lock_path}")
        print(f"Log destino     : {log_path}")
        print(f"Status JSON     : {status_path}")
        print(
            "Flags activos   : "
            f"skip_ingestion={args.skip_ingestion}, force_refresh={args.force_refresh}, "
            f"with_molchan={args.with_molchan}, include_ambient_noise={args.include_ambient_noise}, "
            f"strict_all={args.strict_all}, only_composite={args.only_composite}"
        )
        print("\nEtapas programadas:")
        for name, crit, reason in plan:
            action = f"SKIP ({reason})" if reason else "RUN"
            tier = "CRÍTICA" if crit else "TOLERANTE"
            print(f"  - {name:<36} [{tier:<9}] -> {action}")
        print("=============================================\n")
        return 0

    t_global0 = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()

    try:
        with _acquire_lock(lock_path):
            logger.info("Inicio de update_daily.py | PID=%d | log=%s", os.getpid(), log_path)
            try:
                snap_before = take_db_snapshot(cfg)
            except duckdb.IOException as exc:
                logger.error(
                    "No se pudo leer DuckDB al inicio (posible bloqueo de escritura): %s", exc
                )
                return 2

            logger.info(
                "Snapshot previo | composite=%s | gnss=%s | eq=%s (%d eventos)",
                snap_before["composite_max_date"],
                snap_before["gnss_max_date"],
                snap_before["eq_max_date"],
                snap_before["eq_rows"],
            )

            stage_callables: dict[str, Callable[[], Any]] = {
                "1a. Ingesta UNR (GNSS + steps)": lambda: _invoke_module_fn(
                    "geo_monitor.ingestion.unr_client", "run_unr_pipeline"
                ),
                "1b. Ingesta USGS (earthquakes)": lambda: _invoke_module_fn(
                    "geo_monitor.ingestion.usgs_client", "run_usgs_pipeline"
                ),
                "2.  Preprocesamiento (Fase 2)": lambda: _invoke_module_fn(
                    "geo_monitor.preprocessing.pipeline", "run_preprocessing_pipeline"
                ),
                "3.  Features Base (Fase 3)": lambda: _invoke_module_fn(
                    "geo_monitor.features.pipeline", "run_features_pipeline"
                ),
                "4A. Bloque A (geodesy_strain)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.geodesy_strain.pipeline",
                    "run_geodesy_strain_pipeline",
                ),
                "4B. Bloque B (seismic_stats)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.seismic_stats.pipeline",
                    "run_seismic_stats_pipeline",
                ),
                "4C. Bloque C (external_forcing)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.external_forcing.pipeline",
                    "run_external_forcing_pipeline",
                    force_refresh=args.force_refresh,
                ),
                "4D. Bloque D (local_catalog)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.local_catalog.pipeline",
                    "run_local_catalog_pipeline",
                    force_refresh=args.force_refresh,
                ),
                "4E. Bloque E (sea_level)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.sea_level.pipeline",
                    "run_sea_level_pipeline",
                    force_refresh=args.force_refresh,
                ),
                "4F. Bloque F (ambient_noise)": lambda: _invoke_module_fn(
                    "geo_monitor.signals.ambient_noise.pipeline",
                    "run_ambient_noise_pipeline",
                    force_refresh=args.force_refresh,
                ),
                "5.  Motor Compuesto v2": lambda: _invoke_module_fn(
                    "geo_monitor.composite.pipeline",
                    "run_composite_pipeline",
                    skip_molchan=not args.with_molchan,
                ),
            }

            results: list[StageResult] = []
            aborted = False

            for name, crit, reason in plan:
                if aborted:
                    results.append(
                        StageResult(
                            name=name,
                            status="SKIP",
                            duration_s=0.0,
                            critical=crit,
                            detail="abortado por fallo crítico previo",
                        )
                    )
                    continue

                if name == "6.  Caché Auditoría Dashboard":
                    snap_mid = take_db_snapshot(cfg)
                    date_changed = (
                        snap_mid.get("composite_max_date") != snap_before.get("composite_max_date")
                    )
                    def fn(dc=date_changed):
                        return _refresh_dashboard_cache(cfg, date_changed=dc)
                else:
                    fn = stage_callables[name]

                res = _run_stage(name=name, critical=crit, skip_reason=reason, fn=fn)
                results.append(res)
                if res.status == "FAIL":
                    aborted = True

            snap_after = take_db_snapshot(cfg)
            monitor_state = read_monitor_current_state(cfg)
            total_s = round(time.perf_counter() - t_global0, 2)

            has_fail = any(r.status == "FAIL" for r in results)
            has_warn = any(r.status == "WARN" for r in results)
            overall = "FAIL" if has_fail else ("WARN" if has_warn else "OK")

            status_payload = {
                "overall_status": overall,
                "started_at_utc": started_utc,
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "total_duration_s": total_s,
                "log_file": str(log_path),
                "flags": {
                    "skip_ingestion": args.skip_ingestion,
                    "force_refresh": args.force_refresh,
                    "with_molchan": args.with_molchan,
                    "include_ambient_noise": args.include_ambient_noise,
                    "strict_all": args.strict_all,
                    "only_composite": args.only_composite,
                },
                "snapshot_before": snap_before,
                "snapshot_after": snap_after,
                "monitor_state": monitor_state,
                "stages": [asdict(r) for r in results],
            }
            status_path.write_text(
                json.dumps(status_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            _print_summary(
                results=results,
                snap_before=snap_before,
                snap_after=snap_after,
                monitor_state=monitor_state,
                total_s=total_s,
                overall_status=overall,
            )
            return 1 if has_fail else 0

    except RuntimeError as exc:
        logger.error("[LOCK] %s", exc)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())