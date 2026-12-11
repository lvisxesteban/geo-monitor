"""Motor de auditoría pre-sísmica estrictamente causal ([T - X, T - 1]) con caché de 2 capas."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from geo_monitor.app.catalog import SignalsCatalog, load_signals_catalog
from geo_monitor.app.data_layer import (
    load_composite_scores,
    load_earthquake_catalog,
    load_unified_signals_panel,
)
from geo_monitor.config import Settings, load_settings

logger = logging.getLogger(__name__)


@dataclass
class IndexWindowSummary:
    """Resumen causal en [T - X, T - 1] para un índice compuesto."""

    index_name: str
    captured_p90: bool
    captured_p95: bool
    first_alert_date: str | None
    lead_time_days: int | None
    max_pre_pct: float | None
    max_pre_score: float | None
    max_pre_gain_m60: float | None
    max_pre_gain_m65: float | None


@dataclass
class EventAuditResult:
    """Resultado estructurado de auditoría pre-sísmica para un evento dado."""

    event_id: str
    place: str
    event_time_utc: str
    event_date: str
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    depth_class: str
    is_declustered_m60: bool
    is_declustered_m65: bool
    window_days: int
    post_days: int
    alert_pct: float
    causal_start_date: str
    causal_end_date: str
    db_max_score_date: str
    strict: IndexWindowSummary
    exploratory: IndexWindowSummary
    mixed: IndexWindowSummary
    domain_summary: dict[str, float | None]
    signal_semaphore: list[dict[str, object]]
    series_records: list[dict[str, object]]

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, payload: dict[str, object]) -> EventAuditResult:
        strict_raw = dict(payload["strict"])  # type: ignore[arg-type]
        exp_raw = dict(payload["exploratory"])  # type: ignore[arg-type]
        mix_raw = dict(payload["mixed"])  # type: ignore[arg-type]
        return cls(
            event_id=str(payload["event_id"]),
            place=str(payload["place"]),
            event_time_utc=str(payload["event_time_utc"]),
            event_date=str(payload["event_date"]),
            latitude=float(payload["latitude"]),  # type: ignore[arg-type]
            longitude=float(payload["longitude"]),  # type: ignore[arg-type]
            depth_km=float(payload["depth_km"]),  # type: ignore[arg-type]
            magnitude=float(payload["magnitude"]),  # type: ignore[arg-type]
            depth_class=str(payload["depth_class"]),
            is_declustered_m60=bool(payload["is_declustered_m60"]),
            is_declustered_m65=bool(payload["is_declustered_m65"]),
            window_days=int(payload["window_days"]),  # type: ignore[arg-type]
            post_days=int(payload["post_days"]),  # type: ignore[arg-type]
            alert_pct=float(payload["alert_pct"]),  # type: ignore[arg-type]
            causal_start_date=str(payload["causal_start_date"]),
            causal_end_date=str(payload["causal_end_date"]),
            db_max_score_date=str(payload["db_max_score_date"]),
            strict=IndexWindowSummary(**strict_raw),  # type: ignore[arg-type]
            exploratory=IndexWindowSummary(**exp_raw),  # type: ignore[arg-type]
            mixed=IndexWindowSummary(**mix_raw),  # type: ignore[arg-type]
            domain_summary=dict(payload["domain_summary"]),  # type: ignore[arg-type]
            signal_semaphore=list(payload["signal_semaphore"]),  # type: ignore[arg-type]
            series_records=list(payload["series_records"]),  # type: ignore[arg-type]
        )


def _cache_dir(settings: Settings) -> Path:
    root = Path(__file__).resolve().parents[3]
    out = root / "data" / "cache" / "event_audit"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _safe_event_slug(event_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in event_id)


def _event_cache_path(
    cache_root: Path,
    event_id: str,
    window_days: int,
    post_days: int,
    alert_pct: float,
) -> Path:
    slug = _safe_event_slug(event_id)
    pct_tag = f"{alert_pct:g}".replace(".", "p")
    return cache_root / f"{slug}_w{window_days}_post{post_days}_p{pct_tag}.json"


def _summarize_index_window(
    df_pre: pl.DataFrame,
    event_date: date,
    index_name: str,
    pct_col: str,
    score_col: str,
    gain60_col: str,
    gain65_col: str,
    alert_pct: float,
) -> IndexWindowSummary:
    """Evalúa un índice estrictamente sobre df_pre ([T - X, T - 1])."""
    if df_pre.is_empty():
        return IndexWindowSummary(
            index_name=index_name,
            captured_p90=False,
            captured_p95=False,
            first_alert_date=None,
            lead_time_days=None,
            max_pre_pct=None,
            max_pre_score=None,
            max_pre_gain_m60=None,
            max_pre_gain_m65=None,
        )

    dates_list: list[date] = df_pre["obs_date"].to_list()
    pct_arr = df_pre[pct_col].to_numpy().astype(np.float64) if pct_col in df_pre.columns else np.array([])
    score_arr = (
        df_pre[score_col].to_numpy().astype(np.float64) if score_col in df_pre.columns else np.array([])
    )
    g60_arr = (
        df_pre[gain60_col].to_numpy().astype(np.float64)
        if gain60_col in df_pre.columns
        else np.array([])
    )
    g65_arr = (
        df_pre[gain65_col].to_numpy().astype(np.float64)
        if gain65_col in df_pre.columns
        else np.array([])
    )

    fin_pct = pct_arr[np.isfinite(pct_arr)]
    fin_score = score_arr[np.isfinite(score_arr)]
    fin_g60 = g60_arr[np.isfinite(g60_arr)]
    fin_g65 = g65_arr[np.isfinite(g65_arr)]

    max_pct = float(np.max(fin_pct)) if fin_pct.size > 0 else None
    max_score = float(np.max(fin_score)) if fin_score.size > 0 else None
    max_g60 = float(np.max(fin_g60)) if fin_g60.size > 0 else None
    max_g65 = float(np.max(fin_g65)) if fin_g65.size > 0 else None

    captured_p90 = bool(max_pct is not None and max_pct >= float(alert_pct))
    captured_p95 = bool(max_pct is not None and max_pct >= 95.0)

    first_alert_date: str | None = None
    lead_time_days: int | None = None
    for idx_d, d_val in enumerate(dates_list):
        if idx_d < pct_arr.size and np.isfinite(pct_arr[idx_d]) and pct_arr[idx_d] >= float(alert_pct):
            first_alert_date = d_val.isoformat()
            lead_time_days = int((event_date - d_val).days)
            break

    return IndexWindowSummary(
        index_name=index_name,
        captured_p90=captured_p90,
        captured_p95=captured_p95,
        first_alert_date=first_alert_date,
        lead_time_days=lead_time_days,
        max_pre_pct=round(max_pct, 2) if max_pct is not None else None,
        max_pre_score=round(max_score, 4) if max_score is not None else None,
        max_pre_gain_m60=round(max_g60, 3) if max_g60 is not None else None,
        max_pre_gain_m65=round(max_g65, 3) if max_g65 is not None else None,
    )


def _build_signal_semaphore(
    df_pre: pl.DataFrame,
    catalog: SignalsCatalog,
) -> list[dict[str, object]]:
    """Construye semáforo por señal en ventana causal [T - X, T - 1]."""
    rows: list[dict[str, object]] = []
    dates_list: list[date] = df_pre["obs_date"].to_list() if not df_pre.is_empty() else []

    for sig in catalog.signals:
        if sig.signal_id not in df_pre.columns or df_pre.is_empty():
            rows.append(
                {
                    "signal_id": sig.signal_id,
                    "display_name": sig.display_name,
                    "block": sig.block,
                    "domain": sig.domain,
                    "role": sig.role,
                    "max_pre_val": None,
                    "peak_date": None,
                    "status": "SIN DATOS",
                }
            )
            continue

        vals = df_pre[sig.signal_id].to_numpy().astype(np.float64)
        fin = np.isfinite(vals)
        if not np.any(fin):
            rows.append(
                {
                    "signal_id": sig.signal_id,
                    "display_name": sig.display_name,
                    "block": sig.block,
                    "domain": sig.domain,
                    "role": sig.role,
                    "max_pre_val": None,
                    "peak_date": None,
                    "status": "SIN DATOS",
                }
            )
            continue

        peak_idx = int(np.nanargmax(vals))
        peak_val = float(vals[peak_idx])
        peak_date_str = dates_list[peak_idx].isoformat() if peak_idx < len(dates_list) else None

        # Regla de semáforo según escala de la señal
        if sig.units.startswith("fracción"):
            if peak_val >= 0.50:
                status = "ACTIVA"
            elif peak_val >= 0.25:
                status = "MODERADA"
            else:
                status = "NORMAL"
        elif sig.units.startswith("log10"):
            if peak_val >= 7.5:
                status = "ACTIVA"
            elif peak_val >= 6.8:
                status = "MODERADA"
            else:
                status = "NORMAL"
        else:
            if peak_val >= 2.0:
                status = "ACTIVA"
            elif peak_val >= 1.0:
                status = "MODERADA"
            else:
                status = "NORMAL"

        rows.append(
            {
                "signal_id": sig.signal_id,
                "display_name": sig.display_name,
                "block": sig.block,
                "domain": sig.domain,
                "role": sig.role,
                "max_pre_val": round(peak_val, 4),
                "peak_date": peak_date_str,
                "status": status,
            }
        )

    return rows


def _extract_domain_summary(df_pre: pl.DataFrame) -> dict[str, float | None]:
    """Extrae máximos causales por dominio en [T - X, T - 1]."""
    dom_cols = (
        "dom_geodesy_z",
        "dom_local_seis_z",
        "dom_nonlinear_z",
        "dom_exploratory_z",
        "domain_coherence",
    )
    out: dict[str, float | None] = {}
    for col in dom_cols:
        if col not in df_pre.columns or df_pre.is_empty():
            out[col] = None
            continue
        arr = df_pre[col].to_numpy().astype(np.float64)
        fin = arr[np.isfinite(arr)]
        out[col] = round(float(np.max(fin)), 4) if fin.size > 0 else None
    return out


def audit_earthquake_window(
    event_id: str,
    window_days: int = 30,
    post_days: int = 15,
    alert_pct: float = 90.0,
    use_cache: bool = True,
    settings: Settings | None = None,
    catalog: SignalsCatalog | None = None,
    df_scores: pl.DataFrame | None = None,
    df_panel: pl.DataFrame | None = None,
    df_eq: pl.DataFrame | None = None,
) -> EventAuditResult:
    """Audita estrictamente la ventana causal [T - X, T - 1] para un sismo dado."""
    cfg = settings or load_settings()
    cat = catalog or load_signals_catalog()
    scores = df_scores if df_scores is not None else load_composite_scores(cfg)
    panel = df_panel if df_panel is not None else load_unified_signals_panel(cfg, cat)
    eq_df = df_eq if df_eq is not None else load_earthquake_catalog(min_magnitude=0.0, settings=cfg)

    max_score_date: date = scores["obs_date"].max()
    cache_path = _event_cache_path(_cache_dir(cfg), event_id, window_days, post_days, alert_pct)

    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("db_max_score_date") == max_score_date.isoformat():
                return EventAuditResult.from_json_dict(cached)
        except (OSError, ValueError, KeyError) as exc:
            logger.debug("Caché inválida para %s (%s); recalculando.", event_id, exc)

    match = eq_df.filter(pl.col("event_id") == event_id)
    if match.is_empty():
        raise KeyError(f"Evento '{event_id}' no encontrado en el catálogo de sismos.")

    ev_row = match.row(0, named=True)
    ev_date: date = ev_row["event_date"]
    t_utc = ev_row["time_utc"]
    ev_time_str = t_utc.isoformat() if isinstance(t_utc, (date, datetime)) else str(t_utc)

    causal_start = ev_date - timedelta(days=int(window_days))
    causal_end = ev_date - timedelta(days=1)
    plot_end = ev_date + timedelta(days=int(post_days))

    # Unir scores compuestos + señales del catálogo sobre grilla [T - X, T + post_days]
    df_merged = scores.join(panel.drop([c for c in panel.columns if c in scores.columns and c != "obs_date"]), on="obs_date", how="left")

    # Ventana estrictamente causal [T - X, T - 1]: excluye explícitamente el día T
    df_pre = df_merged.filter(
        (pl.col("obs_date") >= causal_start)
        & (pl.col("obs_date") <= causal_end)
        & (pl.col("obs_date") < ev_date)
    ).sort("obs_date")

    df_plot = (
        df_merged.filter(
            (pl.col("obs_date") >= causal_start) & (pl.col("obs_date") <= plot_end)
        )
        .sort("obs_date")
        .with_columns(
            pl.when(pl.col("obs_date") < ev_date)
            .then(pl.lit("pre_causal"))
            .when(pl.col("obs_date") == ev_date)
            .then(pl.lit("event_day"))
            .otherwise(pl.lit("post_context"))
            .alias("phase")
        )
    )

    keep_plot_cols = [
        c
        for c in (
            "obs_date",
            "phase",
            "score_strict",
            "score_exploratory",
            "score_mixed",
            "pct_strict",
            "pct_exploratory",
            "pct_mixed",
            "dom_geodesy_z",
            "dom_local_seis_z",
            "dom_nonlinear_z",
            "dom_exploratory_z",
            "domain_coherence",
        )
        if c in df_plot.columns
    ]
    series_records: list[dict[str, object]] = []
    for rec in df_plot.select(keep_plot_cols).iter_rows(named=True):
        clean_rec: dict[str, object] = {}
        for k, v in rec.items():
            if isinstance(v, (date, datetime)):
                clean_rec[k] = v.isoformat()
            elif isinstance(v, float) and not np.isfinite(v):
                clean_rec[k] = None
            else:
                clean_rec[k] = v
        series_records.append(clean_rec)

    strict_sum = _summarize_index_window(
        df_pre,
        ev_date,
        "strict",
        "pct_strict",
        "score_strict",
        "prob_gain_strict_30d_m60",
        "prob_gain_strict_30d_m65",
        alert_pct,
    )
    exp_sum = _summarize_index_window(
        df_pre,
        ev_date,
        "exploratory",
        "pct_exploratory",
        "score_exploratory",
        "prob_gain_exploratory_30d_m60",
        "prob_gain_exploratory_30d_m65",
        alert_pct,
    )
    mix_sum = _summarize_index_window(
        df_pre,
        ev_date,
        "mixed",
        "pct_mixed",
        "score_mixed",
        "prob_gain_mixed_30d_m60",
        "prob_gain_mixed_30d_m65",
        alert_pct,
    )

    result = EventAuditResult(
        event_id=str(ev_row["event_id"]),
        place=str(ev_row.get("place") or ""),
        event_time_utc=ev_time_str,
        event_date=ev_date.isoformat(),
        latitude=float(ev_row["latitude"]),
        longitude=float(ev_row["longitude"]),
        depth_km=float(ev_row["depth_km"]),
        magnitude=float(ev_row["magnitude"]),
        depth_class=str(ev_row.get("depth_class") or "unknown"),
        is_declustered_m60=bool(ev_row.get("is_declustered_m60", False)),
        is_declustered_m65=bool(ev_row.get("is_declustered_m65", False)),
        window_days=int(window_days),
        post_days=int(post_days),
        alert_pct=float(alert_pct),
        causal_start_date=causal_start.isoformat(),
        causal_end_date=causal_end.isoformat(),
        db_max_score_date=max_score_date.isoformat(),
        strict=strict_sum,
        exploratory=exp_sum,
        mixed=mix_sum,
        domain_summary=_extract_domain_summary(df_pre),
        signal_semaphore=_build_signal_semaphore(df_pre, cat),
        series_records=series_records,
    )

    if use_cache:
        try:
            cache_path.write_text(
                json.dumps(result.to_json_dict(), ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.debug("No se pudo escribir caché en disco para %s: %s", event_id, exc)

    return result


def precompute_catalog_audits(
    min_magnitude: float = 5.5,
    window_days: int = 30,
    post_days: int = 15,
    alert_pct: float = 90.0,
    settings: Settings | None = None,
) -> pl.DataFrame:
    """Pre-calcula y guarda catalog_summary_30d.parquet para carga instantánea en Vista 3."""
    cfg = settings or load_settings()
    cat = load_signals_catalog()
    scores = load_composite_scores(cfg)
    panel = load_unified_signals_panel(cfg, cat)
    eq_df = load_earthquake_catalog(min_magnitude=min_magnitude, settings=cfg)

    rows: list[dict[str, object]] = []
    for ev_id in eq_df["event_id"].to_list():
        res = audit_earthquake_window(
            event_id=str(ev_id),
            window_days=window_days,
            post_days=post_days,
            alert_pct=alert_pct,
            use_cache=True,
            settings=cfg,
            catalog=cat,
            df_scores=scores,
            df_panel=panel,
            df_eq=eq_df,
        )
        rows.append(
            {
                "event_id": res.event_id,
                "event_date": date.fromisoformat(res.event_date),
                "place": res.place,
                "magnitude": res.magnitude,
                "depth_km": res.depth_km,
                "depth_class": res.depth_class,
                "is_declustered_m60": res.is_declustered_m60,
                "is_declustered_m65": res.is_declustered_m65,
                "captured_strict_p90": res.strict.captured_p90,
                "captured_strict_p95": res.strict.captured_p95,
                "captured_mixed_p90": res.mixed.captured_p90,
                "max_pre_pct_strict": res.strict.max_pre_pct,
                "max_pre_score_strict": res.strict.max_pre_score,
                "max_pre_pct_mixed": res.mixed.max_pre_pct,
                "lead_time_days": res.strict.lead_time_days,
                "first_alert_date": res.strict.first_alert_date,
                "dom_geodesy_max": res.domain_summary.get("dom_geodesy_z"),
                "dom_local_seis_max": res.domain_summary.get("dom_local_seis_z"),
                "dom_nonlinear_max": res.domain_summary.get("dom_nonlinear_z"),
                "domain_coherence_max": res.domain_summary.get("domain_coherence"),
            }
        )

    df_summary = pl.DataFrame(rows) if rows else pl.DataFrame()
    out_path = _cache_dir(cfg) / f"catalog_summary_{int(window_days)}d.parquet"
    df_summary.write_parquet(out_path)
    return df_summary