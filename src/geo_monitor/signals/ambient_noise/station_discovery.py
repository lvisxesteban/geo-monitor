"""Descubrimiento y selección de estaciones IPOC (CX, canal BHZ) en GFZ GEOFON FDSN."""

from __future__ import annotations

import argparse
import logging
import math
from datetime import date, datetime
from pathlib import Path

import httpx
import polars as pl

from geo_monitor.config import Settings, load_settings

logger = logging.getLogger(__name__)

# Estimaciones empíricas realistas para BHZ @ 20 Hz (Steim-2 MiniSEED en tránsito vs caché comprimido)
EST_MSEED_MB_PER_STA_DAY = 2.0
EST_CACHE_KB_PER_DAY_TOTAL = 24.0
EST_HTTP_SEC_PER_STA_DAY = 0.45


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def _parse_fdsn_date(raw: str, default_today: date) -> date:
    cleaned = raw.strip()
    if not cleaned:
        return default_today
    # Soporta YYYY-MM-DDTHH:MM:SS(.ffffff)(Z)
    day_part = cleaned.split("T", maxsplit=1)[0]
    parsed = datetime.strptime(day_part, "%Y-%m-%d").date()
    return min(parsed, default_today)


def _union_interval_days(intervals: list[tuple[date, date]]) -> int:
    """Calcula días totales cubiertos por la unión de intervalos [start, end] sin doble conteo."""
    if not intervals:
        return 0
    ordered = sorted(intervals, key=lambda x: x[0])
    merged: list[tuple[date, date]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return sum((e - s).days + 1 for s, e in merged)


def fetch_geofon_bhz_text(settings: Settings, cache_path: Path, force_refresh: bool = False) -> str:
    """Consulta el servicio FDSN Station (format=text, level=channel) de GFZ GEOFON."""
    if cache_path.exists() and not force_refresh:
        logger.info("Usando inventario FDSN en caché: %s", cache_path)
        return cache_path.read_text(encoding="utf-8")

    an_cfg = settings.signals.ambient_noise
    bbox = settings.geography.bounding_box
    url = f"{an_cfg.fdsn_base_url.rstrip('/')}/fdsnws/station/1/query"
    params = {
        "network": an_cfg.network,
        "channel": an_cfg.channel,
        "level": "channel",
        "format": "text",
        "minlatitude": f"{bbox.min_latitude:.4f}",
        "maxlatitude": f"{bbox.max_latitude:.4f}",
        "minlongitude": f"{bbox.min_longitude:.4f}",
        "maxlongitude": f"{bbox.max_longitude:.4f}",
    }

    logger.info(
        "Consultando GFZ GEOFON FDSN Station (%s, net=%s, cha=%s)...",
        url,
        an_cfg.network,
        an_cfg.channel,
    )
    with httpx.Client(timeout=an_cfg.request_timeout_s, follow_redirects=True) as client:
        resp = client.get(url, params=params)
        if resp.status_code == 204:
            raise RuntimeError("GFZ GEOFON respondió 204 No Content para el bounding_box y canal dados.")
        resp.raise_for_status()
        text = resp.text

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    logger.info("Inventario FDSN guardado en %s", cache_path)
    return text


def parse_station_inventory(raw_text: str, settings: Settings) -> pl.DataFrame:
    """Agrupa épocas por estación y calcula continuidad, cobertura de Iquique 2014 y distancia."""
    an_cfg = settings.signals.ambient_noise
    today = date.today()

    # Estructura por estación
    grouped: dict[str, dict[str, object]] = {}

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split("|")
        if len(parts) < 17:
            continue

        net = parts[0].strip().upper()
        sta = parts[1].strip().upper()
        loc = parts[2].strip() or "--"
        cha = parts[3].strip().upper()
        lat = float(parts[4])
        lon = float(parts[5])
        elev = float(parts[6])
        sr = float(parts[14]) if parts[14].strip() else 0.0
        start_d = _parse_fdsn_date(parts[15], today)
        end_d = _parse_fdsn_date(parts[16], today)
        if end_d < start_d:
            continue

        entry = grouped.setdefault(
            sta,
            {
                "network": net,
                "station": sta,
                "channel": cha,
                "lat": lat,
                "lon": lon,
                "elev_m": elev,
                "sample_rates": set(),
                "locations": set(),
                "intervals": [],
                "is_open": False,
            },
        )
        entry["sample_rates"].add(round(sr, 2))  # type: ignore[union-attr]
        entry["locations"].add(loc)  # type: ignore[union-attr]
        entry["intervals"].append((start_d, end_d))  # type: ignore[union-attr]
        if not parts[16].strip() or end_d >= today:
            entry["is_open"] = True

    if not grouped:
        return pl.DataFrame()

    rows: list[dict[str, object]] = []
    iq_start = date(2013, 1, 1)
    iq_end = date(2015, 6, 1)

    for sta, info in grouped.items():
        intervals: list[tuple[date, date]] = info["intervals"]  # type: ignore[assignment]
        min_start = min(s for s, _ in intervals)
        max_end = max(e for _, e in intervals)
        active_days = _union_interval_days(intervals)
        span_days = (max_end - min_start).days + 1
        coverage_pct = round(100.0 * active_days / max(span_days, 1), 2)
        years_active = round(active_days / 365.25, 2)

        # Verifica si alguna unión de intervalos cubre el periodo crítico de Iquique 2014
        iq_overlap = _union_interval_days(
            [(max(s, iq_start), min(e, iq_end)) for s, e in intervals if e >= iq_start and s <= iq_end]
        )
        iq_req_days = (iq_end - iq_start).days + 1
        covers_iq2014 = (iq_overlap / iq_req_days) >= 0.90

        dist_km = round(
            _haversine_km(
                float(info["lat"]),  # type: ignore[arg-type]
                float(info["lon"]),  # type: ignore[arg-type]
                an_cfg.iq2014_epicenter_lat,
                an_cfg.iq2014_epicenter_lon,
            ),
            1,
        )
        srs = sorted(info["sample_rates"])  # type: ignore[arg-type]
        locs = sorted(info["locations"])  # type: ignore[arg-type]

        rows.append(
            {
                "network": str(info["network"]),
                "station": sta,
                "channel": str(info["channel"]),
                "lat": round(float(info["lat"]), 4),  # type: ignore[arg-type]
                "lon": round(float(info["lon"]), 4),  # type: ignore[arg-type]
                "elev_m": round(float(info["elev_m"]), 1),  # type: ignore[arg-type]
                "sample_rate_hz": max(srs) if srs else 0.0,
                "locations": ",".join(locs),
                "n_epochs": len(intervals),
                "start_date": min_start,
                "end_date": max_end,
                "is_open": bool(info["is_open"]),
                "active_days": active_days,
                "years_active": years_active,
                "epoch_coverage_pct": coverage_pct,
                "covers_iq2014": covers_iq2014,
                "dist_iq2014_km": dist_km,
            }
        )

    return pl.DataFrame(rows).sort(
        ["covers_iq2014", "years_active", "dist_iq2014_km"],
        descending=[True, True, False],
    )


def select_key_stations(inventory_df: pl.DataFrame, settings: Settings, top_k: int | None = None) -> pl.DataFrame:
    """Selecciona un subconjunto compacto (5–6 estaciones) balanceando continuidad, cercanía a 2014 y dispersión N-S."""
    if inventory_df.is_empty():
        return inventory_df

    an_cfg = settings.signals.ambient_noise
    k = top_k if top_k is not None else an_cfg.max_stations

    # Si el usuario fijó estaciones explícitas en settings.yaml, se respetan directamente
    if an_cfg.target_stations:
        wanted = [s.upper() for s in an_cfg.target_stations]
        return inventory_df.filter(pl.col("station").is_in(wanted)).sort("lat", descending=True)

    candidates = inventory_df.filter(
        (pl.col("sample_rate_hz") >= an_cfg.target_sample_rate_hz - 0.5)
        & (pl.col("sample_rate_hz") <= an_cfg.target_sample_rate_hz + 0.5)
        & (pl.col("years_active") >= an_cfg.min_years_coverage)
    )
    if an_cfg.require_iq2014_coverage:
        candidates = candidates.filter(pl.col("covers_iq2014"))

    if candidates.height <= k:
        return candidates.sort("lat", descending=True)

    # Selección greedy espacial + calidad:
    # 1) Partimos por la estación con mayor puntaje base (continuidad + cercanía al segmento Iquique-Pisagua).
    # 2) Cada estación siguiente maximiza calidad + separación mínima respecto a las ya elegidas
    #    para cubrir bien Arica–Pisagua–Iquique–Tocopilla sin redundancia colocalizada.
    records = candidates.to_dicts()
    max_years = max(r["years_active"] for r in records)

    def base_score(r: dict[str, object]) -> float:
        yr_norm = float(r["years_active"]) / max(max_years, 1.0)
        cov_norm = float(r["epoch_coverage_pct"]) / 100.0
        # Favorece estaciones dentro de ~250 km del epicentro de Iquique 2014 sin excluir Arica/Tocopilla
        dist_score = math.exp(-((float(r["dist_iq2014_km"]) / 280.0) ** 2))
        open_bonus = 0.15 if bool(r["is_open"]) else 0.0
        return 0.45 * yr_norm + 0.25 * cov_norm + 0.30 * dist_score + open_bonus

    selected: list[dict[str, object]] = []
    remaining = sorted(records, key=base_score, reverse=True)
    selected.append(remaining.pop(0))

    while remaining and len(selected) < k:
        best_idx = 0
        best_val = -1e9
        for idx, cand in enumerate(remaining):
            min_sep_km = min(
                _haversine_km(
                    float(cand["lat"]),  # type: ignore[arg-type]
                    float(cand["lon"]),  # type: ignore[arg-type]
                    float(s["lat"]),  # type: ignore[arg-type]
                    float(s["lon"]),  # type: ignore[arg-type]
                )
                for s in selected
            )
            # Satura la bonificación de separación en 120 km para no mandar todo a los bordes extremos
            sep_score = min(min_sep_km, 120.0) / 120.0
            val = 0.65 * base_score(cand) + 0.35 * sep_score
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(remaining.pop(best_idx))

    return pl.DataFrame(selected).sort("lat", descending=True)


def estimate_volume(
    selected_df: pl.DataFrame,
    pilot_start: date,
    pilot_end: date,
) -> dict[str, float | int]:
    """Estima días-estación, tráfico en tránsito (sin guardar crudo), disco de caché y tiempo."""
    n_sta = selected_df.height
    n_pairs = n_sta * (n_sta - 1) // 2
    pilot_days = max((pilot_end - pilot_start).days + 1, 1)

    pilot_sta_days = 0
    full_sta_days = 0
    for row in selected_df.iter_rows(named=True):
        s_d: date = row["start_date"]
        e_d: date = row["end_date"]
        full_sta_days += int(row["active_days"])
        ov_s = max(s_d, pilot_start)
        ov_e = min(e_d, pilot_end)
        if ov_e >= ov_s:
            pilot_sta_days += (ov_e - ov_s).days + 1

    min_start: date = selected_df["start_date"].min()  # type: ignore[assignment]
    max_end: date = selected_df["end_date"].max()  # type: ignore[assignment]
    full_calendar_days = (max_end - min_start).days + 1

    return {
        "n_stations": n_sta,
        "n_pairs": n_pairs,
        "pilot_calendar_days": pilot_days,
        "pilot_station_days": pilot_sta_days,
        "pilot_stream_gb": round((pilot_sta_days * EST_MSEED_MB_PER_STA_DAY) / 1024.0, 2),
        "pilot_disk_mb": round((pilot_days * EST_CACHE_KB_PER_DAY_TOTAL) / 1024.0, 1),
        "pilot_est_minutes": round((pilot_sta_days * EST_HTTP_SEC_PER_STA_DAY) / 60.0, 1),
        "full_calendar_days": full_calendar_days,
        "full_station_days": full_sta_days,
        "full_stream_gb": round((full_sta_days * EST_MSEED_MB_PER_STA_DAY) / 1024.0, 2),
        "full_disk_mb": round((full_calendar_days * EST_CACHE_KB_PER_DAY_TOTAL) / 1024.0, 1),
        "full_est_hours": round((full_sta_days * EST_HTTP_SEC_PER_STA_DAY) / 3600.0, 2),
    }


def discover_stations(
    settings: Settings | None = None,
    force_refresh: bool = False,
    top_k: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ejecuta el descubrimiento completo y persiste inventario + selección en data/raw/ambient_noise/."""
    cfg = settings or load_settings()
    raw_dir = cfg.storage.raw_dir / "ambient_noise"
    raw_dir.mkdir(parents=True, exist_ok=True)

    raw_text = fetch_geofon_bhz_text(
        cfg,
        cache_path=raw_dir / "geofon_cx_bhz_raw.txt",
        force_refresh=force_refresh,
    )
    inv_df = parse_station_inventory(raw_text, cfg)
    if inv_df.is_empty():
        raise RuntimeError("No se encontraron estaciones CX con canal BHZ en el bounding_box.")

    sel_df = select_key_stations(inv_df, cfg, top_k=top_k)

    inv_df.write_csv(raw_dir / "cx_bhz_inventory.csv")
    sel_df.write_csv(raw_dir / "cx_bhz_selected.csv")
    return inv_df, sel_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Descubre estaciones IPOC (CX, BHZ) en GFZ GEOFON.")
    parser.add_argument("--force-refresh", action="store_true", help="Re-consulta GFZ GEOFON ignorando caché.")
    parser.add_argument("--top-k", type=int, default=None, help="Número de estaciones clave a seleccionar.")
    args = parser.parse_args()

    cfg = load_settings()
    an_cfg = cfg.signals.ambient_noise
    inv_df, sel_df = discover_stations(cfg, force_refresh=args.force_refresh, top_k=args.top_k)

    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(15)
    pl.Config.set_tbl_width_chars(140)

    print(f"\n=== INVENTARIO COMPLETO GFZ GEOFON (net={an_cfg.network}, cha={an_cfg.channel}) ===")
    print(f"Total estaciones encontradas en bounding_box: {inv_df.height}")
    print(
        inv_df.select(
            "station",
            "lat",
            "lon",
            "sample_rate_hz",
            "start_date",
            "end_date",
            "years_active",
            "epoch_coverage_pct",
            "covers_iq2014",
            "dist_iq2014_km",
            "is_open",
        )
    )

    print(f"\n=== SUBCONJUNTO CLAVE SELECCIONADO ({sel_df.height} ESTACIONES, NORTE -> SUR) ===")
    print(
        sel_df.select(
            "station",
            "lat",
            "lon",
            "locations",
            "start_date",
            "end_date",
            "years_active",
            "epoch_coverage_pct",
            "dist_iq2014_km",
        )
    )

    pilot_start = date.fromisoformat(an_cfg.pilot_start_date)
    pilot_end = date.fromisoformat(an_cfg.pilot_end_date)
    est = estimate_volume(sel_df, pilot_start, pilot_end)

    print("\n=== ESTIMACIÓN DE VOLUMEN Y TIEMPO (SIN GUARDAR MINISEED CRUDO EN DISCO) ===")
    print(
        f"Red seleccionada: {est['n_stations']} estaciones | "
        f"{est['n_stations']} auto-correlaciones ZZ + {est['n_pairs']} pares cruzados ZZ"
    )
    print(
        f"Piloto ({pilot_start} -> {pilot_end}, {est['pilot_calendar_days']} días): "
        f"{est['pilot_station_days']:,} días-estación | "
        f"~{est['pilot_stream_gb']} GB en tránsito (descartados) | "
        f"~{est['pilot_disk_mb']} MB en disco (caché CCF/PSD) | "
        f"~{est['pilot_est_minutes']} min estimados"
    )
    print(
        f"Historial completo ({est['full_calendar_days']:,} días): "
        f"{est['full_station_days']:,} días-estación | "
        f"~{est['full_stream_gb']} GB en tránsito (descartados) | "
        f"~{est['full_disk_mb']} MB en disco (caché CCF/PSD) | "
        f"~{est['full_est_hours']} h estimadas (reanudable con checkpointing)"
    )


if __name__ == "__main__":
    main()