"""Pipeline idempotente de ingesta GNSS desde Nevada Geodetic Laboratory (UNR)."""

import logging
import re
from datetime import datetime
from pathlib import Path

import duckdb
import httpx
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from geo_monitor.config import Settings, load_settings
from geo_monitor.ingestion.db import init_database

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
)
def _fetch_text(client: httpx.Client, url: str) -> str:
    resp = client.get(url)
    resp.raise_for_status()
    return resp.text


def _infer_network(station_id: str) -> str:
    if station_id.startswith("PB") or station_id in {"ATJN", "PSGA"}:
        return "IPOC"
    return "CSN/IGS"


def ingest_stations_meta(client: httpx.Client, cfg: Settings) -> list[str]:
    """Valida estaciones objetivo contra DataHoldings.txt y actualiza stations_meta."""
    logger.info("Descargando catálogo maestro UNR (DataHoldings.txt)...")
    text = _fetch_text(client, cfg.sources.unr.data_holdings_url)
    raw_file = cfg.storage.raw_dir / "DataHoldings.txt"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_text(text, encoding="utf-8")

    targets = set(cfg.geography.target_stations)
    rows: list[dict] = []

    for line in text.splitlines()[1:]:  # Omitir encabezado
        parts = line.split()
        if len(parts) < 10:
            continue
        sta = parts[0].upper()
        if sta not in targets:
            continue
        # UNR reporta longitudes en [0, 360] o [-180, 180]; normalizamos a [-180, 180]
        lon = float(parts[2])
        if lon > 180.0:
            lon -= 360.0
        rows.append(
            {
                "station_id": sta,
                "latitude": float(parts[1]),
                "longitude": lon,
                "altitude_m": float(parts[3]),
                "network": _infer_network(sta),
                "first_obs_date": datetime.strptime(parts[7], "%Y-%m-%d").date(),
                "last_obs_date": datetime.strptime(parts[8], "%Y-%m-%d").date(),
            }
        )

    if not rows:
        logger.warning("Ninguna estación objetivo fue encontrada en DataHoldings.txt.")
        return []

    df_meta = pl.DataFrame(rows)
    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        con.register("df_meta", df_meta)
        con.execute("""
            INSERT OR REPLACE INTO stations_meta
                (station_id, latitude, longitude, altitude_m, network, first_obs_date, last_obs_date)
            SELECT
                station_id, latitude, longitude, altitude_m, network, first_obs_date, last_obs_date
            FROM df_meta
        """)

    found = sorted(df_meta["station_id"].to_list())
    missing = sorted(targets - set(found))
    logger.info("Estaciones validadas en UNR: %d/%d", len(found), len(targets))
    if missing:
        logger.warning("Estaciones no encontradas en catálogo UNR: %s", missing)
    return found


def parse_tenv3(file_path: Path) -> pl.DataFrame:
    """Parsea un archivo .tenv3 de UNR con espacios variables usando Polars."""
    lines = file_path.read_text(encoding="utf-8").splitlines()
    normalized = "\n".join(re.sub(r"\s+", " ", ln.strip()) for ln in lines if ln.strip())

    df = pl.read_csv(
        normalized.encode("utf-8"),
        separator=" ",
        has_header=True,
        infer_schema_length=1000,
    )
    # Limpia guiones bajos iniciales de relleno (ej. ____n0(m) -> n0(m))
    df = df.rename({col: col.lstrip("_") for col in df.columns})

    return df.select(
        pl.col("site").str.to_uppercase().alias("station_id"),
        pl.col("YYMMMDD").str.to_date("%y%b%d").alias("obs_date"),
        pl.col("yyyy.yyyy").cast(pl.Float64).alias("decimal_year"),
        (pl.col("e0(m)").cast(pl.Float64) + pl.col("east(m)").cast(pl.Float64)).alias("east_m"),
        (pl.col("n0(m)").cast(pl.Float64) + pl.col("north(m)").cast(pl.Float64)).alias("north_m"),
        (pl.col("u0(m)").cast(pl.Float64) + pl.col("up(m)").cast(pl.Float64)).alias("up_m"),
        pl.col("sig_e(m)").cast(pl.Float64).alias("sigma_e_m"),
        pl.col("sig_n(m)").cast(pl.Float64).alias("sigma_n_m"),
        pl.col("sig_u(m)").cast(pl.Float64).alias("sigma_u_m"),
    ).unique(subset=["station_id", "obs_date"], keep="last")


def ingest_tenv3_stations(client: httpx.Client, cfg: Settings, stations: list[str]) -> None:
    """Descarga y carga en DuckDB los archivos .tenv3 de las estaciones validadas."""
    tenv_dir = cfg.storage.raw_dir / "tenv3"
    tenv_dir.mkdir(parents=True, exist_ok=True)
    base_url = cfg.sources.unr.tenv3_base_url.rstrip("/")

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        for sta in stations:
            url = f"{base_url}/{sta}.tenv3"
            try:
                text = _fetch_text(client, url)
                local_path = tenv_dir / f"{sta}.tenv3"
                local_path.write_text(text, encoding="utf-8")

                df = parse_tenv3(local_path)
                con.register("df_sta", df)
                con.execute("""
                    INSERT OR REPLACE INTO gnss_raw
                        (station_id, obs_date, decimal_year, east_m, north_m, up_m,
                         sigma_e_m, sigma_n_m, sigma_u_m)
                    SELECT
                        station_id, obs_date, decimal_year, east_m, north_m, up_m,
                        sigma_e_m, sigma_n_m, sigma_u_m
                    FROM df_sta
                """)
                logger.info("[OK] %s: %d registros diarios cargados.", sta, df.height)
            except httpx.HTTPStatusError as exc:
                logger.error("[HTTP %d] No se pudo descargar %s (%s)", exc.response.status_code, sta, url)
            except Exception as exc:
                logger.exception("[ERROR] Fallo procesando %s: %s", sta, exc)


def ingest_steps(client: httpx.Client, cfg: Settings, stations: list[str]) -> None:
    """Descarga steps.txt de UNR, filtra estaciones objetivo y carga en gnss_steps."""
    logger.info("Descargando archivo maestro de saltos (steps.txt)...")
    text = _fetch_text(client, cfg.sources.unr.steps_url)
    raw_file = cfg.storage.raw_dir / "steps.txt"
    raw_file.write_text(text, encoding="utf-8")

    valid_set = set(stations)
    records: list[dict] = []

    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        sta = parts[0].upper()
        if sta not in valid_set:
            continue

        step_date = datetime.strptime(parts[1], "%y%b%d").date()
        code_type = parts[2]

        if code_type == "1":
            records.append(
                {
                    "station_id": sta,
                    "step_date": step_date,
                    "step_type": "equipment",
                    "event_code": " ".join(parts[3:]),
                    "magnitude": None,
                    "distance_km": None,
                }
            )
        elif code_type == "2" and len(parts) >= 7:
            records.append(
                {
                    "station_id": sta,
                    "step_date": step_date,
                    "step_type": "earthquake",
                    "event_code": parts[6],
                    "magnitude": float(parts[5]),
                    "distance_km": float(parts[4]),
                }
            )

    if not records:
        logger.warning("No se encontraron registros de steps para las estaciones objetivo.")
        return

    df_steps = pl.DataFrame(records).unique(
        subset=["station_id", "step_date", "step_type", "event_code"]
    )
    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        con.register("df_steps", df_steps)
        con.execute("""
            INSERT OR REPLACE INTO gnss_steps
                (station_id, step_date, step_type, event_code, magnitude, distance_km)
            SELECT
                station_id, step_date, step_type, event_code, magnitude, distance_km
            FROM df_steps
        """)
    logger.info("[OK] steps.txt: %d saltos cargados en gnss_steps.", df_steps.height)


def run_unr_pipeline() -> None:
    cfg = load_settings()
    init_database(cfg.storage.duckdb_path)

    with httpx.Client(timeout=cfg.sources.unr.timeout_seconds, follow_redirects=True) as client:
        valid_stations = ingest_stations_meta(client, cfg)
        if valid_stations:
            ingest_tenv3_stations(client, cfg, valid_stations)
            ingest_steps(client, cfg, valid_stations)


if __name__ == "__main__":
    run_unr_pipeline()