"""Descubre estaciones UNR con larga historia dentro del bounding box de settings.yaml."""

from datetime import datetime

import polars as pl

from geo_monitor.config import load_settings


def main() -> None:
    cfg = load_settings()
    bbox = cfg.geography.bounding_box
    holdings_path = cfg.storage.raw_dir / "DataHoldings.txt"

    rows = []
    for line in holdings_path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 11:
            continue
        lat = float(parts[1])
        lon = float(parts[2])
        if lon > 180.0:
            lon -= 360.0

        if not (bbox.min_latitude <= lat <= bbox.max_latitude and bbox.min_longitude <= lon <= bbox.max_longitude):
            continue

        start = datetime.strptime(parts[7], "%Y-%m-%d").date()
        end = datetime.strptime(parts[8], "%Y-%m-%d").date()
        n_obs = int(parts[10])  # Número aproximado de soluciones/días en UNR
        span_days = (end - start).days + 1
        density = round(100.0 * n_obs / max(span_days, 1), 1)

        rows.append(
            {
                "station_id": parts[0].upper(),
                "lat": round(lat, 3),
                "lon": round(lon, 3),
                "start_date": start,
                "end_date": end,
                "n_obs": n_obs,
                "density_pct": density,
                "covers_2014": start.year <= 2013 and end.year >= 2015,
            }
        )

    df = (
        pl.DataFrame(rows)
        .filter(pl.col("n_obs") >= 1500)  # Al menos ~4 años de datos reales
        .sort(["covers_2014", "n_obs"], descending=[True, True])
    )

    pl.Config.set_tbl_rows(40)
    print(f"Estaciones candidatas encontradas en el Norte Grande: {df.height}")
    print(df)


if __name__ == "__main__":
    main()