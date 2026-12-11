"""Tests unitarios offline para geo_monitor.backtest.targets."""

from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from geo_monitor.backtest.targets import (
    build_daily_targets,
    decluster_gardner_knopoff,
    extract_target_events,
)
from geo_monitor.config import BacktestConfig, BoundingBox


def test_decluster_gardner_knopoff_removes_aftershock_keeps_foreshock_and_distant() -> None:
    """Remueve réplicas cercanas, conserva foreshock (por defecto) y eventos lejanos."""
    df_events = pl.DataFrame(
        {
            "event_id": ["foreshock", "mainshock", "aftershock", "far_event"],
            "time_utc": [
                datetime(2014, 3, 16, 21, 16),  # 16 días antes del mainshock
                datetime(2014, 4, 1, 23, 46),   # Mainshock Mw 8.2
                datetime(2014, 4, 3, 2, 43),    # Réplica Mw 7.7 cercana (2 días después)
                datetime(2014, 4, 10, 12, 0),   # Evento lejano (~2500 km al sur)
            ],
            "latitude": [-19.98, -19.61, -19.85, -42.0],
            "longitude": [-70.70, -70.77, -70.65, -74.0],
            "magnitude": [6.7, 8.2, 7.7, 6.5],
        }
    )

    # remove_foreshocks=False: solo descarta la réplica posterior
    df_no_fs = decluster_gardner_knopoff(df_events, remove_foreshocks=False)
    flags_no_fs = dict(zip(df_no_fs["event_id"].to_list(), df_no_fs["is_mainshock"].to_list(), strict=False))
    assert flags_no_fs["foreshock"] is True
    assert flags_no_fs["mainshock"] is True
    assert flags_no_fs["aftershock"] is False
    assert flags_no_fs["far_event"] is True

    # remove_foreshocks=True: también descarta el foreshock cercano
    df_rm_fs = decluster_gardner_knopoff(df_events, remove_foreshocks=True)
    flags_rm_fs = dict(zip(df_rm_fs["event_id"].to_list(), df_rm_fs["is_mainshock"].to_list(), strict=False))
    assert flags_rm_fs["foreshock"] is False
    assert flags_rm_fs["mainshock"] is True
    assert flags_rm_fs["aftershock"] is False
    assert flags_rm_fs["far_event"] is True


def test_decluster_gardner_knopoff_empty_dataframe() -> None:
    """Un catálogo vacío debe retornar vacío con la columna is_mainshock."""
    df_empty = pl.DataFrame(
        schema={
            "time_utc": pl.Datetime,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "magnitude": pl.Float64,
        }
    )
    res = decluster_gardner_knopoff(df_empty)
    assert res.is_empty()
    assert "is_mainshock" in res.columns


def test_extract_target_events_filters_bbox_depth_mag_and_null_depth() -> None:
    """Filtra por magnitud, bbox, profundidad (permitiendo null) y aplica declustering."""
    bbox = BoundingBox(
        min_latitude=-24.0,
        max_latitude=-17.5,
        min_longitude=-72.5,
        max_longitude=-68.0,
    )
    cfg = BacktestConfig(
        target_min_magnitude=6.0,
        target_max_depth_km=60.0,
        decluster_enabled=True,
        decluster_remove_foreshocks=False,
    )

    df_eq = pl.DataFrame(
        {
            "event_id": ["ok_main", "ok_null_depth", "too_deep", "outside_bbox", "too_small", "aftershock"],
            "time_utc": [
                datetime(2020, 1, 10, 10, 0),
                datetime(2023, 6, 1, 10, 0),
                datetime(2021, 5, 1, 10, 0),
                datetime(2021, 6, 1, 10, 0),
                datetime(2021, 7, 1, 10, 0),
                datetime(2020, 1, 12, 10, 0),
            ],
            "latitude": [-20.0, -19.5, -20.1, -33.4, -20.0, -20.05],
            "longitude": [-70.5, -70.2, -69.5, -70.6, -70.5, -70.45],
            "depth_km": [25.0, None, 110.0, 20.0, 20.0, 22.0],
            "magnitude": [6.5, 6.2, 6.8, 6.5, 5.8, 6.0],
        }
    )

    targets = extract_target_events(df_eq, bbox=bbox, cfg=cfg)
    assert targets["event_id"].to_list() == ["ok_main", "ok_null_depth"]
    assert all(targets["is_mainshock"].to_list())


def test_build_daily_targets_strict_future_horizon() -> None:
    """Verifica ventana estrictamente futura (t, t + H] sin incluir el día t."""
    date_grid = pl.DataFrame(
        {"obs_date": pl.date_range(date(2020, 1, 1), date(2020, 1, 10), interval="1d", eager=True)}
    )
    df_targets = pl.DataFrame({"event_date": [date(2020, 1, 6)]})

    res = build_daily_targets(date_grid, df_targets, horizon_days=3)

    # Evento el 6-ene -> is_target_event_day == 1 solo el 6-ene (índice 5)
    assert res["is_target_event_day"].to_list() == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]

    # Horizonte H=3 días estrictamente futuro (t, t+3]:
    # Activo los días 3, 4 y 5 de enero (índices 2, 3, 4).
    # El día 2 (t+3 = 5-ene) es 0; el día 6 (mismo día del sismo) es 0.
    assert res["target_in_horizon"].to_list() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]

    # days_to_next_target: 5 días desde 1-ene, 1 día desde 5-ene, NaN desde 6-ene en adelante
    days_next = res["days_to_next_target"].to_numpy()
    assert days_next[0] == pytest.approx(5.0)
    assert days_next[4] == pytest.approx(1.0)
    assert np.all(np.isnan(days_next[5:]))


def test_build_daily_targets_no_events() -> None:
    """Sin eventos objetivo, las banderas son 0 y days_to_next_target es todo NaN."""
    date_grid = pl.DataFrame(
        {"obs_date": pl.date_range(date(2020, 1, 1), date(2020, 1, 5), interval="1d", eager=True)}
    )
    df_empty = pl.DataFrame(schema={"event_date": pl.Date})

    res = build_daily_targets(date_grid, df_empty, horizon_days=30)
    assert res["is_target_event_day"].sum() == 0
    assert res["target_in_horizon"].sum() == 0
    assert np.all(np.isnan(res["days_to_next_target"].to_numpy()))