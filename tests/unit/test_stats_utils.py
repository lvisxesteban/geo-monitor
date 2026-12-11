"""Tests unitarios offline para geo_monitor.signals.seismic_stats.stats_utils."""

from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from geo_monitor.signals.seismic_stats.stats_utils import (
    EARTH_RADIUS_KM,
    build_daily_date_grid,
    causal_expanding_zscore,
    latlon_to_unit_xyz,
    prepare_complete_catalog,
    spherical_distances_from_xyz,
)


def test_causal_expanding_zscore_no_leakage() -> None:
    """Inyectar un pico extremo en el futuro no debe alterar ningún día anterior."""
    base = np.array([1.0, 2.0, 1.5, 2.5, 1.8, 2.2, 1.9, 2.1, 2.0, 2.3], dtype=np.float64)
    perturbed = base.copy()
    perturbed[-1] = 1e6  # Pico extremo en el último día

    z_base = causal_expanding_zscore(base, min_history=4)
    z_pert = causal_expanding_zscore(perturbed, min_history=4)

    # Primeros min_history días deben ser NaN
    assert np.all(np.isnan(z_base[:4]))
    # Del día 4 al penúltimo deben ser idénticos bit a bit
    assert np.allclose(z_base[:-1], z_pert[:-1], equal_nan=True)
    # Solo el último día refleja el pico
    assert z_pert[-1] > 100.0


def test_causal_expanding_zscore_handles_nans_and_constant_series() -> None:
    """Debe tolerar NaNs intermedios y series constantes sin dividir por cero."""
    arr_with_nan = np.array([1.0, 2.0, np.nan, 3.0, 2.0, 4.0], dtype=np.float64)
    z = causal_expanding_zscore(arr_with_nan, min_history=3)
    assert np.isnan(z[2])
    assert np.isfinite(z[-1])

    const_arr = np.full(10, 5.0, dtype=np.float64)
    z_const = causal_expanding_zscore(const_arr, min_history=3)
    assert np.all(np.isnan(z_const))


def test_spherical_distances_exact_and_norte_grande() -> None:
    """Verifica vectores unitarios, distancia cero, cuarto de meridiano y Arica-Iquique."""
    lats = np.array([0.0, 0.0, -18.4783, -20.2307], dtype=np.float64)
    lons = np.array([0.0, 90.0, -70.3126, -70.1357], dtype=np.float64)
    xyz = latlon_to_unit_xyz(lats, lons)

    # Todos los vectores deben tener norma 1
    assert np.allclose(np.linalg.norm(xyz, axis=1), 1.0)

    # Distancia a sí mismo = 0 y (0,0) -> (0,90) = pi/2 * R
    d_from_origin = spherical_distances_from_xyz(xyz[:2], xyz[0])
    assert d_from_origin[0] == pytest.approx(0.0, abs=1e-9)
    assert d_from_origin[1] == pytest.approx(0.5 * np.pi * EARTH_RADIUS_KM, rel=1e-6)

    # Arica -> Iquique (~196 km)
    d_arica_iquique = spherical_distances_from_xyz(xyz[2:3], xyz[3])[0]
    assert 190.0 < d_arica_iquique < 205.0


def test_prepare_complete_catalog_filters_mc_nulls_and_cutoff() -> None:
    """Filtra por Mc, descarta nulos, ordena por tiempo y respeta cutoff_date."""
    df_raw = pl.DataFrame(
        {
            "time_utc": [
                datetime(2020, 1, 5, 12, 0),
                datetime(2020, 1, 1, 8, 0),
                datetime(2020, 1, 2, 10, 0),
                datetime(2020, 1, 3, 15, 0),
            ],
            "latitude": [-20.0, -19.5, None, -20.2],
            "longitude": [-70.1, -70.2, -70.0, -70.3],
            "magnitude": [4.5, 3.5, 4.2, 4.0],
        }
    )

    df_clean = prepare_complete_catalog(
        df_raw,
        mc=3.8,
        cutoff_date=date(2020, 1, 4),
    )

    # Solo sobrevive el evento del 2020-01-03 (M=4.0 >= 3.8, sin nulos, <= cutoff)
    assert df_clean.height == 1
    assert df_clean["obs_date"][0] == date(2020, 1, 3)

    # Si no queda ningún evento, debe lanzar ValueError
    with pytest.raises(ValueError, match="Catálogo vacío"):
        prepare_complete_catalog(df_raw, mc=6.0)


def test_build_daily_date_grid_continuous_and_cutoff() -> None:
    """Genera grilla diaria sin huecos y recorta si cutoff_date < max_date."""
    df_cat = pl.DataFrame(
        {"obs_date": [date(2020, 1, 1), date(2020, 1, 5)]}
    )

    grid_full = build_daily_date_grid(df_cat)
    assert grid_full.height == 5

    grid_cut = build_daily_date_grid(df_cat, cutoff_date=date(2020, 1, 3))
    assert grid_cut.height == 3
    assert grid_cut["obs_date"][-1] == date(2020, 1, 3)