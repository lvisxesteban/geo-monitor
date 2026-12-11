"""Cálculo analítico del Esfuerzo de Coulomb por Mareas Terrestres Sólidas (luni-solar)."""

import argparse
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import ExternalForcingConfig, load_settings
from geo_monitor.signals.external_forcing.forcing_utils import (
    causal_expanding_zscore,
    load_project_date_grid,
)

# Constantes geofísicas y astronómicas (SI)
EARTH_RADIUS_M = 6_371_000.0
GRAVITY_M_S2 = 9.80665
GM_MOON = 4.902800066e12       # m^3 / s^2
GM_SUN = 1.32712440018e20      # m^3 / s^2
AU_M = 149_597_870_700.0       # m
JD_UNIX_EPOCH = 2440587.5      # 1970-01-01 00:00:00 UTC
JD_J2000 = 2451545.0           # 2000-01-01 12:00:00 TT/UTC


def _fault_basis_enu(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna vectores unitarios (normal n, deslizamiento l) en ENU (Aki & Richards)."""
    phi = np.radians(strike_deg)
    delta = np.radians(dip_deg)
    lam = np.radians(rake_deg)

    # Vector strike (horizontal) y vector down-dip (90° a la derecha del strike)
    s_vec = np.array([np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)
    d_vec = np.array(
        [np.cos(phi) * np.cos(delta), -np.sin(phi) * np.cos(delta), -np.sin(delta)],
        dtype=np.float64,
    )

    # Normal apuntando hacia el hanging wall (arriba) y vector de slip del hanging wall
    n_vec = np.cross(d_vec, s_vec)
    n_vec /= np.linalg.norm(n_vec)

    l_vec = np.cos(lam) * s_vec - np.sin(lam) * d_vec
    l_vec /= np.linalg.norm(l_vec)
    return n_vec, l_vec


def _gmst_rad(jd: np.ndarray) -> np.ndarray:
    """Tiempo Sidéreo Medio de Greenwich (rad) a partir de Julian Date."""
    d = jd - JD_J2000
    t = d / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d
        + 0.000387933 * (t**2)
        - (t**3) / 38710000.0
    )
    return np.radians(np.mod(gmst_deg, 360.0))


def _sun_ephemeris(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ascensión recta (rad), declinación (rad) y distancia (m) geocéntricas del Sol."""
    d = jd - JD_J2000
    t = d / 36525.0

    # Longitud media y anomalía media del Sol (grados)
    l0 = np.mod(280.460 + 0.9856474 * d, 360.0)
    g = np.radians(np.mod(357.528 + 0.9856003 * d, 360.0))

    # Longitud eclíptica aparente y distancia (UA -> m)
    lam = np.radians(l0 + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    r_au = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2.0 * g)
    r_m = r_au * AU_M

    # Oblicuidad media de la eclíptica
    eps = np.radians(23.439291 - 0.0130042 * t)

    sin_lam = np.sin(lam)
    cos_lam = np.cos(lam)
    ra = np.arctan2(np.cos(eps) * sin_lam, cos_lam)
    dec = np.arcsin(np.clip(np.sin(eps) * sin_lam, -1.0, 1.0))
    return ra, dec, r_m


def _moon_ephemeris(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ascensión recta (rad), declinación (rad) y distancia (m) geocéntricas de la Luna."""
    d = jd - JD_J2000
    t = d / 36525.0

    # Elementos orbitales medios de la Luna (Astronomical Almanac / Meeus)
    l_deg = np.mod(218.316 + 13.176396 * d, 360.0)
    m_rad = np.radians(np.mod(134.963 + 13.064993 * d, 360.0))
    f_rad = np.radians(np.mod(93.272 + 13.229350 * d, 360.0))
    d_rad = np.radians(np.mod(297.850 + 12.190749 * d, 360.0))
    ms_rad = np.radians(np.mod(357.529 + 0.985600 * d, 360.0))

    # Longitud y latitud eclípticas (grados -> rad) con términos de evección y variación
    lam_deg = (
        l_deg
        + 6.289 * np.sin(m_rad)
        + 1.274 * np.sin(2.0 * d_rad - m_rad)
        + 0.658 * np.sin(2.0 * d_rad)
        + 0.214 * np.sin(2.0 * m_rad)
        - 0.186 * np.sin(ms_rad)
    )
    beta_deg = (
        5.128 * np.sin(f_rad)
        + 0.281 * np.sin(m_rad + f_rad)
        + 0.278 * np.sin(m_rad - f_rad)
        + 0.173 * np.sin(2.0 * d_rad - f_rad)
    )
    # Paralaje horizontal ecuatorial (grados) -> distancia (m)
    pi_deg = (
        0.9508
        + 0.0518 * np.cos(m_rad)
        + 0.0095 * np.cos(2.0 * d_rad - m_rad)
        + 0.0078 * np.cos(2.0 * d_rad)
        + 0.0028 * np.cos(2.0 * m_rad)
    )
    r_m = EARTH_RADIUS_M / np.sin(np.radians(pi_deg))

    lam = np.radians(lam_deg)
    beta = np.radians(beta_deg)
    eps = np.radians(23.439291 - 0.0130042 * t)

    cos_b = np.cos(beta)
    sin_b = np.sin(beta)
    sin_l = np.sin(lam)
    cos_l = np.cos(lam)
    cos_e = np.cos(eps)
    sin_e = np.sin(eps)

    ra = np.arctan2(sin_l * cos_e * cos_b - sin_b * sin_e, cos_l * cos_b)
    dec = np.arcsin(np.clip(sin_b * cos_e + cos_b * sin_e * sin_l, -1.0, 1.0))
    return ra, dec, r_m


def _body_enu_unit_vector(
    ra: np.ndarray,
    dec: np.ndarray,
    gmst: np.ndarray,
    lat_rad: float,
    lon_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vector unitario (u_E, u_N, u_U) hacia el astro en coordenadas locales ENU."""
    hour_angle = gmst + lon_rad - ra
    cos_dec = np.cos(dec)
    sin_dec = np.sin(dec)
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    cos_h = np.cos(hour_angle)
    sin_h = np.sin(hour_angle)

    u_e = -cos_dec * sin_h
    u_n = sin_dec * cos_lat - cos_dec * sin_lat * cos_h
    u_u = sin_dec * sin_lat + cos_dec * cos_lat * cos_h
    return u_e, u_n, u_u


def _body_tidal_strain_enu(
    gm_body: float,
    r_body_m: np.ndarray,
    u_e: np.ndarray,
    u_n: np.ndarray,
    u_u: np.ndarray,
    r_eval_m: float,
    h2: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Componentes horizontales del tensor de deformación de marea sólida (grado 2)."""
    amp = (gm_body * r_eval_m) / (GRAVITY_M_S2 * (r_body_m**3))
    p2 = 0.5 * (3.0 * (u_u**2) - 1.0)

    eps_ee = amp * (h2 * p2 + 3.0 * l2 * ((u_e**2) - (u_u**2)))
    eps_nn = amp * (h2 * p2 + 3.0 * l2 * ((u_n**2) - (u_u**2)))
    eps_en = amp * (3.0 * l2 * u_e * u_n)
    return eps_ee, eps_nn, eps_en


def compute_tidal_coulomb_features(
    date_grid: pl.DataFrame,
    cfg: ExternalForcingConfig,
) -> pl.DataFrame:
    """Calcula series diarias causales de esfuerzo de Coulomb por marea terrestre sólida."""
    dates_np = date_grid["obs_date"].to_numpy().astype("datetime64[D]")
    n_days = dates_np.size
    step_h = cfg.tide_step_hours
    if 24 % step_h != 0:
        raise ValueError(f"tide_step_hours ({step_h}) debe dividir exactamente a 24.")
    steps_per_day = 24 // step_h

    # Vector horario continuo [day_0 00:00, ..., day_{N-1} (24-step_h):00] en Julian Date
    day_offsets = dates_np.astype("int64").astype(np.float64)
    hour_offsets = np.arange(0, 24, step_h, dtype=np.float64) / 24.0
    jd_grid = JD_UNIX_EPOCH + (day_offsets[:, None] + hour_offsets[None, :]).ravel()

    gmst = _gmst_rad(jd_grid)
    lat_rad = float(np.radians(cfg.centroid_lat))
    lon_rad = float(np.radians(cfg.centroid_lon))
    r_eval_m = EARTH_RADIUS_M - cfg.centroid_depth_km * 1000.0

    # Contribución Lunar
    ra_m, dec_m, r_m = _moon_ephemeris(jd_grid)
    ue_m, un_m, uu_m = _body_enu_unit_vector(ra_m, dec_m, gmst, lat_rad, lon_rad)
    ee_m, nn_m, en_m = _body_tidal_strain_enu(
        GM_MOON, r_m, ue_m, un_m, uu_m, r_eval_m, cfg.love_h2, cfg.shida_l2
    )

    # Contribución Solar
    ra_s, dec_s, r_s = _sun_ephemeris(jd_grid)
    ue_s, un_s, uu_s = _body_enu_unit_vector(ra_s, dec_s, gmst, lat_rad, lon_rad)
    ee_s, nn_s, en_s = _body_tidal_strain_enu(
        GM_SUN, r_s, ue_s, un_s, uu_s, r_eval_m, cfg.love_h2, cfg.shida_l2
    )

    # Superposición elástica lineal
    eps_ee = ee_m + ee_s
    eps_nn = nn_m + nn_s
    eps_en = en_m + en_s

    # Esfuerzos en kPa (tensión plana cortical: sigma_UU = sigma_EU = sigma_NU = 0)
    mu_kpa = cfg.shear_modulus_gpa * 1.0e6
    nu = cfg.poisson_ratio
    factor = (2.0 * mu_kpa) / (1.0 - nu)

    sig_ee = factor * (eps_ee + nu * eps_nn)
    sig_nn = factor * (eps_nn + nu * eps_ee)
    sig_en = 2.0 * mu_kpa * eps_en

    # Proyección sobre el plano de falla (megathrust Norte Grande)
    n_vec, l_vec = _fault_basis_enu(
        cfg.fault_strike_deg, cfg.fault_dip_deg, cfg.fault_rake_deg
    )
    # Tracción T = sigma * n (solo componentes E y N son no nulas)
    t_e = sig_ee * n_vec[0] + sig_en * n_vec[1]
    t_n = sig_en * n_vec[0] + sig_nn * n_vec[1]

    tau_kpa = t_e * l_vec[0] + t_n * l_vec[1]
    sigma_n_kpa = t_e * n_vec[0] + t_n * n_vec[1]
    cfs_hourly_kpa = tau_kpa + cfg.friction_coeff * sigma_n_kpa

    # Tasa horaria estrictamente causal (diferencia hacia atrás; 0 en t=0)
    cfs_rate_kpa_h = np.empty_like(cfs_hourly_kpa)
    cfs_rate_kpa_h[0] = 0.0
    cfs_rate_kpa_h[1:] = np.diff(cfs_hourly_kpa) / float(step_h)

    # Agregación diaria [n_days, steps_per_day]
    cfs_daily_mat = cfs_hourly_kpa.reshape(n_days, steps_per_day)
    rate_daily_mat = cfs_rate_kpa_h.reshape(n_days, steps_per_day)

    tide_cfs_max = np.max(cfs_daily_mat, axis=1)
    tide_cfs_min = np.min(cfs_daily_mat, axis=1)
    tide_cfs_range = tide_cfs_max - tide_cfs_min
    tide_cfs_rate_max = np.maximum(0.0, np.max(rate_daily_mat, axis=1))
    tide_cfs_range_z = causal_expanding_zscore(
        tide_cfs_range, min_history=cfg.zscore_min_history_days
    )

    return pl.DataFrame(
        {
            "obs_date": date_grid["obs_date"],
            "tide_cfs_max_kpa": tide_cfs_max,
            "tide_cfs_range_kpa": tide_cfs_range,
            "tide_cfs_rate_max_kpa_h": tide_cfs_rate_max,
            "tide_cfs_range_zscore": tide_cfs_range_z,
        }
    )


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar magnitudes físicas y rango diario."""
    parser = argparse.ArgumentParser(description="Smoke test Entregable 1: Mareas Terrestres.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.external_forcing
    date_grid = load_project_date_grid(
        settings.storage.duckdb_path, cutoff_date=args.cutoff_date
    )
    df_tides = compute_tidal_coulomb_features(date_grid, cfg)

    print(
        f"Grilla diaria: {df_tides.height} días "
        f"({df_tides['obs_date'].min()} -> {df_tides['obs_date'].max()})"
    )
    for col in [c for c in df_tides.columns if c != "obs_date"]:
        arr = df_tides[col].to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / arr.size)
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        print(
            f"{col:26s} | null={null_pct:4.1f}% | "
            f"p5={p5:6.3f} p50={p50:6.3f} p95={p95:6.3f} max={valid.max():6.3f}"
        )

    print("\nMuestra diaria (últimas 5 filas):")
    print(df_tides.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()