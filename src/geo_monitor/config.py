"""Cargador y validador de configuración centralizada (config/settings.yaml)."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
        min_latitude: float
        max_latitude: float
        min_longitude: float
        max_longitude: float


class StorageConfig(BaseModel):
        raw_dir: Path
        duckdb_path: Path
        tables: dict[str, str]


class GeographyConfig(BaseModel):
        bounding_box: BoundingBox
        target_stations: list[str]


class UnrSourceConfig(BaseModel):
        tenv3_base_url: str
        steps_url: str
        data_holdings_url: str
        timeout_seconds: int = 30


class UsgsSourceConfig(BaseModel):
        fdsn_event_url: str
        min_magnitude_micro: float = 3.0
        min_magnitude_target: float = 6.0
        start_date: str = "2000-01-01"
        chunk_days: int = 180
        timeout_seconds: int = 60


class SourcesConfig(BaseModel):
        unr: UnrSourceConfig
        usgs: UsgsSourceConfig


class PreprocessingConfig(BaseModel):
        max_sigma_e_mm: float = 10.0
        max_sigma_n_mm: float = 10.0
        max_sigma_u_mm: float = 25.0
        mad_window_days: int = 91
        mad_threshold: float = 3.5
        mad_min_scale_h_mm: float = 1.5
        mad_min_scale_v_mm: float = 4.0
        mad_causal: bool = True
        annual_period_days: float = 365.25
        semiannual_period_days: float = 182.625
        min_obs_between_steps: int = 5
        min_sigma_weight_mm: float = 0.5
        ridge_alpha: float = 1e-4
        postseismic_min_magnitude: float = 7.0
        postseismic_max_distance_km: float = 350.0
        postseismic_merge_window_days: int = 15
        postseismic_tau_days: list[float] = Field(default_factory=lambda: [30.0, 365.0])
        postseismic_min_post_days: int = 15
        audit_stations: list[str] = Field(default_factory=lambda: ["IQQE", "ATJN", "JRGN"])
        reports_dir: Path = Path("data/reports/phase2")

class FeaturesConfig(BaseModel):
    pca_min_stations: int = 5
    pca_window_days: int = 730
    pca_min_history_days: int = 180
    pca_min_pair_obs: int = 30
    pca_refit_step_days: int = 30
    pca_n_components_cme: int = 1
    coherence_smooth_days: int = 7
    westward_threshold_mm: float = 1.5

    mk_window_days: int = 30
    mk_min_valid_days: int = 20
    mk_alpha_acf: float = 0.05
    mk_max_lag: int = 10
    station_vel_window_days: int = 30
    station_vel_min_days: int = 18
    westward_vel_threshold_mm_yr: float = -15.0

    pelt_enabled: bool = True
    pelt_window_days: int = 90
    pelt_min_size: int = 10
    pelt_penalty: float = 12.0
    pelt_jump: int = 2
    pelt_recent_days: int = 15

    seismic_windows_days: list[int] = Field(default_factory=lambda: [7, 15, 30])
    mc_mode: str = "fixed"
    mc_fixed: float = 3.8
    mc_maxc_window_days: int = 365
    mc_maxc_correction: float = 0.2
    mc_bin_width: float = 0.1
    seismic_baseline_min_days: int = 365
    bval_min_events: int = 50

    iquique_event_date: str = "2014-04-01"
    iquique_foreshock_date: str = "2014-03-16"
    iquique_pre_days: int = 180
    iquique_post_days: int = 30
    reports_dir: Path = Path("data/reports/phase3")

class BacktestConfig(BaseModel):
        target_min_magnitude: float = 6.0
        target_max_depth_km: float = 60.0
        decluster_enabled: bool = True
        decluster_remove_foreshocks: bool = False
        forecast_horizon_days: int = 30
        warmup_days: int = 365
        bvalue_low_threshold: float = 0.80
        bvalue_bonus_weight: float = 0.50
        physical_weights: dict[str, float] = Field(
            default_factory=lambda: {
                "geodetic_anomaly_score": 0.35,
                "frac_vel_west_e": 0.15,
                "mk_z_e_neg": 0.15,
                "eq_rate_zscore_15d": 0.20,
                "eq_log10_benioff_15d": 0.15,
            }
        )
        lr_enabled: bool = True
        lr_c: float = 0.2
        lr_refit_step_days: int = 30
        lr_min_positive_events: int = 5
        molchan_n_surrogates: int = 500
        molchan_iaaft_max_iter: int = 100
        molchan_tau_grid_size: int = 201
        random_seed: int = 42
        alert_percentile_threshold: float = 90.0
        key_events_zoom_days: int = 90
        iquique_event_date: str = "2014-04-01"
        reports_dir: Path = Path("data/reports/phase4")

class GeodesyStrainConfig(BaseModel):
    baseline_min_distance_km: float = 30.0
    baseline_max_distance_km: float = 250.0
    baseline_min_east_sep_km: float = 25.0
    baseline_max_ew_angle_deg: float = 35.0
    baseline_windows_days: list[int] = Field(default_factory=lambda: [15, 30])
    baseline_min_valid_ratio: float = 0.60
    baseline_min_active_pairs: int = 3
    baseline_ext_rate_threshold_nstrain_yr: float = 50.0
    baseline_zscore_min_history_days: int = 365

    strain_window_days: int = 30
    strain_min_valid_days: int = 18
    strain_min_triangle_angle_deg: float = 15.0
    strain_min_triangle_area_km2: float = 200.0
    strain_max_triangle_area_km2: float = 40000.0
    strain_max_edge_km: float = 300.0
    strain_min_triangles: int = 3
    strain_zscore_min_history_days: int = 365

    iquique_event_date: str = "2014-04-01"
    iquique_foreshock_date: str = "2014-03-16"
    iquique_pre_days: int = 180
    iquique_post_days: int = 30
    audit_horizon_days: int = 30
    audit_max_depth_km: float = 70.0
    audit_min_magnitudes: list[float] = Field(default_factory=lambda: [6.0, 6.5])
    audit_n_surrogates: int = 500
    audit_random_seed: int = 42
    reports_dir: Path = Path("data/reports/signals/geodesy_strain")




class SeismicStatsConfig(BaseModel):
    """Parámetros del Bloque B: Sismicidad Estadística Avanzada."""

    mc_completeness: float = Field(default=3.8, ge=1.0, le=6.0)
    shallow_max_depth_km: float = Field(default=60.0, gt=0.0, le=300.0)
    zscore_min_history_days: int = Field(default=365, ge=30)

    # Paso 1: Nearest-Neighbor (Zaliapin & Ben-Zion)
    nn_b_value: float = Field(default=1.0, gt=0.2, le=2.5)
    nn_df: float = Field(default=1.6, gt=0.5, le=3.0)
    nn_q: float = Field(default=0.5, gt=0.0, lt=1.0)
    nn_min_distance_km: float = Field(default=0.1, gt=0.0, le=5.0)
    nn_log10_eta_threshold: float = Field(default=-5.0, ge=-10.0, le=0.0)
    nn_windows_days: list[int] = Field(default_factory=lambda: [15, 30])
    nn_min_events_for_ratio: int = Field(default=3, ge=1)

    # Paso 2: Quietud Sísmica
    quiesc_sta_windows_days: list[int] = Field(default_factory=lambda: [30, 60])
    quiesc_lta_window_days: int = Field(default=730, ge=180)
    quiesc_min_lta_days: int = Field(default=365, ge=90)

    # Paso 3: Dimensión Fractal Espacial
    fractal_window_days: int = Field(default=90, ge=15)
    fractal_min_events: int = Field(default=30, ge=15)
    fractal_r_min_km: float = Field(default=10.0, gt=0.0)
    fractal_r_max_km: float = Field(default=150.0, gt=10.0)
    fractal_n_radii: int = Field(default=15, ge=5)

    # Paso 4: Regímenes Mecánicos
    regime_windows_days: list[int] = Field(default_factory=lambda: [30, 60])
    slab_min_depth_km: float = Field(default=70.0, gt=0.0)
    slab_max_depth_km: float = Field(default=150.0, gt=70.0)
    outer_rise_max_lon: float = Field(default=-70.6, ge=-80.0, le=-65.0)

class ExternalForcingConfig(BaseModel):
    """Parámetros del Bloque C: Forzamientos Externos y Modulación Mecánica."""

    raw_cache_dir: Path = Path("data/raw/external_forcing")
    reports_dir: Path = Path("data/reports/external_forcing")
    zscore_min_history_days: int = Field(default=365, ge=30)

    # Mareas terrestres sólidas
    centroid_lat: float = Field(default=-20.0, ge=-90.0, le=90.0)
    centroid_lon: float = Field(default=-70.5, ge=-180.0, le=180.0)
    centroid_depth_km: float = Field(default=25.0, ge=0.0, le=100.0)
    fault_strike_deg: float = Field(default=355.0, ge=0.0, le=360.0)
    fault_dip_deg: float = Field(default=20.0, gt=0.0, le=90.0)
    fault_rake_deg: float = Field(default=100.0, ge=-180.0, le=180.0)
    friction_coeff: float = Field(default=0.4, ge=0.0, le=1.0)
    shear_modulus_gpa: float = Field(default=30.0, gt=0.0)
    poisson_ratio: float = Field(default=0.25, gt=0.0, lt=0.5)
    love_h2: float = Field(default=0.609, gt=0.0)
    shida_l2: float = Field(default=0.085, gt=0.0)
    tide_step_hours: int = Field(default=1, ge=1, le=6)

    # IERS EOP
    iers_url: str = "https://datacenter.iers.org/data/latestVersion/finals2000A.all"
    iers_fallback_url: str = "https://maia.usno.navy.mil/ser7/finals2000A.all"
    eop_diff_windows_days: list[int] = Field(default_factory=lambda: [15, 30])

    # Carga atmosférica (Open-Meteo ERA5)
    open_meteo_url: str = "https://archive-api.open-meteo.com/v1/archive"
    atmo_diff_windows_days: list[int] = Field(default_factory=lambda: [3, 7, 15])

class LocalCatalogConfig(BaseModel):
    """Parámetros del Bloque D: Catálogo Sísmico Local y b-value continuo."""

    # Ingesta y caché
    isc_fdsn_url: str = "http://www.isc.ac.uk/fdsnws/event/1/query"
    start_date: str = "2000-01-01"
    min_magnitude_download: float = Field(default=2.0, ge=0.0)
    chunk_days: int = Field(default=180, ge=30, le=366)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    cache_dir: Path = Path("data/raw/local_catalog")

    # Deduplicación ISC vs USGS
    dedup_max_dt_seconds: float = Field(default=10.0, gt=0.0)
    dedup_max_dist_km: float = Field(default=50.0, gt=0.0)

    # Filtro de tronaduras mineras
    filter_quarry_blasts: bool = True
    blast_max_depth_km: float = Field(default=5.0, ge=0.0)
    blast_max_magnitude: float = Field(default=3.0, ge=0.0)
    blast_utc_hour_start: int = Field(default=11, ge=0, le=23)
    blast_utc_hour_end: int = Field(default=22, ge=0, le=23)

    # Completitud y b-value
    mc_override: float | None = None
    mc_maxc_correction: float = Field(default=0.2, ge=0.0)
    delta_m: float = Field(default=0.1, gt=0.0)
    bval_event_windows: list[int] = Field(default_factory=lambda: [100, 200])
    bval_time_windows_days: list[int] = Field(default_factory=lambda: [30, 60])
    bval_min_events_time_window: int = Field(default=40, ge=20)
    zscore_min_history_days: int = Field(default=365, ge=30)

    # Tasa y energía local
    rate_windows_days: list[int] = Field(default_factory=lambda: [15, 30])
    shallow_max_depth_km: float = Field(default=60.0, gt=0.0)
    slab_min_depth_km: float = Field(default=70.0, gt=0.0)
    slab_max_depth_km: float = Field(default=150.0, gt=0.0)

class SeaLevelConfig(BaseModel):
    raw_subdir: str = "sea_level"
    reports_subdir: str = "sea_level"
    uhslc_meta_url: str = "https://uhslc.soest.hawaii.edu/data/meta.geojson"
    uhslc_fast_daily_base_url: str = "https://uhslc.soest.hawaii.edu/data/csv/fast/daily"
    enso_nino12_url: str = "https://psl.noaa.gov/data/correlation/nina1.anom.data"
    timeout_seconds: float = 30.0
    start_date_floor: str = "2000-01-01"
    min_obs_days: int = 365
    ib_coeff_mm_per_hpa: float = -9.948
    ib_ref_pressure_hpa: float = 1013.25
    detrend_min_history_days: int = 365
    windows_days: list[int] = [15, 30, 60]
    min_window_coverage: float = 0.7
    zscore_min_history_days: int = 365
    reports_dir: Path = Path("data/reports/sea_level")

class AmbientNoiseConfig(BaseModel):
    fdsn_base_url: str = "https://geofon.gfz-potsdam.de"
    network: str = "CX"
    channel: str = "BHZ"
    target_sample_rate_hz: float = 20.0
    target_stations: list[str] = Field(default_factory=list)
    max_stations: int = 6
    min_years_coverage: float = 8.0
    require_iq2014_coverage: bool = True
    iq2014_epicenter_lat: float = -19.610
    iq2014_epicenter_lon: float = -70.769

    min_daily_completeness: float = 0.70
    request_timeout_s: float = 90.0
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    pilot_start_date: str = "2013-01-01"
    pilot_end_date: str = "2015-12-31"

    dvv_freqmin_hz: float = 0.10
    dvv_freqmax_hz: float = 0.90
    dvv_clip_sigma: float = 3.0
    dvv_max_lag_s: float = 60.0
    dvv_coda_min_s: float = 10.0
    dvv_coda_max_s: float = 40.0
    dvv_stretch_max_pct: float = 1.5
    dvv_stretch_steps: int = 121
    dvv_moving_stack_days: int = 15
    dvv_ref_window_days: int = 365
    dvv_ref_min_days: int = 180
    dvv_min_cc_valid: float = 0.40
    dvv_use_autocorr: bool = True
    dvv_use_crosscorr: bool = True

    nvt_night_start_utc_hour: int = 3
    nvt_night_end_utc_hour: int = 9
    nvt_freqmin_hz: float = 2.0
    nvt_freqmax_hz: float = 8.0
    nvt_ref_freqmin_hz: float = 0.1
    nvt_ref_freqmax_hz: float = 0.5
    nvt_coherent_z_thresh: float = 1.5

    seasonal_min_days: int = 365
    zscore_min_days: int = 180




class SignalsConfig(BaseModel):
    geodesy_strain: GeodesyStrainConfig = Field(default_factory=GeodesyStrainConfig)
    seismic_stats: SeismicStatsConfig = Field(default_factory=SeismicStatsConfig)
    external_forcing: ExternalForcingConfig = Field(default_factory=ExternalForcingConfig)
    local_catalog: LocalCatalogConfig = Field(default_factory=LocalCatalogConfig)
    sea_level: SeaLevelConfig = SeaLevelConfig()
    ambient_noise: AmbientNoiseConfig = Field(default_factory=AmbientNoiseConfig)


class CompositeConfig(BaseModel):
    """Parámetros del Motor de Cruce Multiparamétrico e Índice Estricto v2."""

    warmup_days: int = Field(default=365, ge=60)
    winsor_lower: float = Field(default=-4.0, lt=0.0)
    winsor_upper: float = Field(default=6.0, gt=0.0)
    min_strict_domains: int = Field(default=2, ge=1, le=3)
    min_strict_signals: int = Field(default=3, ge=1)
    min_exploratory_signals: int = Field(default=2, ge=1)
    coherence_sigma_threshold: float = Field(default=1.0, gt=0.0)

    strict_domain_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "geodesy": 0.40,
            "local_seis": 0.35,
            "nonlinear": 0.25,
        }
    )
    mixed_strict_weight: float = Field(default=0.75, gt=0.0)
    mixed_exploratory_weight: float = Field(default=0.25, ge=0.0)

    target_max_depth_km: float = Field(default=60.0, gt=0.0)
    target_min_magnitudes: list[float] = Field(default_factory=lambda: [6.0, 6.5])
    calibration_horizons_days: list[int] = Field(
        default_factory=lambda: [7, 15, 30, 45, 60]
    )
    default_horizon_days: int = Field(default=30, ge=1)
    alert_pct_thresholds: list[float] = Field(
        default_factory=lambda: [80.0, 85.0, 90.0, 95.0]
    )
    default_alert_pct: float = Field(default=90.0, ge=50.0, lt=100.0)
    min_resolved_days_for_gain: int = Field(default=365, ge=60)

    molchan_n_surrogates: int = Field(default=500, ge=50)
    molchan_iaaft_max_iter: int = Field(default=100, ge=10)
    molchan_tau_grid_size: int = Field(default=201, ge=51)
    random_seed: int = 42
    iquique_event_date: str = "2014-04-01"
    iquique_foreshock_date: str = "2014-03-16"
    iquique_pre_days: int = Field(default=180, ge=30)
    iquique_post_days: int = Field(default=30, ge=0)
    reports_dir: Path = Path("data/reports/composite")

class Settings(BaseModel):
        project: dict[str, Any]
        storage: StorageConfig
        geography: GeographyConfig
        sources: SourcesConfig
        analysis_defaults: dict[str, Any] = Field(default_factory=dict)
        preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
        features: FeaturesConfig = Field(default_factory=FeaturesConfig)
        backtest: BacktestConfig = Field(default_factory=BacktestConfig)
        signals: SignalsConfig = Field(default_factory=SignalsConfig)
        composite: CompositeConfig = Field(default_factory=CompositeConfig)
        reports_dir: Path = Path("data/reports")


def load_settings(config_path: Path | None = None) -> Settings:
        """Carga y valida settings.yaml resolviendo rutas relativas a la raíz del proyecto."""
        root = Path(__file__).resolve().parents[2]
        path = config_path or (root / "config" / "settings.yaml")
        with path.open("r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)

                cfg = Settings.model_validate(raw_cfg)
                cfg.preprocessing.reports_dir = (root / cfg.preprocessing.reports_dir).resolve()
                cfg.features.reports_dir = (root / cfg.features.reports_dir).resolve()
                cfg.storage.raw_dir = (root / cfg.storage.raw_dir).resolve()
                cfg.storage.duckdb_path = (root / cfg.storage.duckdb_path).resolve()
                cfg.backtest.reports_dir = (root / cfg.backtest.reports_dir).resolve()
                cfg.signals.geodesy_strain.reports_dir = (root / cfg.signals.geodesy_strain.reports_dir).resolve()
                cfg.reports_dir = (root / cfg.reports_dir).resolve()
                cfg.composite.reports_dir = (root / cfg.composite.reports_dir).resolve()
                cfg.project.get("name", "Monitor Geodésico Norte Grande")
                
                return cfg