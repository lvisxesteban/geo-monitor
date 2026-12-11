
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from geo_monitor import config as config_module
from geo_monitor.config import load_settings


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    """Simula la estructura src/geo_monitor del proyecto."""
    fake_module = tmp_path / "src" / "geo_monitor" / "config.py"
    fake_module.parent.mkdir(parents=True)

    monkeypatch.setattr(
        config_module,
        "__file__",
        str(fake_module),
    )

    return tmp_path


@pytest.fixture
def settings_file():
    """Obtiene el settings.yaml real del proyecto."""
    return (
        Path(__file__).resolve().parents[2]
        / "config"
        / "settings.yaml"
    )


def test_load_real_settings(settings_file):
    """Comprueba que el YAML real se carga correctamente."""
    assert settings_file.exists()

    cfg = load_settings(settings_file)

    assert cfg is not None
    assert cfg.project["name"] == (
        "Monitor Probabilístico de Anomalías Geodésicas y Sísmicas"
    )


def test_storage_configuration(settings_file):
    """Comprueba la configuración de almacenamiento."""
    cfg = load_settings(settings_file)

    assert cfg.storage.raw_dir.is_absolute()
    assert cfg.storage.duckdb_path.is_absolute()

    assert cfg.storage.tables["gnss_raw"] == "gnss_raw"
    assert cfg.storage.tables["earthquakes"] == "earthquakes"


def test_geography_configuration(settings_file):
    """Comprueba límites geográficos y estaciones."""
    cfg = load_settings(settings_file)

    bbox = cfg.geography.bounding_box

    assert bbox.min_latitude == -26.0
    assert bbox.max_latitude == -17.5
    assert bbox.min_longitude == -71.5
    assert bbox.max_longitude == -67.0

    assert "IQQE" in cfg.geography.target_stations
    assert len(cfg.geography.target_stations) == 15


def test_analysis_configuration(settings_file):
    """Comprueba parámetros principales de análisis."""
    cfg = load_settings(settings_file)

    assert cfg.preprocessing.mad_window_days == 91
    assert cfg.preprocessing.mad_threshold == 3.5
    assert cfg.preprocessing.mad_causal is True

    assert cfg.features.pca_min_stations == 5
    assert cfg.features.pca_window_days == 730
    assert cfg.features.pelt_enabled is True


def test_backtest_configuration(settings_file):
    """Comprueba configuración del backtesting."""
    cfg = load_settings(settings_file)

    assert cfg.backtest.forecast_horizon_days == 30
    assert cfg.backtest.warmup_days == 365
    assert cfg.backtest.decluster_enabled is True

    assert cfg.backtest.physical_weights[
        "geodetic_anomaly_score"
    ] == 0.35


def test_signals_configuration(settings_file):
    """Comprueba configuración de señales."""
    cfg = load_settings(settings_file)

    assert cfg.signals.seismic_stats.mc_completeness == 3.8

    assert cfg.signals.external_forcing.centroid_lat == -20.0

    assert cfg.signals.local_catalog.filter_quarry_blasts is True

    assert cfg.signals.ambient_noise.network == "CX"


def test_composite_configuration(settings_file):
    """Comprueba configuración del modelo compuesto."""
    cfg = load_settings(settings_file)

    assert cfg.composite.warmup_days == 365
    assert cfg.composite.default_horizon_days == 30
    assert cfg.composite.default_alert_pct == 90.0

    weights = cfg.composite.strict_domain_weights

    assert sum(weights.values()) == pytest.approx(1.0)


def test_relative_paths_are_resolved(project_root, tmp_path):
    """Comprueba que las rutas relativas se resuelven desde la raíz."""
    config_path = tmp_path / "settings.yaml"

    raw_config = {
        "project": {"name": "Test", "region": "Test", "timezone": "UTC"},
        "storage": {
            "raw_dir": "data/raw",
            "duckdb_path": "data/db/test.duckdb",
            "tables": {"gnss_raw": "gnss_raw"},
        },
        "geography": {
            "bounding_box": {
                "min_latitude": -26,
                "max_latitude": -17.5,
                "min_longitude": -71.5,
                "max_longitude": -67,
            },
            "target_stations": ["IQQE"],
        },
        "sources": {
            "unr": {
                "tenv3_base_url": "https://example.com",
                "steps_url": "https://example.com/steps",
                "data_holdings_url": "https://example.com/holdings",
            },
            "usgs": {
                "fdsn_event_url": "https://example.com/events",
            },
        },
    }

    config_path.write_text(
        yaml.safe_dump(raw_config),
        encoding="utf-8",
    )

    cfg = load_settings(config_path)

    assert cfg.storage.raw_dir == project_root / "data/raw"
    assert cfg.storage.duckdb_path == (
        project_root / "data/db/test.duckdb"
    )


def test_missing_required_fields_raise_validation_error(tmp_path):
    """Comprueba que faltantes obligatorios generan un error."""
    config_path = tmp_path / "invalid.yaml"

    config_path.write_text(
        yaml.safe_dump({"project": {"name": "Test"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(config_path)


def test_invalid_bounding_box_type_raises_error(tmp_path):
    """Comprueba que Pydantic rechaza tipos incorrectos."""
    config_path = tmp_path / "invalid.yaml"

    raw_config = {
        "project": {"name": "Test"},
        "storage": {
            "raw_dir": "data/raw",
            "duckdb_path": "data/db/test.duckdb",
            "tables": {},
        },
        "geography": {
            "bounding_box": {
                "min_latitude": "no-es-un-numero",
                "max_latitude": -17.5,
                "min_longitude": -71.5,
                "max_longitude": -67,
            },
            "target_stations": [],
        },
        "sources": {
            "unr": {
                "tenv3_base_url": "https://example.com",
                "steps_url": "https://example.com/steps",
                "data_holdings_url": "https://example.com/holdings",
            },
            "usgs": {
                "fdsn_event_url": "https://example.com/events",
            },
        },
    }

    config_path.write_text(
        yaml.safe_dump(raw_config),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(config_path)
