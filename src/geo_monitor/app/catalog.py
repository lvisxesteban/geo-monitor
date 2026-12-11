#"""Cargador y validador Pydantic del catálogo enciclopédico de señales."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import polars as pl
import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

SignalRole = Literal["strict", "exploratory", "context", "discarded"]
SignalDomain = Literal["geodesy", "local_seis", "nonlinear", "exploratory", "context"]

class HumanGuide(BaseModel):
    """Guía en lenguaje simple para cualquier usuario."""

    what_is_it: str = ""
    why_in_system: str = ""
    earthquake_link: str = ""
    normal_values: str = ""
    alert_values: str = ""


class SignalMetadata(BaseModel):
    """Ficha técnica completa de una señal geofísica o sísmica."""

    signal_id: str
    display_name: str
    block: str
    domain: SignalDomain
    table_name: str
    column_name: str
    invert_polarity: bool = False
    units: str = ""
    role: SignalRole
    what_it_measures: str
    why_it_is_here: str
    cleaning_applied: str
    system_verdict: str
    human_guide: HumanGuide | None = None

    molchan_m60_ass: float | None = None
    molchan_m60_p: float | None = None
    molchan_m65_ass: float | None = None
    molchan_m65_p: float | None = None


class SignalsCatalog(BaseModel):
    """Contenedor validado del catálogo completo de señales."""

    version: str = "2.0"
    description: str = ""
    signals: list[SignalMetadata] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> SignalsCatalog:
        seen: set[str] = set()
        for sig in self.signals:
            if sig.signal_id in seen:
                raise ValueError(f"signal_id duplicado en catálogo: '{sig.signal_id}'")
            seen.add(sig.signal_id)
        return self

    def by_id(self) -> dict[str, SignalMetadata]:
        return {s.signal_id: s for s in self.signals}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _enrich_molchan_from_reports(catalog: SignalsCatalog, reports_dir: Path) -> SignalsCatalog:
    """Complementa métricas de Molchan desde CSVs vivos en data/reports/ si existen."""
    if not reports_dir.exists():
        return catalog

    # Buscar CSVs de Molchan generados por auditorías de bloques
    molchan_map: dict[tuple[str, float], tuple[float, float]] = {}
    for csv_path in reports_dir.rglob("*molchan*.csv"):
        try:
            df = pl.read_csv(csv_path, ignore_errors=True)
        except (OSError, pl.exceptions.PolarsError) as exc:
            logger.debug("Omitiendo reporte Molchan no legible (%s): %s", csv_path.name, exc)
            continue

        cols = set(df.columns)
        sig_col = next((c for c in ("signal", "model_name", "feature") if c in cols), None)
        mag_col = next((c for c in ("min_mag", "target_min_mag") if c in cols), None)
        ass_col = next((c for c in ("ass", "area_skill_score") if c in cols), None)
        p_col = next((c for c in ("p_value", "p_value_colored") if c in cols), None)
        if not (sig_col and mag_col and ass_col and p_col):
            continue

        # Si existe columna de horizonte, priorizar H=30d
        if "horizon_d" in cols:
            df = df.filter(pl.col("horizon_d") == 30)
        elif "horizon_days" in cols:
            df = df.filter(pl.col("horizon_days") == 30)

        for row in df.iter_rows(named=True):
            s_name = row.get(sig_col)
            m_val = row.get(mag_col)
            ass_val = row.get(ass_col)
            p_val = row.get(p_col)
            if s_name is None or m_val is None or ass_val is None or p_val is None:
                continue
            try:
                key = (str(s_name), round(float(m_val), 1))
                ass_f = float(ass_val)
                p_f = float(p_val)
                #if ass_f == ass_f and p_f == p_f:  # filtrar NaN
                #    molchan_map[key] = (ass_f, p_f)
                if math.isfinite(ass_f) and math.isfinite(p_f):
                    molchan_map[key] = (ass_f, p_f)
            except (TypeError, ValueError):
                continue

    if not molchan_map:
        return catalog

    

    updated: list[SignalMetadata] = []
    for sig in catalog.signals:
        updates: dict[str, float] = {}
        for lookup_name in (sig.signal_id, sig.column_name):
            if (lookup_name, 6.0) in molchan_map and sig.molchan_m60_ass is None:
                ass_60, p_60 = molchan_map[(lookup_name, 6.0)]
                updates["molchan_m60_ass"] = round(ass_60, 4)
                updates["molchan_m60_p"] = round(p_60, 4)
            if (lookup_name, 6.5) in molchan_map and sig.molchan_m65_ass is None:
                ass_65, p_65 = molchan_map[(lookup_name, 6.5)]
                updates["molchan_m65_ass"] = round(ass_65, 4)
                updates["molchan_m65_p"] = round(p_65, 4)
        updated.append(sig.model_copy(update=updates) if updates else sig)

    return catalog.model_copy(update={"signals": updated})


@lru_cache(maxsize=4)
def load_signals_catalog(
    catalog_path: Path | None = None,
    enrich_from_reports: bool = True,
) -> SignalsCatalog:
    """Carga y valida config/signals_catalog.yaml con caché en memoria."""
    root = _project_root()
    path = catalog_path or (root / "config" / "signals_catalog.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Catálogo de señales no encontrado en: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    catalog = SignalsCatalog.model_validate(raw)
    if enrich_from_reports:
        catalog = _enrich_molchan_from_reports(catalog, root / "data" / "reports")
    return catalog


def get_signal_meta(
    signal_id: str,
    catalog: SignalsCatalog | None = None,
) -> SignalMetadata:
    """Devuelve la ficha técnica de una señal por su signal_id."""
    cat = catalog or load_signals_catalog()
    mapping = cat.by_id()
    if signal_id not in mapping:
        raise KeyError(f"Señal '{signal_id}' no registrada en signals_catalog.yaml.")
    return mapping[signal_id]


def list_signals_by_block(
    block: str | None = None,
    catalog: SignalsCatalog | None = None,
) -> dict[str, list[SignalMetadata]] | list[SignalMetadata]:
    """Agrupa señales por bloque o retorna la lista de un bloque específico."""
    cat = catalog or load_signals_catalog()
    grouped: dict[str, list[SignalMetadata]] = {}
    for sig in cat.signals:
        grouped.setdefault(sig.block, []).append(sig)
    if block is not None:
        return grouped.get(block, [])
    return grouped


def list_signals_by_role(
    role: SignalRole | None = None,
    catalog: SignalsCatalog | None = None,
) -> dict[str, list[SignalMetadata]] | list[SignalMetadata]:
    """Agrupa señales por rol ('strict', 'exploratory', 'context', 'discarded') o filtra uno."""
    cat = catalog or load_signals_catalog()
    grouped: dict[str, list[SignalMetadata]] = {}
    for sig in cat.signals:
        grouped.setdefault(sig.role, []).append(sig)
    if role is not None:
        return grouped.get(role, [])
    return grouped