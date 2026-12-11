"""Aplicación principal multipágina de Streamlit — Monitor Norte Grande (Fase 5)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from geo_monitor.config import load_settings


def _render_last_update_badge(duckdb_path: Path) -> None:
    status_path = Path(duckdb_path).resolve().parents[2] / "data" / "logs" / "last_update_status.json"
    if not status_path.exists():
        st.caption("🔄 Actualización: sin registro aún")
        return

    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        st.caption("⚠️ Actualización: estado ilegible")
        return

    status = str(data.get("overall_status", "N/D")).upper()
    icon = {"OK": "🟢", "WARN": "🟠", "FAIL": "🔴"}.get(status, "⚪")

    finished_raw = str(data.get("finished_at_utc") or "")
    try:
        finished_fmt = datetime.fromisoformat(finished_raw).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        finished_fmt = finished_raw[:16] or "N/D"

    snap = data.get("snapshot_after") or {}
    comp_d = snap.get("composite_max_date") or "N/D"
    eq_d = snap.get("eq_max_date") or "N/D"
    dur = data.get("total_duration_s")
    dur_txt = f" · {float(dur):.1f}s" if isinstance(dur, (int, float)) else ""

    st.divider()
    st.caption(f"{icon} **Última actualización:** `{status}`{dur_txt}")
    st.caption(f"🕒 `{finished_fmt}`")
    st.caption(f"📅 Compuesto: `{comp_d}` | Sismos: `{eq_d}`")

def main() -> None:
    cfg = load_settings()
    project_name = str(cfg.project.get("name", "Monitor Geodésico Norte Grande"))
    env_name = str(cfg.project.get("environment", "local"))

    st.set_page_config(
        page_title=f"{project_name} — Fase 5",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = [
        st.Page(
            "pages/1_resumen.py",
            title="1. Resumen & Alerta (Hoy a X días)",
            icon="🚨",
            default=True,
        ),
        st.Page(
            "pages/2_explorador.py",
            title="2. Explorador de Señales",
            icon="🔬",
        ),
        st.Page(
            "pages/3_auditoria_sismos.py",
            title="3. Auditoría de Sismos",
            icon="🎯",
        ),
        st.Page(
            "pages/4_fichas_senales.py",
            title="4. Fichas de Señales & Molchan",
            icon="📚",
            url_path="fichas_senales",
        ),
        st.Page(
            "pages/5_calendario_semaforo.py",
            title="5. Calendario & Semáforo Diario",
            icon="🗓️",
        ),
    ]

    nav = st.navigation(pages)
    with st.sidebar:
        st.caption(f"Entorno: `{env_name}` | BD: `read_only`")
        st.caption("Causalidad estricta: scores/percentiles en `<= t - 1`")
        _render_last_update_badge(cfg.storage.duckdb_path)

    nav.run()


if __name__ == "__main__":
    main()