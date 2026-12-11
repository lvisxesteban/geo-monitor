"""Vista 4: Enciclopedia de Señales, Validación Molchan y Estado de Red GNSS."""

from __future__ import annotations

import math

import polars as pl
import streamlit as st

from geo_monitor.app.catalog import get_signal_meta
from geo_monitor.app.data_layer import compute_signal_live_stats
from geo_monitor.app.signals_helpers import (
    ROLE_BADGES,
    build_molchan_comparison_figure,
    build_signal_distribution_figure,
    build_signal_live_series_figure,
    cached_composite_molchan,
    cached_molchan_v2_vs_v1,
    cached_signals_summary_table,
    cached_stations_gnss,
    compute_empirical_molchan_curve,
)
from geo_monitor.app.ui_helpers import (
    cached_catalog,
    cached_composite_scores,
    cached_signals_panel,
    fmt_num,
)


def _fmt_molchan_metric(ass: float | None, pval: float | None) -> tuple[str, str]:
    """Formatea ASS y p-value con indicador visual de significancia (p < 0.05)."""
    ass_txt = fmt_num(ass, "+.4f")
    if pval is None or not math.isfinite(float(pval)):
        return ass_txt, "p-value: N/D"
    p_f = float(pval)
    sig_icon = "✅ p < 0.05" if p_f < 0.05 else "⚪ No sig."
    return ass_txt, f"p={p_f:.4f} ({sig_icon})"


def _render_tab_encyclopedia() -> None:
    catalog = cached_catalog()
    df_panel = cached_signals_panel()
    df_summary = cached_signals_summary_table()

    if df_summary.is_empty():
        st.warning("No se encontraron señales en el catálogo.")
        return

    # KPIs superiores de conteo por rol
    role_counts = {
        r: int(df_summary.filter(pl.col("role") == r).height)
        for r in ("strict", "exploratory", "context", "discarded")
    }
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🛡️ Estricto", role_counts["strict"])
    k2.metric("🧪 Exploratorio", role_counts["exploratory"])
    k3.metric("🧭 Contexto", role_counts["context"])
    k4.metric("🚫 Descartadas", role_counts["discarded"])

    # Filtros del directorio
    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        sel_roles = st.multiselect(
            "Filtrar por Rol",
            options=["strict", "exploratory", "context", "discarded"],
            default=["strict", "exploratory", "context", "discarded"],
            format_func=lambda r: ROLE_BADGES.get(r, r),
        )
    with f2:
        all_blocks = sorted(df_summary["block"].unique().to_list())
        sel_blocks = st.multiselect("Filtrar por Bloque", options=all_blocks, default=all_blocks)
    with f3:
        search_txt = st.text_input(
            "Buscar señal (nombre o signal_id)",
            placeholder="Ej: strain, fractal, tide, bvalue...",
        )

    df_filt = df_summary
    if sel_roles:
        df_filt = df_filt.filter(pl.col("role").is_in(sel_roles))
    if sel_blocks:
        df_filt = df_filt.filter(pl.col("block").is_in(sel_blocks))
    q = search_txt.strip().lower()
    if q:
        df_filt = df_filt.filter(
            pl.col("signal_id").str.to_lowercase().str.contains(q, literal=True)
            | pl.col("display_name").str.to_lowercase().str.contains(q, literal=True)
        )

    if df_filt.is_empty():
        st.info("Ninguna señal coincide con los filtros actuales.")
        return

    st.subheader(f"Directorio de Señales ({df_filt.height} de {df_summary.height})")
    st.caption("Haz clic en la casilla izquierda de cualquier fila para abrir su ficha abajo.")
    display_cols = [
        "role_badge",
        "block",
        "display_name",
        "signal_id",
        "n_valid",
        "null_pct",
        "latest_value",
        "molchan_m60_ass",
        "molchan_m60_p",
        "molchan_m65_ass",
        "molchan_m65_p",
    ]
    df_table = df_filt.select([c for c in display_cols if c in df_filt.columns]).rename(
        {
            "role_badge": "Rol",
            "block": "Bloque",
            "display_name": "Señal",
            "n_valid": "Días válidos",
            "null_pct": "% nulos",
            "latest_value": "Último valor",
            "molchan_m60_ass": "ASS (M6.0)",
            "molchan_m60_p": "p (M6.0)",
            "molchan_m65_ass": "ASS (M6.5)",
            "molchan_m65_p": "p (M6.5)",
        }
    )

    selection = st.dataframe(
        df_table,
        use_container_width=True,
        hide_index=True,
        height=270,
        on_select="rerun",
        selection_mode="single-row",
        key="signals_directory_table",
    )

    qp_signal = st.query_params.get("signal_id")
    if isinstance(qp_signal, list):
        qp_signal = qp_signal[0] if qp_signal else None
    if qp_signal and qp_signal in df_filt["signal_id"].to_list():
        st.session_state["v4_signal_selectbox"] = qp_signal

    # Sincronización limpia: clic en tabla actualiza directamente la key del selectbox
    filt_ids = df_filt["signal_id"].to_list()
    selected_rows = (
        selection["selection"]["rows"]
        if selection and selection.get("selection") and selection["selection"].get("rows")
        else []
    )
    table_sid: str | None = None
    if selected_rows:
        row_idx = int(selected_rows[0])
        if 0 <= row_idx < len(filt_ids):
            table_sid = filt_ids[row_idx]

    if table_sid is not None and table_sid != st.session_state.get("v4_last_table_sid"):
        st.session_state["v4_last_table_sid"] = table_sid
        st.session_state["v4_signal_selectbox"] = table_sid
    elif table_sid is None:
        st.session_state["v4_last_table_sid"] = None

    if st.session_state.get("v4_signal_selectbox") not in filt_ids:
        st.session_state["v4_signal_selectbox"] = filt_ids[0]

    labels_by_id = {
        r["signal_id"]: f"{r['role_badge']} | [{r['block']}] {r['display_name']} ({r['signal_id']})"
        for r in df_filt.iter_rows(named=True)
    }
    selected_sid = st.selectbox(
        "Ficha técnica seleccionada (clic en la tabla o elige aquí)",
        options=filt_ids,
        format_func=lambda sid: labels_by_id.get(sid, sid),
        key="v4_signal_selectbox",
    )

    meta = get_signal_meta(selected_sid, catalog=catalog)
    stats = (
        compute_signal_live_stats(df_panel, selected_sid, catalog=catalog)
        if selected_sid in df_panel.columns
        else {"n_valid": 0, "null_pct": 100.0}
    )

    st.divider()

    # Cabecera de la Ficha Técnica
    st.markdown(f"### {ROLE_BADGES.get(meta.role, meta.role)} — {meta.display_name}")
    polarity_note = (
        "⚠️ **Polaridad invertida (`invert_polarity=True`)**: un descenso físico se transforma en z-score positivo."
        if meta.invert_polarity
        else "Polaridad directa (`invert_polarity=False`)"
    )
    st.caption(
        f"ID: `{meta.signal_id}` | Bloque: `{meta.block}` | Dominio: `{meta.domain}` | "
        f"DuckDB: `{meta.table_name}.{meta.column_name}` | Unidades: `{meta.units}` | {polarity_note}"
    )

    # --- BLOQUE 1: GUÍA HUMANA (En palabras simples) ---
    hg = getattr(meta, "human_guide", None)
    if hg is not None:
        with st.container(border=True):
            st.markdown("#### 🗣️ En palabras simples (Guía rápida)")
            hc1, hc2 = st.columns([1.3, 1.0])
            with hc1:
                st.markdown(f"**¿Qué es y qué mide?** {hg.what_is_it}")
                st.markdown(f"**¿Qué tiene que ver con los sismos?** {hg.earthquake_link}")
                st.markdown(f"**¿Por qué está en el sistema?** {hg.why_in_system}")
            with hc2:
                st.success(f"**🟢 Valores normales:** {hg.normal_values}")
                st.warning(f"**🟠 Valores de atención / alerta:** {hg.alert_values}")

    # --- BLOQUE 2: FICHA TÉCNICA / CIENTÍFICA ---
    st.markdown("#### 🔬 Ficha Técnica & Rigor Científico")
    r1c1, r1c2 = st.columns(2)
    with r1c1, st.container(border=True):
        st.markdown("**1. ¿Qué mide físicamente?**")
        st.write(meta.what_it_measures)
    with r1c2, st.container(border=True):
        st.markdown("**2. ¿Por qué está aquí y qué se busca?**")
        st.write(meta.why_it_is_here)

    r2c1, r2c2 = st.columns(2)
    with r2c1, st.container(border=True):
        st.markdown("**3. Limpieza y control de sesgos aplicados**")
        st.write(meta.cleaning_applied)
    with r2c2, st.container(border=True):
        st.markdown("**4. Veredicto y resultado entregado al sistema**")
        st.write(meta.system_verdict)

    # Fila de métricas vivas + Molchan
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            label="Cobertura histórica",
            value=f"{int(stats.get('n_valid') or 0):,} días",
            delta=f"{fmt_num(stats.get('null_pct'), '.1f', '% nulos')}",
            delta_color="off",
        )
    with m2:
        st.metric(
            label=f"Último valor ({stats.get('latest_date') or 'N/D'})",
            value=fmt_num(stats.get("latest_value"), ".3f"),
            delta=f"Z: {fmt_num(stats.get('latest_zscore'), '+.2f')} | Δ7d: {fmt_num(stats.get('trend_7d'), '+.2f')}",
            delta_color="off",
        )
    with m3:
        ass60, p60_lbl = _fmt_molchan_metric(meta.molchan_m60_ass, meta.molchan_m60_p)
        st.metric(label="Molchan Mw >= 6.0 (ASS)", value=ass60, delta=p60_lbl, delta_color="off")
    with m4:
        ass65, p65_lbl = _fmt_molchan_metric(meta.molchan_m65_ass, meta.molchan_m65_p)
        st.metric(label="Molchan Mw >= 6.5 (ASS)", value=ass65, delta=p65_lbl, delta_color="off")

    # Visualización viva de la señal
    st.markdown("#### Visualización viva de la señal")
    vc1, vc2, vc3 = st.columns([1.2, 1.0, 1.4])
    with vc1:
        preset = st.selectbox(
            "Ventana temporal",
            options=["Último año", "Últimos 3 años", "Iquique 2014", "Todo el historial"],
            index=1,
            key="v4_live_preset",
        )
    with vc2:
        clip_tails = st.checkbox(
            "Recortar colas extremas [-4, +6]",
            value=False,
            key="v4_clip_tails",
        )
    with vc3:
        right_panel_mode = st.radio(
            "Panel derecho",
            options=["Distribución histórica vs. Hoy", "Curva Molchan empírica (Mw >= 6.5)"],
            horizontal=True,
            key="v4_right_mode",
        )

    g_left, g_right = st.columns([1.25, 1.0])
    with g_left:
        fig_series = build_signal_live_series_figure(
            df_panel=df_panel,
            meta=meta,
            stats=stats,
            preset=preset,
            clip_tails=clip_tails,
        )
        st.plotly_chart(fig_series, use_container_width=True)

    with g_right:
        if right_panel_mode == "Distribución histórica vs. Hoy":
            fig_dist = build_signal_distribution_figure(df_panel=df_panel, meta=meta, stats=stats)
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            if selected_sid in df_panel.columns:
                df_ord = df_panel.select(["obs_date", selected_sid]).sort("obs_date")
                curve = compute_empirical_molchan_curve(
                    obs_dates=tuple(df_ord["obs_date"].to_list()),
                    scores=tuple(df_ord[selected_sid].to_list()),
                    min_mag=6.5,
                    horizon_days=30,
                )
                label_c = (
                    f"{meta.signal_id} (ASS emp: {fmt_num(curve['ass'], '+.3f')} | "
                    f"N={curve['n_events']} ev)"
                )
                fig_m = build_molchan_comparison_figure(
                    {label_c: curve},
                    title="Molchan Empírico Individual (Mw >= 6.5, H=30d, sin surrogates)",
                )
                st.plotly_chart(fig_m, use_container_width=True)
            else:
                st.info("Esta señal no está presente en el panel unificado.")

    # Guía rápida de lectura de los gráficos de la señal
    with st.expander("💡 ¿Cómo leer estos gráficos? (Explicación simple)", expanded=False):
        st.markdown(
            """
- **Gráfico izquierdo (Serie viva):** muestra cómo ha subido y bajado esta señal día a día. El **punto rojo** es el último dato disponible. Si la línea cruza hacia arriba las líneas punteadas **`p90`** o **`p95`**, significa que ese día estuvo dentro del 10% o 5% más alto de toda su historia.
- **Gráfico derecho — "Distribución histórica vs. Hoy" (las barras azules):** imagina que juntamos todos los días de los últimos 20 años y los apilamos según su valor. Donde la montaña azul es más alta están los **días normales y repetidos**. Las colas bajitas de los extremos son los **días raros**.
  - Busca la **línea roja vertical (`Hoy`)**: si cae en medio de la montaña azul, hoy es un día completamente normal. Si cae **a la derecha de `p90` o `p95`**, hoy es un día inusual comparado con la historia.
- **Gráfico derecho — "Curva Molchan":** prueba si esta señal sola habría avisado terremotos pasados mejor que lanzar una moneda. Si la línea roja cae **por debajo de la línea punteada gris** (hacia la esquina inferior izquierda), significa que la señal acierta mejor que el azar. Si va pegada o por encima de la línea punteada, por sí sola no sirve para anticipar.
            """
        )


def _render_tab_molchan_global() -> None:
    st.subheader("Validación Científica Global — Índices Compuestos v2 vs. v1 (Molchan + IAAFT)")
    st.caption(
        "Resultados oficiales pre-calculados con 500 surrogates IAAFT (ruido coloreado) sobre "
        "sismos someros <= 60 km declustered con horizonte H = 30 días."
    )

    # Traducción humana arriba, visible o en tarjeta limpia para quien entra sin base estadística
    with st.container(border=True):
        st.markdown("#### 🗣️ Traducción rápida: ¿Qué debo mirar aquí para saber si el sistema sirve?")
        c_h1, c_h2 = st.columns(2)
        with c_h1:
            st.markdown(
                """
**En el gráfico (Diagrama de Molchan):**
- La **línea gris punteada** es **el azar puro** (como tirar una moneda o prender la alerta al achunte).
- **¿Las líneas de colores deben ir ARRIBA o ABAJO de la punteada?** 👉 **SIEMPRE POR DEBAJO.**
- Mientras más **abajo y hacia la izquierda** se hunda la curva de color, **mejor es el sistema**: significa que logró atrapar más terremotos manteniendo la alerta encendida menos días al año.
- Si una línea va pegada o por encima de la punteada, ese índice no aporta nada mejor que la suerte.
                """
            )
        with c_h2:
            st.markdown(
                """
**En la tabla de resultados:**
- **`ASS` (Nota de habilidad):** mide qué tan debajo de la línea del azar quedó la curva. Mientras más alto, mejor.
- **`p-value` (Prueba anti-suerte):** es la probabilidad de que el resultado haya sido pura coincidencia. Buscamos **`p < 0.05`** (menos de 5% de chance de que sea suerte).
- **`Hit Rate (p90)`:** de los terremotos grandes que ocurrieron, qué porcentaje tenía la alerta encendida en los 30 días previos.
- **`Prob. Gain (p90)`:** cuántas veces **más probable** es un sismo cuando la alerta está prendida vs. un día normal (ej. `3.0x` = el triple de riesgo).
- **`FA / año`:** cuántas veces al año se prende la alerta y **no** ocurre un terremoto (falsas alarmas).
                """
            )

    target_mag = st.radio(
        "Magnitud objetivo",
        options=[6.5, 6.0],
        horizontal=True,
        format_func=lambda m: f"Mw >= {m:.1f} (someros <= 60 km, declustered, H=30d)",
        key="v4_molchan_mag",
    )

    df_comp = cached_molchan_v2_vs_v1()
    df_db_molchan = cached_composite_molchan()

    # Filtrar tabla comparativa por magnitud
    mag_col = next((c for c in ("target_min_mag", "min_mag") if c in df_comp.columns), None)
    df_mag = (
        df_comp.filter((pl.col(mag_col).cast(pl.Float64) - float(target_mag)).abs() < 1e-3)
        if mag_col is not None
        else df_comp
    )

    st.markdown("**Tabla comparativa oficial (v2 `strict` / `mixed` / `exploratory` vs. v1 `score_physical`)**")
    if df_mag.is_empty():
        st.info("No se encontraron registros oficiales de Molchan para esta magnitud.")
    else:
        st.dataframe(df_mag, use_container_width=True, hide_index=True)

    # Curvas empíricas comparadas para strict, mixed y exploratory
    df_scores = cached_composite_scores()
    if not df_scores.is_empty():
        df_ord = df_scores.sort("obs_date")
        obs_tuple = tuple(df_ord["obs_date"].to_list())

        official_map: dict[str, tuple[float | None, float | None]] = {}
        if not df_db_molchan.is_empty():
            db_mag_col = next(
                (c for c in ("target_min_mag", "min_mag") if c in df_db_molchan.columns),
                None,
            )
            idx_col = next(
                (c for c in ("index_name", "model_name", "model") if c in df_db_molchan.columns),
                None,
            )
            ass_col = next((c for c in ("ass", "area_skill_score") if c in df_db_molchan.columns), None)
            p_col = next((c for c in ("p_value", "p_value_colored") if c in df_db_molchan.columns), None)

            if db_mag_col and idx_col:
                sub_db = df_db_molchan.filter(
                    (pl.col(db_mag_col).cast(pl.Float64) - float(target_mag)).abs() < 1e-3
                )
                for row in sub_db.iter_rows(named=True):
                    official_map[str(row[idx_col])] = (
                        row.get(ass_col) if ass_col else None,
                        row.get(p_col) if p_col else None,
                    )

        curves: dict[str, dict[str, object]] = {}
        for idx_key, col_name, nice_name in (
            ("strict", "score_strict", "Índice Estricto v2"),
            ("mixed", "score_mixed", "Índice Mixto"),
            ("exploratory", "score_exploratory", "Índice Exploratorio"),
        ):
            if col_name not in df_ord.columns:
                continue
            curve = compute_empirical_molchan_curve(
                obs_dates=obs_tuple,
                scores=tuple(df_ord[col_name].to_list()),
                min_mag=float(target_mag),
                horizon_days=30,
            )
            off_ass, off_p = official_map.get(idx_key, (curve["ass"], None))
            lbl = (
                f"{nice_name} | ASS={fmt_num(off_ass, '+.4f')} "
                f"(p IAAFT={fmt_num(off_p, '.4f')})"
            )
            curves[lbl] = curve

        if curves:
            fig_global = build_molchan_comparison_figure(
                curves,
                title=f"Comparativa Molchan — Índices Compuestos v2 (Mw >= {target_mag:.1f}, H=30d)",
            )
            st.plotly_chart(fig_global, use_container_width=True)

    with st.expander(
        "🔬 Detalle metodológico (Nivel científico): Molchan y surrogates IAAFT",
        expanded=False,
    ):
        st.markdown(
            """
- **Eje X ($\\tau$, fracción de tiempo en alarma):** proporción de días totales bajo alerta al barrer todos los umbrales posibles $\\theta$.
- **Eje Y ($\\nu$, tasa de eventos perdidos / *miss rate*):** proporción de eventos objetivo no cubiertos por una alerta en la ventana causal $[d - H, d - 1]$ ($H = 30\\text{d}$).
- **Diagonal punteada:** referencia de pronóstico aleatorio sin habilidad. Toda curva por debajo de la diagonal representa ganancia sobre el azar.
- **Area Skill Score (ASS):** cuantifica el área ganada respecto al azar (en el backend oficial $\\text{ASS} = 1 - \\int_0^1 \\nu(\\tau)\\,d\\tau$, donde $0.50$ es azar y $1.00$ es pronóstico perfecto; en la curva empírica rápida se reporta el exceso sobre $0.50$).
- **¿Por qué *surrogates* IAAFT (ruido coloreado)?** Las series geofísicas tienen fuerte autocorrelación temporal. Comparar contra permutaciones aleatorias simples (ruido blanco) infla artificialmente la significancia. Los 500 *surrogates* IAAFT preservan exactamente el espectro de potencia y la distribución marginal de la señal real, destruyendo solo su sincronización temporal con los sismos: así $p < 0.05$ exige superar al ruido geofísico persistente.
            """
        )


def _render_tab_gnss_network() -> None:
    st.subheader("Estado de la Red GNSS del Norte Grande (15 Estaciones)")
    df_sta = cached_stations_gnss()

    if df_sta.is_empty():
        st.warning("No se encontraron datos de estaciones GNSS en DuckDB.")
        return

    n_sta = df_sta.height
    date_col = next((c for c in ("latest_date", "last_date", "max_date") if c in df_sta.columns), None)
    latest_net_date = df_sta[date_col].max() if date_col else None
    cov_col = next((c for c in ("n_days", "n_obs", "coverage_days") if c in df_sta.columns), None)
    med_cov = df_sta[cov_col].median() if cov_col else None

    c1, c2, c3 = st.columns(3)
    c1.metric("Estaciones registradas", n_sta)
    c2.metric("Última fecha en red", str(latest_net_date) if latest_net_date else "N/D")
    c3.metric("Mediana cobertura", f"{fmt_num(med_cov, '.0f')} días" if med_cov is not None else "N/D")

    st.dataframe(df_sta, use_container_width=True, hide_index=True)

    csv_bytes = df_sta.write_csv().encode("utf-8")
    st.download_button(
        label="⬇️ Descargar estado de red GNSS (CSV)",
        data=csv_bytes,
        file_name="red_gnss_norte_grande.csv",
        mime="text/csv",
    )


def render_signals_encyclopedia_page() -> None:
    st.title("📚 4. Enciclopedia de Señales & Validación Molchan")
    st.caption(
        "Documentación física y en lenguaje simple de las 30 señales catalogadas, validación científica "
        "(Molchan + 500 surrogates IAAFT) y salud de la red GNSS."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📚 Enciclopedia de Señales (30)",
            "📈 Validación Científica Global (Molchan + IAAFT)",
            "📡 Estado de la Red GNSS (15 Estaciones)",
        ]
    )

    with tab1:
        _render_tab_encyclopedia()
    with tab2:
        _render_tab_molchan_global()
    with tab3:
        _render_tab_gnss_network()


render_signals_encyclopedia_page()