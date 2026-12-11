# Arquitectura Técnica — `geo-monitor`

Este documento detalla cómo está armado el motor por dentro: contratos de causalidad, bloques de señales, esquema en DuckDB, validación contra ruido coloreado y caché del dashboard.

---

## 1. Regla de Oro: Cero *Data Leakage*

En series temporales geofísicas es facilísimo engañarse solo (por ejemplo, normalizando con la media de 20 años o apilando formas de onda futuras como referencia). Para evitarlo, todo el pipeline respeta cuatro contratos estrictos:

1. **Features del día $t$ ($\le t$):** Toda ventana móvil (PCA de *Common Mode Error*, tensor de deformación 2D, *Nearest-Neighbor*, $D_c$, *b-value*, tasas locales) solo accede a observaciones con fecha $\le t$. Nunca se interpolan *gaps* hacia el futuro.
2. **Normalización, *winsorizing* y percentiles ($\le t - 1$):** Cualquier *z-score* expansivo, recorte de colas post-sísmicas o percentil histórico del día $t$ se estima estrictamente sobre el historial anterior ($\le t - 1$). En interferometría (Bloque F), el *reference stack* también es estrictamente $\le t - 1$.
3. **Calibración multi-horizonte ($s \le t - 1 - H$):** Para calcular tasas base y ganancias probabilísticas a un horizonte futuro $H$ en el día $t$, solo se usan días históricos $s$ cuya ventana futura $(s, s + H]$ ya venció en $t - 1$.
4. **Auditoría pre-sismo ($[T - X,\ T - 1]$):** Al auditar un terremoto ocurrido el día $T$, el veredicto de captura excluye el día $T$ y todo lo posterior; el día del evento y la cola post-sísmica solo se grafican como contexto visual atenuado.

---

## 2. Arquitectura Modular (`src-layout`)

El código vive aislado en `src/geo_monitor/` siguiendo el orden de dependencias del pipeline:

```text
src/geo_monitor/
├── config.py             # Esquemas Pydantic para config/settings.yaml
├── ingestion/            # Fase 1: UNR (.tenv3 + steps.txt) y USGS
├── preprocessing/        # Fase 2: Filtro MAD + Modelo de Trayectoria Estándar (Bevis & Brown WLS)
├── features/             # Fase 3: PCA causal (CME), Mann-Kendall (Hamed & Rao), PELT, USGS base
├── backtest/             # Fase 4: Declustering Gardner-Knopoff, Walk-Forward, Molchan + IAAFT
├── signals/              # Bloques independientes A–F (cada uno con su tabla sig_* y auditoría)
│   ├── geodesy_strain/   # Bloque A: Líneas base y tensor de deformación 2D (Delaunay)
│   ├── seismic_stats/    # Bloque B: Nearest-Neighbor (Zaliapin & Ben-Zion) y Dimensión Fractal Dc
│   ├── external_forcing/ # Bloque C: Mareas terrestres (Delta CFS), IERS LOD y presión ERA5
│   ├── local_catalog/    # Bloque D: Catálogo local ISC/CSN/IPOC, filtro de tronaduras y b-value
│   ├── sea_level/        # Bloque E: Mareógrafos UHSLC, barómetro invertido, ENSO y diferencial
│   └── ambient_noise/    # Bloque F (piloto 2013–2015): IPOC/GEOFON BHZ, NVT nocturno y dv/v
├── composite/            # Fase 5.1: Motor multiparamétrico v2 (strict, exploratory, mixed)
└── app/                  # Fase 5.2–5.6: Catálogo Pydantic, DuckDB->Polars, auditoría y 5 vistas Streamlit
```

---

## 3. Esquema de Tablas en DuckDB (`data/db/geo_monitor.duckdb`)

DuckDB actúa como almacén analítico local *zero-copy* hacia Polars (siempre leído vía `con.sql(...).pl()`, en modo `read_only=True` desde Streamlit):

| Capa | Tabla | Clave Primaria | Contenido |
| :--- | :--- | :--- | :--- |
| **Ingesta** | `stations_meta` | `station_id` | 15 estaciones GNSS definitivas (Arica–Iquique–Antofagasta). |
| **Ingesta** | `gnss_raw`, `gnss_steps` | `(station_id, obs_date)` | Series diarias `.tenv3` y saltos instrumentales/co-sísmicos de UNR. |
| **Ingesta** | `earthquakes` | `event_id` | Catálogo sísmico USGS del Norte Grande (2000–hoy). |
| **Núcleo** | `gnss_residuals` | `(station_id, obs_date)` | Residuos limpios (`res_e`, `res_n`, `res_u`) y flags `is_outlier*`. |
| **Núcleo** | `daily_features` | `obs_date` | Features base de Fase 3 (PCA CME, Mann-Kendall, tasas USGS). |
| **Baseline** | `daily_scores`, `backtest_summary` | `obs_date` | Línea base v1 (`score_physical`) para comparar mejora de v2. |
| **Señales** | `sig_geodesy_strain` | `obs_date` | Bloque A: tensor 2D (`strain_shear_zscore`, `strain_i2_zscore`). |
| **Señales** | `sig_seismic_stats` | `obs_date` | Bloque B: `nn_cluster_ratio_30d`, `fractal_dc_zscore_90d`. |
| **Señales** | `sig_external_forcing` | `obs_date` | Bloque C: `tide_cfs_range_zscore`, `eop_lod_*`, `atmo_drop_*`. |
| **Señales** | `sig_local_catalog` | `obs_date` | Bloque D: `loc_shallow_*`, `bval_n100`, `bval_low_zscore_60d`. |
| **Señales** | `sig_sea_level` | `obs_date` | Bloque E: `rsl_diff_ari_ant_abs_zscore_30d`. |
| **Señales** | `sig_ambient_noise` | `obs_date` | Bloque F (piloto 2013–2015): `nvt_ratio_zscore`, `noise_dvv_*`. |
| **Motor v2** | `composite_daily_scores` | `obs_date` | 3 índices (`strict`, `exploratory`, `mixed`), percentiles y Z por dominio. |
| **Motor v2** | `composite_horizon_cal` | `(index, mag, H, pct)` | Calibración pre-calculada ($H \in \{7,15,30,45,60\}\text{d}$, umbrales $80\text{–}95\%$). |
| **Motor v2** | `composite_molchan` | `(index, mag, H)` | Resultados oficiales de Molchan + 500 *surrogates* IAAFT. |

---

## 4. Motor Compuesto v2 y Manejo de Colas

Las tablas `sig_*` se unen mediante `LEFT JOIN` sobre la grilla diaria completa de `daily_features` —**nunca** se aplica `drop_nulls()` global, para tolerar señales con cobertura parcial (como el piloto del Bloque F).

* **Polaridad unificada:** Valores positivos siempre representan mayor anomalía (ej. `fractal_dc_zscore_90d` se invierte a `neg_fractal_dc_zscore_90d`).
* **Winsorizing causal:** Se recortan colas extremas (`[-4, +6]`) y se re-estandariza en $\le t - 1$ para evitar que saltos post-sísmicos en geodesia (Bloque A) aplasten al resto de los dominios.
* **Composición de `score_strict` (3 dominios validados):**
  * **Geodesia & Tensor 2D (40%):** `geodetic_anomaly_score`, `strain_shear_zscore`, `strain_i2_zscore`.
  * **Micro-sismicidad Local Somera (35%):** `loc_shallow_rate_zscore_30d`, `loc_shallow_log10_benioff_30d`.
  * **Dinámica No Lineal (25%):** `nn_cluster_ratio_30d`, `neg_fractal_dc_zscore_90d`.
* **`score_mixed` y coherencia inter-dominio:** Modula `score_strict` + `score_exploratory` usando `domain_coherence` (fracción de dominios activos $> +1\sigma$), impidiendo que un pico aislado en una señal exploratoria dispare falsas alarmas por sí solo.

---

## 5. Validación Científica: Molchan + Ruido Coloreado (IAAFT)

Un *shuffle test* clásico (ruido blanco) destruye la autocorrelación temporal de las series geofísicas y produce *p-values* artificialmente optimistas. Por eso está prohibido en este proyecto.

* **Eventos objetivo:** Sismos someros ($\le 60\text{ km}$) dentro del *bounding box* del Norte Grande tras aplicar ***declustering* de Gardner–Knopoff** (eliminando réplicas para no inflar la tasa de aciertos).
* **Diagrama de Molchan:** Barre todos los umbrales posibles midiendo $\tau$ (fracción de tiempo en alerta) contra $\nu$ (fracción de eventos no capturados). La habilidad global se resume en el **Area Skill Score ($\text{ASS} = 1 - \text{AUC}$)**.
* **Significancia con IAAFT:** Se generan **500 *surrogates* IAAFT** (*Iterative Amplitude Adjusted Fourier Transform*) que preservan exactamente tanto la distribución de amplitudes como el espectro de potencia (autocorrelación) del índice real. Una señal solo se considera estadísticamente significativa si su $\text{ASS}$ supera al percentil 95 de los *surrogates* ($p < 0.05$).

---

## 6. Orquestación y Caché del Dashboard

* **Actualización diaria (`scripts/update_daily.py`):** Ejecuta en orden estricto de dependencias (Ingesta → Preprocesamiento → Features → Bloques A–E/F → Motor Compuesto v2 → Caché de Auditoría), protegido por un *lockfile* (`data/logs/update_daily.lock`) con detección de PIDs huérfanos para evitar colisiones de escritura en DuckDB.
* **Caché de auditoría de 2 capas (`data/cache/event_audit/`):**
  1. `catalog_summary_30d.parquet`: resumen pre-calculado de todos los sismos $M_w \ge 5.5$ para que la Vista 3 abra al instante.
  2. `<event_id>_w<X>_post<P>_p<pct>.json`: caché individual por consulta, con huella ligada a `MAX(obs_date)` de `composite_daily_scores` para auto-invalidarse cuando se actualiza DuckDB.