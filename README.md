# 🌍 geo-monitor

**Laboratorio Experimental Multiparamétrico de Anomalías Sísmicas y Geodésicas (Norte Grande de Chile).**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/package%20manager-uv-DE5FE9.svg)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![CI](https://github.com/lvisxesteban/geo-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/lvisxesteban/geo-monitor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **⚠️ Disclaimer frontal (léelo antes de seguir):**  
> Esto es un **laboratorio experimental de análisis de datos**, no un oráculo ni un sistema oficial de alerta temprana. No predice terremotos de forma determinista. Si tiembla, hazle caso al [CSN](https://www.sismologia.cl/) y a [SENAPRED](https://senapred.cl/), no a un repositorio de GitHub.

---

## ¿Qué es esto y por qué existe?

Empezó como un experimento por pura curiosidad técnica sobre el margen de subducción del Norte Grande de Chile (Arica–Iquique–Antofagasta): agarrar ~20 años de datos geofísicos abiertos (GNSS, sismicidad, mareas, presión atmosférica, mareógrafos y formas de onda), procesarlos con un stack moderno de ingeniería de datos y **someter cada señal a pruebas estadísticas pesadas para no engañarme solo**.

La regla de oro del proyecto es simple: **cero *data leakage*** y **cero humo**. Si una señal promete mucho en el papel pero no le gana al ruido coloreado (IAAFT), se documenta y se descarta.

![Demo rápida del dashboard geo-monitor](docs/assets/demo_overview.gif)


---

## Lo que construye y expone

* **Ingesta idempotente desde 7 fuentes científicas abiertas:** UNR (15 estaciones GNSS `.tenv3` + `steps.txt`), USGS, ISC FDSN (catálogo local CSN/IPOC con filtro de tronaduras mineras), IERS, ERA5 / Open-Meteo, UHSLC / NOAA y piloto IPOC / GFZ GEOFON (`BHZ`).
* **Pipelines 100% causales:** *features* calculados estrictamente en $\le t$, normalización y percentiles históricos en $\le t - 1$, y calibración probabilística en $s \le t - 1 - H$. Ningún dato futuro se filtra hacia atrás.
* **Validación contra ruido coloreado:** *declustering* de Gardner–Knopoff + Diagramas de Molchan evaluados contra **500 *surrogates* IAAFT** (nada de *shuffle tests* de ruido blanco que inflan significancia en series autocorrelacionadas).
* **Catálogo vivo de 30 señales** validadas con Pydantic (`7 strict`, `6 exploratory`, `15 context`, `2 discarded`) combinadas en 3 índices compuestos (`strict`, `exploratory`, `mixed`).
* **Dashboard interactivo en Streamlit (5 vistas):**
  1. **Resumen Operativo:** nivel de anomalía "Hoy a $X$ días", mapa GNSS y ranking de señales activas.
  2. **Explorador Libre:** mesa de trabajo para cruzar señales, recortar colas post-sísmicas y medir *lags*.
  3. **Auditoría de Sismos:** evalúa cualquier evento histórico en su ventana causal $[T - X, T - 1]$ con caché en disco de 2 capas.
  4. **Enciclopedia de Señales & Molchan:** qué mide cada señal, qué ruido se limpió, sus métricas reales y estado de la red GNSS.
  5. **Calendario & Semáforo Diario:** *heatmap* histórico, semáforo de las 30 señales por día y contexto espacial por franja.

| Resumen Operativo | Auditoría Pre-Sismo (Iquique 2014, $M_w\ 8.2$) | Validación Molchan + IAAFT |
| :---: | :---: | :---: |
| ![Resumen Operativo](docs/assets/vista1_resumen.png) | ![Auditoría Iquique 2014](docs/assets/vista3_auditoria_iquique.png) | ![Validación Molchan](docs/assets/vista4_molchan.png) |
---

## Resultados reales (Índice Estricto v2 vs v1)

Evaluación *walk-forward* sobre sismos **someros ($\le 60\text{ km}$)** tras *declustering* Gardner–Knopoff, horizonte $H = 30\text{ días}$ y umbral de alerta `p90` frente a 500 *surrogates* IAAFT:

| Objetivo | Modelo | Eventos ($N$) | ASS (Molchan) | *p-value* (IAAFT) | Ganancia Prob. | Falsas Alarmas / año |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$M_w \ge 6.5$** | `score_physical` (v1) | 5 | — | 0.0838 (n.s.) | — | 3.86 |
| **$M_w \ge 6.5$** | **`score_strict` (v2)** | **5** | **0.8861** | **0.0120** ✅ | **6.42×** | **1.71 (-55%)** |
| **$M_w \ge 6.0$** | `score_strict` (v2) | 13 | 0.6263 | 0.1198 (n.s.) | 2.62× | 1.67 |

> **Nota de honestidad estadística:** En $M_w \ge 6.5$ someros el salto de v1 a v2 es claro (pasa a significativo contra ruido coloreado y recorta las falsas alarmas a menos de la mitad), pero el tamaño muestral es chico ($N = 5$). En $M_w \ge 6.0$ ($N = 13$) el índice mantiene ganancia positiva ($2.62\times$), aunque sin cruzar $p < 0.05$ frente a IAAFT.

---

## Arquitectura

```mermaid
flowchart LR
    A[Fuentes Abiertas<br/>UNR · USGS · ISC · IERS<br/>ERA5 · UHSLC · GEOFON] --> B[Ingesta Idempotente<br/>httpx + tenacity + Polars]
    B --> C[(DuckDB Local<br/>geo_monitor.duckdb)]
    C --> D[Preprocesamiento Causal<br/>MAD · Bevis & Brown WLS · PCA CME]
    D --> E[Bloques de Señales A–F<br/>Strain · NN/Dc · b-value<br/>Forzamientos · Mar · Ruido]
    E --> F[Motor Compuesto v2<br/>Causal <= t-1 · Molchan + IAAFT]
    F --> C
    C --> G[Caché Auditoría 2 Capas<br/>Parquet + JSON]
    C --> H[Streamlit Multipágina<br/>5 Vistas + Plotly]
    G --> H
```

El detalle matemático (causalidad, algoritmo IAAFT y esquema de tablas en DuckDB) vive en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Instalación y Quickstart (local-first con `uv`)

Requisitos: **Python 3.12** y [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Clonar e instalar dependencias (incluyendo dev/tests)
git clone [https://github.com/lvisxesteban/geo-monitor.git](https://github.com/lvisxesteban/geo-monitor.git)
cd geo-monitor
uv sync --dev

# 2. Verificar entorno, configuración y suite de tests offline
uv run python scripts/check_env.py
uv run ruff check .
uv run pytest -v
```

### Poblar DuckDB y levantar el dashboard

Por higiene del repositorio, `data/` está ignorado en Git. Para construir tu base local desde cero y abrir la interfaz:

```bash
# 3. Ejecutar el orquestador (descarga fuentes abiertas, calcula señales, Índice v2 y caché)
# Nota: la primera corrida descarga ~20 años de datos y tarda varios minutos.
uv run python scripts/update_daily.py

# 4. Levantar la app multipágina en el navegador
uv run streamlit run src/geo_monitor/app/main.py
```

*(Opcional en Windows)* Para dejar la actualización diaria automatizada en Task Scheduler:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/register_daily_task.ps1
```

---

## Roadmap

* **`v0.1.0-beta` (Actual):** Núcleo operativo del Norte Grande, 30 señales catalogadas, validación Molchan + IAAFT, 5 vistas en Streamlit, actualizador diario y CI offline.
* **`v0.2.0`:** Laboratorio de señales experimentales (dinámica no lineal, entropía, ZTD/PWV, proxies de formas de onda) y búsqueda controlada de patrones en semáforos.
* **`v0.3.0`:** Arquitectura multi-zona vía YAML (un archivo de configuración y una base DuckDB por segmento de subducción).
* **`v1.0.0`:** Gestor de zonas auto-configurable desde la interfaz web con discriminador automático de señales y revisión humana.

### Qué NO es (fuera de alcance)

* **No es un sistema oficial de alerta temprana** ni un predictor determinista.
* **No es un SaaS en la nube:** está diseñado como software *local-first* para correr en tu propia máquina con `uv` + DuckDB sin costos de servidor ni bloqueos por descargas masivas.
* **No es una caja negra mágica:** toda señal que entra al Índice Estricto pasa por auditoría estadística explícita.

---

## Licencia

Distribuido bajo licencia **MIT**. Revisa [`LICENSE`](LICENSE) para más detalles. Si te sirve para aprender, experimentar o adaptarlo a otra zona de subducción, adelante.
