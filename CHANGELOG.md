# Changelog

Todos los cambios relevantes de `geo-monitor` se documentan aquí siguiendo [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [Versionado Semántico](https://semver.org/).

## [0.1.0-beta] - 2026-12-10

Primer lanzamiento público del **Laboratorio Experimental Multiparamétrico de Anomalías Sísmicas** enfocado en el Norte Grande de Chile (Arica–Iquique–Antofagasta).

### Agregado
- **Ingesta idempotente (7 fuentes abiertas):** UNR (15 estaciones GNSS `.tenv3` IGS20 + `steps.txt`), USGS, ISC FDSN (catálogo local CSN/IPOC con filtro de tronaduras mineras), IERS (rotación terrestre), ERA5 / Open-Meteo (presión barométrica), UHSLC / NOAA (mareógrafos + ENSO) y piloto IPOC / GFZ GEOFON (`BHZ`).
- **Preprocesamiento y señales 100% causales (Bloques A–F):** filtro MAD + Modelo de Trayectoria Estándar (Bevis & Brown WLS), PCA causal (*Common Mode Error*), tensor de deformación 2D (Delaunay), *Nearest-Neighbor* (Zaliapin & Ben-Zion), dimensión fractal 3D ($D_c$), *b-value* continuo (Aki–Utsu), forzamientos externos, nivel del mar relativo y ruido sísmico ambiental (piloto 2013–2015).
- **Motor Compuesto v2 (`src/geo_monitor/composite/`):** 3 índices causales (`strict`, `exploratory`, `mixed` con coherencia inter-dominio), calibración multi-horizonte ($H \in \{7, 15, 30, 45, 60\}\text{d}$) y validación estadística mediante Diagramas de Molchan contra 500 *surrogates* IAAFT (ruido coloreado).
- **Catálogo vivo de 30 señales:** validado con Pydantic en `config/signals_catalog.yaml` (`7 strict`, `6 exploratory`, `15 context`, `2 discarded`), incluyendo guías en lenguaje simple (`human_guide`).
- **Dashboard interactivo en Streamlit (5 vistas):**
  1. Resumen Operativo ("Hoy a $X$ días")
  2. Explorador Libre de Señales ("Jugar con la Data")
  3. Auditoría de Sismos ("$X$ días antes" con caché de 2 capas en disco)
  4. Enciclopedia de Señales, Validación Molchan y Red GNSS
  5. Calendario Diario & Semáforo por Día (+ contexto espacial por franja)
- **Orquestación y automatización:** `scripts/update_daily.py` (con *lockfile*, tolerancia a fallos en bloques exploratorios y flags CLI) + `scripts/register_daily_task.ps1` para Windows Task Scheduler.
- **Calidad y CI:** Suite de 31 tests unitarios offline en `tests/` (configuración, catálogo, cero *data leakage* y utilidades matemáticas) + workflow de GitHub Actions (`.github/workflows/ci.yml`) ejecutando `ruff` y `pytest`.
