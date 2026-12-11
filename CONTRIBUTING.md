# Cómo contribuir a `geo-monitor`

Este es un laboratorio experimental abierto: cualquier *bug fix*, mejora de documentación, test adicional o nueva señal física es bienvenido, siempre que respete las reglas de rigor del proyecto.

## Reglas de oro antes de abrir un Pull Request

1. **Cero *data leakage* (intransable):**
   - Toda *feature* del día $t$ solo puede leer datos $\le t$.
   - Toda normalización, *winsorizing*, recorte de colas o percentil histórico debe calcularse estrictamente en $\le t - 1$.
   - Cualquier nueva señal debe poder evaluarse con **Molchan + IAAFT** (ruido coloreado). Prohibidos los *shuffle tests* de ruido blanco.
2. **Aislamiento de nuevas señales:**
   - Si agregas una familia de señales nueva, créala en su propia carpeta bajo `src/geo_monitor/signals/<nombre>/` con su tabla `sig_<nombre>` en DuckDB y sin modificar el núcleo validado (`preprocessing/`, `features/`, `backtest/`).
3. **Nada de datos pesados en Git:**
   - Nunca subas archivos dentro de `data/`, bases `.duckdb`, `.parquet` ni logs.
4. **Convención DuckDB → Polars:**
   - Usa siempre `con.sql(...).pl()` (y `read_only=True` en vistas del dashboard).

## Flujo de desarrollo local

```bash
# 1. Instalar entorno con dependencias de desarrollo
uv sync --dev

# 2. Correr linter y tests offline antes de commitear
uv run ruff check .
uv run pytest -v
```

Si ambos pasan en verde, abre tu PR explicando brevemente qué cambia y por qué. Si agregas lógica causal nueva, incluye al menos un test sintético en `tests/` que verifique que un pico en el futuro ($t + 1$) no altera el pasado.