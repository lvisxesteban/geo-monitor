"""Modelo de Trayectoria Estándar (Bevis & Brown) con ajuste WLS compatible con walk-forward."""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import PreprocessingConfig


@dataclass
class ComponentFit:
    """Parámetros ajustados para una componente (east, north o up)."""

    component: str
    t0_date: date
    active_steps: list[date]
    active_postseismic: list[date]
    tau_days: list[float]
    beta: np.ndarray
    rms_raw_mm: float
    rms_res_mm: float
    n_obs_fit: int


@dataclass
class StandardTrajectoryModel:
    """Ajusta y predice el Modelo de Trayectoria Estándar de Bevis & Brown por estación."""

    cfg: PreprocessingConfig
    cutoff_date: date | None = None
    fits: dict[str, ComponentFit] = field(default_factory=dict)

    @staticmethod
    def _days_since(dates: np.ndarray, t0: date) -> np.ndarray:
        t0_np = np.datetime64(t0, "D")
        return (dates.astype("datetime64[D]") - t0_np).astype(np.float64)

    def _select_active_steps(
        self,
        valid_dates: np.ndarray,
        candidate_steps: list[date],
    ) -> list[date]:
        """Conserva solo steps internos con suficientes observaciones entre ellos."""
        if valid_dates.size == 0 or not candidate_steps:
            return []

        d_min = valid_dates[0].astype("datetime64[D]").item()
        d_max = valid_dates[-1].astype("datetime64[D]").item()
        min_obs = self.cfg.min_obs_between_steps

        ordered = sorted({d for d in candidate_steps if d_min < d <= d_max})
        if self.cutoff_date is not None:
            ordered = [d for d in ordered if d <= self.cutoff_date]

        active: list[date] = []
        last_idx = 0
        n_valid = valid_dates.size

        for s_date in ordered:
            idx = int(np.searchsorted(valid_dates, np.datetime64(s_date, "D"), side="left"))
            if idx - last_idx >= min_obs and (n_valid - idx) >= min_obs:
                active.append(s_date)
                last_idx = idx

        return active

    def _select_postseismic_events(
        self,
        valid_dates: np.ndarray,
        df_eq_steps: pl.DataFrame,
    ) -> list[date]:
        """Selecciona terremotos grandes para relajación logarítmica, fusionando réplicas cercanas."""
        if valid_dates.size == 0 or df_eq_steps.is_empty():
            return []

        d_max = valid_dates[-1].astype("datetime64[D]").item()
        df_big = df_eq_steps.filter(
            (pl.col("step_type") == "earthquake")
            & (pl.col("magnitude") >= self.cfg.postseismic_min_magnitude)
            & (pl.col("distance_km") <= self.cfg.postseismic_max_distance_km)
            & (pl.col("step_date") <= d_max)
        )
        if self.cutoff_date is not None:
            df_big = df_big.filter(pl.col("step_date") <= self.cutoff_date)

        if df_big.is_empty():
            return []

        # Ordena por magnitud descendente para priorizar el evento principal ante réplicas cercanas
        candidates = df_big.sort("magnitude", descending=True).select(["step_date", "magnitude"]).to_dicts()
        merged_dates: list[date] = []
        merge_win = self.cfg.postseismic_merge_window_days

        for row in candidates:
            ev_date: date = row["step_date"]
            if any(abs((ev_date - kept).days) <= merge_win for kept in merged_dates):
                continue
            # Exige suficientes observaciones posteriores al sismo para estimar c * ln(1 + dt/tau)
            n_post = int(np.sum(valid_dates > np.datetime64(ev_date, "D")))
            if n_post >= self.cfg.postseismic_min_post_days:
                merged_dates.append(ev_date)

        return sorted(merged_dates)

    def _build_design_matrix(
        self,
        dates: np.ndarray,
        t0: date,
        active_steps: list[date],
        active_postseismic: list[date],
    ) -> np.ndarray:
        """Construye la matriz de diseño G del modelo de Bevis & Brown."""
        t_days = self._days_since(dates, t0)
        t_years = t_days / self.cfg.annual_period_days

        w_ann = 2.0 * np.pi / self.cfg.annual_period_days
        w_semi = 2.0 * np.pi / self.cfg.semiannual_period_days

        cols: list[np.ndarray] = [
            np.ones_like(t_days),     # Intercepto a
            t_years,                  # Velocidad intersísmica b (mm/año)
            np.sin(w_ann * t_days),   # Estacionalidad anual
            np.cos(w_ann * t_days),
            np.sin(w_semi * t_days),  # Estacionalidad semianual
            np.cos(w_semi * t_days),
        ]

        # Funciones escalón Heaviside H(t - t_step)
        for s_date in active_steps:
            s_days = float((s_date - t0).days)
            cols.append((t_days >= s_days).astype(np.float64))

        # Relajación post-sísmica logarítmica: ln(1 + dt / tau) para dt > 0
        for eq_date in active_postseismic:
            eq_days = float((eq_date - t0).days)
            dt = np.maximum(0.0, t_days - eq_days)
            for tau in self.cfg.postseismic_tau_days:
                cols.append(np.log1p(dt / tau))

        return np.column_stack(cols)

    def _solve_wls(
        self,
        G: np.ndarray,
        y: np.ndarray,
        sigma: np.ndarray,
        n_base_params: int = 6,
    ) -> np.ndarray:
        """Resuelve mínimos cuadrados ponderados con regularización leve solo en steps/post-sísmico."""
        safe_sigma = np.maximum(sigma, self.cfg.min_sigma_weight_mm)
        inv_sigma = 1.0 / safe_sigma

        Gw = G * inv_sigma[:, None]
        yw = y * inv_sigma

        n_params = G.shape[1]
        if self.cfg.ridge_alpha > 0.0 and n_params > n_base_params:
            # Penalización mínima solo sobre steps y términos logarítmicos (nunca sobre tendencia/estacionalidad)
            reg_diag = np.zeros(n_params, dtype=np.float64)
            reg_diag[n_base_params:] = np.sqrt(self.cfg.ridge_alpha)
            G_aug = np.vstack([Gw, np.diag(reg_diag)])
            y_aug = np.concatenate([yw, np.zeros(n_params, dtype=np.float64)])
            beta, *_ = np.linalg.lstsq(G_aug, y_aug, rcond=None)
        else:
            beta, *_ = np.linalg.lstsq(Gw, yw, rcond=None)

        return beta

    def fit(
        self,
        df_flagged: pl.DataFrame,
        df_steps: pl.DataFrame,
        cutoff_date: date | None = None,
    ) -> "StandardTrajectoryModel":
        """Ajusta East, North y Up usando únicamente observaciones válidas hasta cutoff_date."""
        self.cutoff_date = cutoff_date
        df_train = df_flagged.sort("obs_date")
        if cutoff_date is not None:
            df_train = df_train.filter(pl.col("obs_date") <= cutoff_date)

        if df_train.height < 10:
            raise ValueError("Serie insuficiente para ajustar Modelo de Trayectoria Estándar (< 10 días).")

        t0 = df_train["obs_date"][0]
        all_step_dates = df_steps["step_date"].to_list() if not df_steps.is_empty() else []

        comp_specs = [
            ("e", "east_mm", "sigma_e_mm", "is_outlier_e"),
            ("n", "north_mm", "sigma_n_mm", "is_outlier_n"),
            ("u", "up_mm", "sigma_u_mm", "is_outlier_u"),
        ]

        self.fits.clear()
        for key, val_col, sig_col, out_col in comp_specs:
            df_clean = df_train.filter(~pl.col(out_col) & pl.col(val_col).is_not_null())
            dates_clean = df_clean["obs_date"].to_numpy()
            y_clean = df_clean[val_col].to_numpy()
            sig_clean = df_clean[sig_col].to_numpy()

            active_steps = self._select_active_steps(dates_clean, all_step_dates)
            active_post = self._select_postseismic_events(dates_clean, df_steps)

            G = self._build_design_matrix(dates_clean, t0, active_steps, active_post)
            beta = self._solve_wls(G, y_clean, sig_clean)

            y_hat = G @ beta
            res = y_clean - y_hat

            rms_raw = float(np.sqrt(np.mean((y_clean - np.mean(y_clean)) ** 2)))
            rms_res = float(np.sqrt(np.mean(res**2)))

            self.fits[key] = ComponentFit(
                component=key,
                t0_date=t0,
                active_steps=active_steps,
                active_postseismic=active_post,
                tau_days=list(self.cfg.postseismic_tau_days),
                beta=beta,
                rms_raw_mm=rms_raw,
                rms_res_mm=rms_res,
                n_obs_fit=int(y_clean.size),
            )

        return self

    def predict(self, df_flagged: pl.DataFrame) -> pl.DataFrame:
        """Predice la trayectoria esperada y calcula residuos (mm) sobre cualquier conjunto de fechas."""
        if not self.fits:
            raise RuntimeError("El modelo debe ajustarse con fit() antes de llamar a predict().")

        dates = df_flagged["obs_date"].to_numpy()
        new_cols: list[pl.Series] = []

        for key, val_col in [("e", "east_mm"), ("n", "north_mm"), ("u", "up_mm")]:
            fit_obj = self.fits[key]
            G = self._build_design_matrix(
                dates=dates,
                t0=fit_obj.t0_date,
                active_steps=fit_obj.active_steps,
                active_postseismic=fit_obj.active_postseismic,
            )
            y_hat = G @ fit_obj.beta
            y_obs = df_flagged[val_col].to_numpy()
            res = y_obs - y_hat

            new_cols.append(pl.Series(f"model_{key}_mm", y_hat))
            new_cols.append(pl.Series(f"res_{key}", res))

        return df_flagged.with_columns(new_cols)