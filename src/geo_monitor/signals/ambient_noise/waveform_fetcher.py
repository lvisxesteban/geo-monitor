"""Descarga diaria FDSN (GFZ GEOFON) y extracción en memoria de CCFs y métricas NVT."""

from __future__ import annotations

import argparse
import io
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
from obspy import Stream, UTCDateTime, read
from obspy.io.mseed import InternalMSEEDError
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, decimate, sosfiltfilt

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.ambient_noise.station_discovery import discover_stations

logger = logging.getLogger(__name__)

CCF_SAMPLE_RATE_HZ = 5.0
DECIMATION_FACTOR = 4  # 20 Hz -> 5 Hz


def _cache_file_for_day(cache_root: Path, day: date) -> Path:
    return cache_root / f"{day.year:04d}" / f"{day.isoformat()}.npz"


def _fetch_mseed_bytes(
    client: httpx.Client,
    base_url: str,
    network: str,
    stations: list[str],
    channel: str,
    day: date,
    max_retries: int,
    retry_backoff_s: float,
) -> bytes | None:
    """Descarga MiniSEED de un día desde FDSN Dataselect con reintentos exponenciales."""
    url = f"{base_url.rstrip('/')}/fdsnws/dataselect/1/query"
    t0 = f"{day.isoformat()}T00:00:00"
    t1 = f"{(day + timedelta(days=1)).isoformat()}T00:00:00"
    params = {
        "network": network,
        "station": ",".join(stations),
        "channel": channel,
        "starttime": t0,
        "endtime": t1,
    }

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 204:
                return None
            if resp.status_code == 200 and resp.content:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = retry_backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "[%s] HTTP %d en intento %d/%d; reintentando en %.1fs...",
                    day.isoformat(),
                    resp.status_code,
                    attempt,
                    max_retries,
                    wait,
                )
                time.sleep(wait)
                continue
            logger.warning("[%s] HTTP %d inesperado en Dataselect.", day.isoformat(), resp.status_code)
            return None
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            wait = retry_backoff_s * (2 ** (attempt - 1))
            logger.warning(
                "[%s] Error de red (%s) en intento %d/%d; reintentando en %.1fs...",
                day.isoformat(),
                type(exc).__name__,
                attempt,
                max_retries,
                wait,
            )
            time.sleep(wait)

    return None


def _extract_aligned_trace(
    st: Stream,
    station: str,
    day: date,
    target_sr: float,
) -> tuple[np.ndarray | None, float]:
    """Extrae la traza diaria de una estación, calcula completitud y alinea a 86400 * sr muestras."""
    sub = st.select(station=station)
    if len(sub) == 0:
        return None, 0.0

    t_start = UTCDateTime(day.year, day.month, day.day, 0, 0, 0)
    t_end = t_start + 86400.0
    n_expected = round(86400.0 * target_sr)

    # Copia ligera para no mutar el Stream original
    sub = sub.copy()
    sub.trim(starttime=t_start, endtime=t_end, pad=False)
    if len(sub) == 0:
        return None, 0.0

    # Calcula muestras válidas reales antes de rellenar gaps
    valid_samples = 0
    for tr in sub:
        sr = float(tr.stats.sampling_rate)
        if sr <= 0:
            continue
        valid_samples += round(tr.stats.npts * (target_sr / sr))
    completeness = min(1.0, valid_samples / max(n_expected, 1))

    # Remoción de media/tendencia por segmento antes de fusionar gaps
    sub.detrend("demean")
    sub.detrend("linear")
    for tr in sub:
        if abs(float(tr.stats.sampling_rate) - target_sr) > 0.05:
            tr.interpolate(sampling_rate=target_sr)

    try:
        sub.merge(method=1, fill_value=0.0, interpolation_samples=0)
    except (ValueError, TypeError, RuntimeError):
        return None, 0.0

    if len(sub) == 0:
        return None, 0.0

    tr = sub[0]
    tr.trim(starttime=t_start, endtime=t_end, pad=True, fill_value=0.0)
    data = np.asarray(tr.data, dtype=np.float64)

    if data.size > n_expected:
        data = data[:n_expected]
    elif data.size < n_expected:
        padded = np.zeros(n_expected, dtype=np.float64)
        padded[: data.size] = data
        data = padded

    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    return data, float(completeness)


def _compute_nocturnal_nvt_metrics(
    data_20hz: np.ndarray,
    sr: float,
    night_start_h: int,
    night_end_h: int,
    f_nvt_min: float,
    f_nvt_max: float,
    f_ref_min: float,
    f_ref_max: float,
) -> tuple[float, float, float]:
    """Calcula envolvente RMS mediana nocturna (ventanas de 60s) en 2-8 Hz, 0.1-0.5 Hz y su razón."""
    i0 = int(night_start_h * 3600 * sr)
    i1 = int(night_end_h * 3600 * sr)
    seg = data_20hz[i0:i1]
    if seg.size < int(600 * sr) or np.all(seg == 0.0):
        return np.nan, np.nan, np.nan

    nyq = 0.5 * sr
    sos_nvt = butter(4, [f_nvt_min / nyq, min(f_nvt_max / nyq, 0.98)], btype="bandpass", output="sos")
    sos_ref = butter(4, [f_ref_min / nyq, f_ref_max / nyq], btype="bandpass", output="sos")

    x_nvt = sosfiltfilt(sos_nvt, seg)
    x_ref = sosfiltfilt(sos_ref, seg)

    # Ventanas de 60s para que sismos locales no sesguen el promedio nocturno
    win_n = int(60 * sr)
    n_wins = seg.size // win_n
    if n_wins < 10:
        return np.nan, np.nan, np.nan

    rms_nvt_wins = np.sqrt(np.mean(x_nvt[: n_wins * win_n].reshape(n_wins, win_n) ** 2, axis=1))
    rms_ref_wins = np.sqrt(np.mean(x_ref[: n_wins * win_n].reshape(n_wins, win_n) ** 2, axis=1))

    # Excluye ventanas completamente en cero (gaps nocturnos)
    valid = (rms_nvt_wins > 0.0) & (rms_ref_wins > 0.0)
    if int(np.sum(valid)) < 10:
        return np.nan, np.nan, np.nan

    med_nvt = float(np.median(rms_nvt_wins[valid]))
    med_ref = float(np.median(rms_ref_wins[valid]))
    ratio = med_nvt / med_ref if med_ref > 0.0 else np.nan
    return med_nvt, med_ref, float(ratio)


def _preprocess_for_ccf(
    data_20hz: np.ndarray,
    fmin: float,
    fmax: float,
    clip_sigma: float,
) -> np.ndarray:
    """Diezma a 5 Hz, filtra en banda de microsismos, aplica clipping robusto 3*sigma_MAD y whitening."""
    # Diezmado anti-alias 20 Hz -> 5 Hz
    x = decimate(data_20hz, DECIMATION_FACTOR, ftype="iir", zero_phase=True)
    nyq = 0.5 * CCF_SAMPLE_RATE_HZ
    sos = butter(4, [fmin / nyq, fmax / nyq], btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x)

    # Normalización temporal robusta (clipping basado en MAD para suprimir terremotos)
    nz = x[x != 0.0]
    if nz.size < 1000:
        return np.zeros(0, dtype=np.complex64)
    sigma_mad = 1.4826 * float(np.median(np.abs(nz - np.median(nz))))
    if sigma_mad <= 0.0:
        return np.zeros(0, dtype=np.complex64)

    limit = clip_sigma * sigma_mad
    x = np.clip(x, -limit, limit)

    # Blanqueamiento espectral (spectral whitening) en [fmin, fmax]
    n_fft = 1 << (x.size - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / CCF_SAMPLE_RATE_HZ)

    amp = np.abs(spec)
    smooth_amp = uniform_filter1d(amp, size=21, mode="nearest")
    water_level = 1e-6 * float(np.max(smooth_amp)) if np.max(smooth_amp) > 0 else 1e-12

    band_mask = (freqs >= fmin) & (freqs <= fmax)
    whitened = np.zeros_like(spec)
    whitened[band_mask] = spec[band_mask] / np.maximum(smooth_amp[band_mask], water_level)

    # Normalización de energía espectral para correlación cruzada en [-1, 1]
    norm = float(np.sqrt(np.sum(np.abs(whitened) ** 2)))
    if norm <= 0.0:
        return np.zeros(0, dtype=np.complex64)
    return (whitened / norm).astype(np.complex64)


def _compute_ccf_from_spectra(spec1: np.ndarray, spec2: np.ndarray, max_lag_samples: int) -> np.ndarray:
    """Calcula CCF normalizada en [-max_lag_samples, +max_lag_samples] vía FFT inversa."""
    cross = spec1 * np.conj(spec2)
    corr_full = np.fft.irfft(cross)
    # Reordena lags negativos al inicio y positivos al final
    ccf = np.concatenate([corr_full[-max_lag_samples:], corr_full[: max_lag_samples + 1]])
    return ccf.astype(np.float32)


def process_single_day(
    client: httpx.Client,
    day: date,
    stations: list[str],
    settings: Settings,
    cache_root: Path,
    force_refresh: bool = False,
) -> dict[str, object]:
    """Descarga y procesa en memoria un día completo, guardando solo el caché comprimido .npz."""
    out_path = _cache_file_for_day(cache_root, day)
    if out_path.exists() and not force_refresh:
        return {"date": day.isoformat(), "status": "cached", "valid_stations": -1}

    an_cfg = settings.signals.ambient_noise
    raw_bytes = _fetch_mseed_bytes(
        client=client,
        base_url=an_cfg.fdsn_base_url,
        network=an_cfg.network,
        stations=stations,
        channel=an_cfg.channel,
        day=day,
        max_retries=an_cfg.max_retries,
        retry_backoff_s=an_cfg.retry_backoff_s,
    )

    st = Stream()
    if raw_bytes:
        try:
            st = read(io.BytesIO(raw_bytes), format="MSEED")
        except (ValueError, TypeError, RuntimeError, OSError, InternalMSEEDError) as exc:
            logger.warning("[%s] Error parseando MiniSEED agrupado (%s); intentando por estación...", day, exc)
            st = Stream()
            for sta in stations:
                sta_bytes = _fetch_mseed_bytes(
                    client=client,
                    base_url=an_cfg.fdsn_base_url,
                    network=an_cfg.network,
                    stations=[sta],
                    channel=an_cfg.channel,
                    day=day,
                    max_retries=2,
                    retry_backoff_s=an_cfg.retry_backoff_s,
                )
                if sta_bytes:
                    try:
                        st += read(io.BytesIO(sta_bytes), format="MSEED")
                    except (ValueError, TypeError, RuntimeError, OSError, InternalMSEEDError) as exc:
                        logger.debug("[%s] Fallo parseando MiniSEED de %s: %s", day, sta, exc)
                        continue

    n_sta = len(stations)
    completeness = np.zeros(n_sta, dtype=np.float32)
    nvt_rms_2_8 = np.full(n_sta, np.nan, dtype=np.float32)
    nvt_rms_01_05 = np.full(n_sta, np.nan, dtype=np.float32)
    nvt_ratio = np.full(n_sta, np.nan, dtype=np.float32)
    spectra: dict[str, np.ndarray] = {}

    for idx, sta in enumerate(stations):
        data_20hz, comp = _extract_aligned_trace(st, sta, day, an_cfg.target_sample_rate_hz)
        completeness[idx] = comp
        if data_20hz is None or comp < an_cfg.min_daily_completeness:
            continue

        m_nvt, m_ref, m_rat = _compute_nocturnal_nvt_metrics(
            data_20hz=data_20hz,
            sr=an_cfg.target_sample_rate_hz,
            night_start_h=an_cfg.nvt_night_start_utc_hour,
            night_end_h=an_cfg.nvt_night_end_utc_hour,
            f_nvt_min=an_cfg.nvt_freqmin_hz,
            f_nvt_max=an_cfg.nvt_freqmax_hz,
            f_ref_min=an_cfg.nvt_ref_freqmin_hz,
            f_ref_max=an_cfg.nvt_ref_freqmax_hz,
        )
        nvt_rms_2_8[idx] = m_nvt
        nvt_rms_01_05[idx] = m_ref
        nvt_ratio[idx] = m_rat

        spec = _preprocess_for_ccf(
            data_20hz=data_20hz,
            fmin=an_cfg.dvv_freqmin_hz,
            fmax=an_cfg.dvv_freqmax_hz,
            clip_sigma=an_cfg.dvv_clip_sigma,
        )
        if spec.size > 0:
            spectra[sta] = spec

    # Liberar formas de onda crudas de inmediato
    del st

    # Construir lista determinista de pares (auto-correlaciones + pares cruzados)
    pair_names: list[str] = []
    if an_cfg.dvv_use_autocorr:
        for sta in stations:
            pair_names.append(f"{sta}-{sta}")
    if an_cfg.dvv_use_crosscorr:
        for i in range(n_sta):
            for j in range(i + 1, n_sta):
                pair_names.append(f"{stations[i]}-{stations[j]}")

    max_lag_samples = round(an_cfg.dvv_max_lag_s * CCF_SAMPLE_RATE_HZ)
    n_lags = 2 * max_lag_samples + 1
    ccfs = np.full((len(pair_names), n_lags), np.nan, dtype=np.float32)

    for p_idx, pname in enumerate(pair_names):
        s1, s2 = pname.split("-")
        if s1 in spectra and s2 in spectra:
            ccfs[p_idx] = _compute_ccf_from_spectra(spectra[s1], spectra[s2], max_lag_samples)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        obs_date=np.array(day.isoformat()),
        stations=np.array(stations),
        completeness=completeness,
        nvt_rms_2_8=nvt_rms_2_8,
        nvt_rms_01_05=nvt_rms_01_05,
        nvt_ratio=nvt_ratio,
        pair_names=np.array(pair_names),
        ccfs=ccfs,
        ccf_sr=np.float32(CCF_SAMPLE_RATE_HZ),
    )

    return {
        "date": day.isoformat(),
        "status": "processed",
        "valid_stations": len(spectra),
        "kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def fetch_date_range(
    start_date: date,
    end_date: date,
    settings: Settings | None = None,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Ejecuta descarga y extracción diaria reanudable en el rango [start_date, end_date]."""
    cfg = settings or load_settings()
    an_cfg = cfg.signals.ambient_noise
    _, sel_df = discover_stations(cfg, force_refresh=False)
    stations = sel_df["station"].to_list()
    cache_root = cfg.storage.raw_dir / "ambient_noise" / "daily_cache"

    total_days = (end_date - start_date).days + 1
    logger.info(
        "Iniciando descarga/extracción en memoria: %s -> %s (%d días) | Estaciones: %s",
        start_date.isoformat(),
        end_date.isoformat(),
        total_days,
        ",".join(stations),
    )

    n_cached = 0
    n_processed = 0
    n_empty = 0
    t0 = time.perf_counter()

    with httpx.Client(timeout=an_cfg.request_timeout_s, follow_redirects=True) as client:
        for offset in range(total_days):
            day = start_date + timedelta(days=offset)
            res = process_single_day(
                client=client,
                day=day,
                stations=stations,
                settings=cfg,
                cache_root=cache_root,
                force_refresh=force_refresh,
            )
            if res["status"] == "cached":
                n_cached += 1
            else:
                n_processed += 1
                if int(res["valid_stations"]) == 0:
                    n_empty += 1

            done = offset + 1
            if done == total_days or (res["status"] == "processed" and (n_processed % 15 == 0 or done <= 5)):
                elapsed = time.perf_counter() - t0
                rate = n_processed / max(elapsed, 0.1)
                logger.info(
                    "[%d/%d] %s | procesados=%d (vacíos=%d) | cacheados=%d | %.2f días/s | válido=%s sta (%s KB)",
                    done,
                    total_days,
                    day.isoformat(),
                    n_processed,
                    n_empty,
                    n_cached,
                    rate,
                    res["valid_stations"],
                    res.get("kb", "-"),
                )

    return {
        "total_days": total_days,
        "processed": n_processed,
        "cached": n_cached,
        "empty": n_empty,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Descarga y pre-procesamiento diario IPOC BHZ en memoria.")
    parser.add_argument("--start-date", type=str, default=None, help="Fecha inicio YYYY-MM-DD (default: piloto).")
    parser.add_argument("--end-date", type=str, default=None, help="Fecha fin YYYY-MM-DD (default: piloto).")
    parser.add_argument("--force-refresh", action="store_true", help="Reprocesa días ya cacheados.")
    args = parser.parse_args()

    cfg = load_settings()
    an_cfg = cfg.signals.ambient_noise
    d_start = datetime.strptime(args.start_date or an_cfg.pilot_start_date, "%Y-%m-%d").date()
    d_end = datetime.strptime(args.end_date or an_cfg.pilot_end_date, "%Y-%m-%d").date()

    stats = fetch_date_range(d_start, d_end, settings=cfg, force_refresh=args.force_refresh)
    print(f"\n=== RESUMEN FETCH DIARIO ===\n{stats}")


if __name__ == "__main__":
    main()