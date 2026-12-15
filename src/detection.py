"""Suelo de ruido, SNR por píxel y detección automática de señales en el waterfall."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from src.data_io import Recording


@dataclass
class NoiseModel:
    floor_db: np.ndarray     # suelo estimado para cada píxel (n_tramas, n_bins)
    profile_db: np.ndarray   # forma del suelo en frecuencia (n_bins,) -> filtro del receptor
    frame_offset_db: np.ndarray  # variación lenta del suelo en el tiempo (n_tramas,)
    snr_db: np.ndarray       # potencia menos suelo = SNR de cada píxel [dB]
    sigma_db: float          # dispersión del ruido (desviación robusta) en dB


def estimate_noise(rec: Recording) -> NoiseModel:
    """Modelo del suelo: perfil por bin + desplazamiento por trama, ambos con medianas.

    La mediana es robusta: una señal que ocupa pocos bins (o poco tiempo) no la mueve,
    así que el suelo representa el ruido y no las señales.
    """
    p = rec.power_db
    profile = np.median(p, axis=0)                  # forma en frecuencia (bordes ~1.8 dB más altos)
    offset = np.median(p - profile, axis=1)         # franjas horizontales (ganancia/temperatura)
    floor = profile[None, :] + offset[:, None]
    snr = p - floor
    # Dispersión robusta: MAD escalada (equivale a la desviación típica si el ruido fuera gaussiano)
    sigma = float(1.4826 * np.median(np.abs(snr - np.median(snr))))
    return NoiseModel(floor_db=floor, profile_db=profile, frame_offset_db=offset, snr_db=snr, sigma_db=sigma)


def dc_mask(rec: Recording, half_width_bins: int = 3) -> np.ndarray:
    """Bins alrededor de DC: el pico central es un artefacto del receptor (fuga de LO), no una señal."""
    n = len(rec.offset_hz)
    mask = np.zeros(n, dtype=bool)
    mask[n // 2 - half_width_bins: n // 2 + half_width_bins + 1] = True
    return mask


def detect(
    rec: Recording,
    snr_db: np.ndarray,
    threshold_db: float,
    min_frames: int = 5,
    merge_bins: int = 2,
    merge_frames: int = 10,
    exclude_dc: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Detecta regiones del waterfall por encima del umbral y las resume en una tabla.

    1. Umbral: píxeles con SNR > threshold_db.
    2. Cierre morfológico: une fragmentos separados por pocos bins (merge_bins) o pocas tramas
       (merge_frames), para que una señal con desvanecimientos o bandas laterales cuente como una sola.
    3. Componentes conexas (scipy.ndimage.label): cada grupo de píxeles contiguos es una detección.
    4. Se descartan las que duran menos de min_frames tramas (picos de ruido aislados).
    """
    mask = snr_db > threshold_db
    if exclude_dc:
        mask[:, dc_mask(rec)] = False
    if merge_bins > 0 or merge_frames > 0:
        mask = ndimage.binary_closing(mask, structure=np.ones((2 * merge_frames + 1, 2 * merge_bins + 1), dtype=bool))
    labels, n = ndimage.label(mask)

    rows = []
    keep = np.zeros(n + 1, dtype=bool)
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        t_sl, f_sl = sl
        n_frames = t_sl.stop - t_sl.start
        if n_frames < min_frames:
            continue
        keep[k] = True
        region = labels[sl] == k
        snr_reg = np.where(region, snr_db[sl], -np.inf)
        # Frecuencia de pico en cada trama de la detección -> permite ver si deriva (Doppler)
        peak_bins = f_sl.start + snr_reg.argmax(axis=1)
        valid = np.isfinite(snr_reg.max(axis=1))
        peak_off = rec.offset_hz[peak_bins[valid]]
        it, jf = np.unravel_index(np.argmax(snr_reg), snr_reg.shape)
        drift = float(peak_off.max() - peak_off.min())
        rows.append(
            {
                "det_id": len(rows) + 1,
                "t_start_utc": rec.times[t_sl.start],
                "t_end_utc": rec.times[t_sl.stop - 1],
                "duration_s": round(n_frames * rec.frame_period_s, 1),
                "f_min_offset_khz": round(rec.offset_hz[f_sl.start] / 1e3, 1),
                "f_max_offset_khz": round(rec.offset_hz[f_sl.stop - 1] / 1e3, 1),
                "f_peak_mhz": round(rec.freq_hz[f_sl.start + jf] / 1e6, 6),
                "t_peak_utc": rec.times[t_sl.start + it],
                "peak_snr_db": round(float(snr_reg[it, jf]), 1),
                "median_snr_db": round(float(np.median(snr_db[sl][region])), 1),
                "drift_khz": round(drift / 1e3, 1),
                # Si el pico se mueve más de ~3 bins, la señal deriva en frecuencia (p. ej. Doppler)
                "type": "drifting" if drift > 3 * rec.bin_hz else "stationary",
                "_label": k,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("peak_snr_db", ascending=False).reset_index(drop=True)
        df["det_id"] = np.arange(1, len(df) + 1)
        df["note"] = flag_iq_images(df)
    det_mask = keep[labels]   # máscara solo con las detecciones que sobreviven
    return df, det_mask


def flag_iq_images(df: pd.DataFrame, min_ratio_db: float = 10.0, tol_khz: float = 4.0) -> list[str]:
    """Marca detecciones que son la imagen espejo (−f) de otra más fuerte.

    Un desequilibrio de ganancia/fase entre las ramas I y Q del receptor crea una copia
    atenuada de cada señal en la frecuencia simétrica respecto a DC. No es un emisor real.
    Criterio: se solapa en el tiempo con una detección ≥ min_ratio_db más fuerte cuyo rango de
    frecuencias, reflejado (f -> −f), coincide con el suyo.
    """
    notes = []
    for b in df.itertuples():
        note = ""
        for a in df.itertuples():
            if a.det_id == b.det_id or a.peak_snr_db - b.peak_snr_db < min_ratio_db:
                continue
            overlap_t = a.t_start_utc <= b.t_end_utc and b.t_start_utc <= a.t_end_utc
            mir_lo, mir_hi = -b.f_max_offset_khz, -b.f_min_offset_khz
            overlap_f = mir_lo <= a.f_max_offset_khz + tol_khz and a.f_min_offset_khz - tol_khz <= mir_hi
            if overlap_t and overlap_f:
                note = f"probable IQ image of D{a.det_id}"
                break
        notes.append(note)
    return notes
