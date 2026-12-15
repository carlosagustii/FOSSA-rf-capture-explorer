"""Seguimiento de la señal principal y ajuste de su curva Doppler.

Física en una línea: un emisor fijo en tierra visto desde un satélite LEO se recibe con
f(t) = f0 · (1 − v_radial(t)/c). Mientras el satélite se acerca la frecuencia está por encima de f0,
en el punto de máxima aproximación (TCA) es f0 y al alejarse queda por debajo: una "S" descendente.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from src.data_io import Recording

C_LIGHT = 299_792_458.0  # m/s


def doppler_model(t, f0, a, tca, tau):
    """Paso rectilíneo a velocidad constante junto a un emisor fijo.

    f0  : frecuencia nominal del emisor (offset respecto a la central) [Hz]
    a   : desplazamiento Doppler máximo (asíntota, = fc·v/c) [Hz]
    tca : instante de máxima aproximación [s desde el inicio]
    tau : d_min / v -> anchura temporal de la "S" [s]; cuanto más lejos pasa el satélite, más suave
    """
    dt = t - tca
    return f0 - a * dt / np.sqrt(dt**2 + tau**2)


@dataclass
class DopplerTrack:
    track: pd.DataFrame        # una fila por trama: tiempo, frecuencia medida, SNR, si se usa en el ajuste
    params: dict | None        # parámetros del ajuste (None si no hay puntos suficientes)
    measured_excursion_hz: float
    residual_rms_hz: float | None


def _parabolic_peak(row: np.ndarray, k: int) -> float:
    """Interpolación parabólica con los 3 bins del pico: resolución por debajo del bin."""
    if k <= 0 or k >= len(row) - 1:
        return float(k)
    y0, y1, y2 = row[k - 1], row[k], row[k + 1]
    den = y0 - 2 * y1 + y2
    delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return k + float(np.clip(delta, -0.5, 0.5))


def track_signal(
    rec: Recording,
    snr_db: np.ndarray,
    seed_time,
    seed_freq_mhz: float,
    window_bins: int = 6,
    min_snr_db: float = 6.0,
) -> DopplerTrack:
    """Sigue el pico de la señal trama a trama, hacia delante y hacia atrás desde una semilla.

    En cada trama solo se busca en ±window_bins alrededor de la última posición fiable,
    así el seguimiento no salta a otra señal. Si la SNR cae (desvanecimiento), se mantiene
    la ventana donde estaba hasta que la señal reaparece.
    """
    n_t, n_f = snr_db.shape
    i_seed = int(np.argmin(np.abs(rec.times - pd.Timestamp(seed_time))))
    j_seed = int(np.argmin(np.abs(rec.freq_hz / 1e6 - seed_freq_mhz)))

    freq = np.full(n_t, np.nan)
    snr = np.full(n_t, np.nan)
    for step in (1, -1):                       # hacia delante y hacia atrás
        i, j = i_seed, j_seed
        while 0 <= i < n_t:
            lo, hi = max(j - window_bins, 0), min(j + window_bins + 1, n_f)
            k = lo + int(np.argmax(snr_db[i, lo:hi]))
            freq[i] = rec.offset_hz[0] + _parabolic_peak(snr_db[i], k) * rec.bin_hz
            snr[i] = snr_db[i, k]
            if snr[i] > min_snr_db / 2:        # solo se mueve la ventana con detecciones razonables
                j = k
            i += step

    t_s = (rec.times - rec.times[0]).total_seconds().to_numpy()
    used = snr > min_snr_db
    track = pd.DataFrame({"time_utc": rec.times, "t_s": t_s, "offset_hz": freq, "snr_db": snr, "used": used})

    excursion = float(np.ptp(freq[used])) if used.sum() > 1 else 0.0
    params, rms = None, None
    if used.sum() >= 10:
        f_u = freq[used]
        p0 = [np.median(f_u), max(np.ptp(f_u) / 2, 1e3), t_s[used][np.argmax(np.abs(np.gradient(f_u)))], 60.0]
        try:
            p, cov = curve_fit(doppler_model, t_s[used], f_u, p0=p0, maxfev=20000)
            err = np.sqrt(np.diag(cov))
            rms = float(np.std(f_u - doppler_model(t_s[used], *p)))
            params = {
                "f0_offset_hz": p[0], "f0_offset_err_hz": err[0],
                "max_shift_hz": abs(p[1]), "max_shift_err_hz": err[1],
                "tca_s": p[2], "tca_err_s": err[2],
                "tau_s": abs(p[3]), "tau_err_s": err[3],
                "tca_utc": rec.times[0] + pd.Timedelta(seconds=float(p[2])),
                # Pendiente máxima (en el TCA): a/tau. Útil para comparar con otros pasos.
                "max_rate_hz_s": abs(p[1]) / abs(p[3]),
            }
        except RuntimeError:
            pass  # el ajuste no converge: se muestra solo la medida
    track["model_hz"] = doppler_model(t_s, *[params[k] for k in ("f0_offset_hz", "max_shift_hz", "tca_s", "tau_s")]) if params else np.nan
    return DopplerTrack(track=track, params=params, measured_excursion_hz=excursion, residual_rms_hz=rms)


def implied_speed_ms(max_shift_hz: float, carrier_hz: float) -> float:
    """Velocidad radial máxima implícita: v = c·Δf/f. Debe salir ~7 km/s para un LEO."""
    return C_LIGHT * max_shift_hz / carrier_hz
