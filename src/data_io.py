"""Lectura de los dos ficheros de la captura: el espectrograma (.fft) y los metadatos (signal.json)."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Recording:
    """Todo lo necesario para trabajar con la captura, ya con ejes físicos."""

    power_db: np.ndarray      # matriz (n_tramas, n_bins) de potencia en dB
    freq_hz: np.ndarray       # frecuencia absoluta de cada bin [Hz]
    offset_hz: np.ndarray     # desplazamiento de cada bin respecto a la central [Hz]
    times: pd.DatetimeIndex   # instante UTC asignado a cada trama
    meta: dict                # JSON completo

    @property
    def bin_hz(self) -> float:
        """Resolución en frecuencia (ancho de un bin)."""
        return float(self.offset_hz[1] - self.offset_hz[0])

    @property
    def frame_period_s(self) -> float:
        """Separación real entre tramas (puede no ser 1 s, ver load_recording)."""
        return float((self.times[-1] - self.times[0]).total_seconds() / (len(self.times) - 1))


def load_meta(source) -> dict:
    """Carga signal.json desde una ruta o desde un fichero subido (bytes)."""
    if isinstance(source, (bytes, bytearray)):
        return json.loads(source.decode("utf-8"))
    with open(source, encoding="utf-8") as fh:
        return json.load(fh)


def load_fft(source, n_bins: int) -> np.ndarray:
    """Lee el .fft: float32 little-endian, tramas de n_bins valores en dB."""
    if isinstance(source, (bytes, bytearray)):
        raw = np.frombuffer(source, dtype="<f4")
    else:
        raw = np.fromfile(source, dtype="<f4")
    if raw.size % n_bins:
        raise ValueError(f"El fichero tiene {raw.size} muestras, que no es múltiplo de {n_bins} bins")
    return raw.reshape(-1, n_bins).astype(np.float64)


def load_recording(fft_source, meta_source) -> Recording:
    """Construye la grabación con ejes reales de frecuencia y tiempo."""
    meta = load_meta(meta_source)
    n_bins = 2 ** int(meta["fft_order"])          # fft_order=10 -> 1024 bins
    power = load_fft(fft_source, n_bins)

    # Eje de frecuencia: el espectro está centrado (fftshift), el bin n_bins/2 es DC.
    fs = float(meta["fft_sample_rate_hz"])
    offset = (np.arange(n_bins) - n_bins // 2) * fs / n_bins
    freq = float(meta["center_frequency_hz"]) + offset

    # Eje de tiempo: el JSON da inicio y fin, pero hay menos tramas que segundos.
    # Supuesto: las tramas están repartidas uniformemente entre inicio y fin
    # (periodo real = duración / (n_tramas - 1)). Se avisa de ello en la app.
    t0 = pd.Timestamp(meta["timestamp_start"])
    t1 = pd.Timestamp(meta["timestamp_end"])
    times = pd.date_range(t0, t1, periods=power.shape[0])

    return Recording(power_db=power, freq_hz=freq, offset_hz=offset, times=times, meta=meta)


def summary(rec: Recording) -> dict:
    """Resumen legible de la captura para mostrar en la cabecera de la app."""
    m = rec.meta
    t0 = pd.Timestamp(m["timestamp_start"])
    t1 = pd.Timestamp(m["timestamp_end"])
    duration = (t1 - t0).total_seconds()
    carriers = m.get("doppler_geolocation", {}).get("carriers", [])
    return {
        "Satélite": m["sat_id"],
        "Inicio (UTC)": t0.strftime("%Y-%m-%d %H:%M:%S"),
        "Fin (UTC)": t1.strftime("%Y-%m-%d %H:%M:%S"),
        "Duración según JSON [s]": round(duration, 1),
        "Tramas en el .fft": rec.power_db.shape[0],
        "Tramas esperadas (1 s/trama)": int(round(duration / float(m["fft_time_avg"]))),
        "Frecuencia central [MHz]": m["center_frequency_hz"] / 1e6,
        "Ancho de banda [MHz]": m["rf_bandwidth_hz"] / 1e6,
        "Resolución [kHz/bin]": round(rec.bin_hz / 1e3, 3),
        "Ventana FFT": m.get("fft_window", "?"),
        "Carriers en el JSON": len(carriers),
        "Carriers con geolocalización": sum(1 for c in carriers if "emitter" in c),
    }
