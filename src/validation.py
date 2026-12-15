"""Validación de las carriers del JSON contra el espectro real del .fft.

Para cada carrier se mide si de verdad hay energía en su frecuencia, de dos formas
complementarias, y se comprueba la coherencia de sus metadatos (TCA, geolocalización).
"""

import numpy as np
import pandas as pd

from src.data_io import Recording
from src.detection import NoiseModel

EARTH_RADIUS_KM = 6371.0


def steady_excess(profile_db: np.ndarray, half: int = 16, gap: int = 2) -> np.ndarray:
    """Exceso de cada bin del perfil sobre sus vecinos (±half bins, sin los ±gap más cercanos).

    Una portadora continua queda "absorbida" en el suelo por bin (mediana temporal), así que
    la SNR trama a trama no la ve. Comparando el bin con sus vecinos en frecuencia sí aparece.
    """
    n = len(profile_db)
    out = np.empty(n)
    for j in range(n):
        idx = np.r_[max(j - half, 0): max(j - gap, 0), min(j + gap + 1, n): min(j + half + 1, n)]
        out[j] = profile_db[j] - np.median(profile_db[idx])
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia sobre la esfera terrestre entre dos puntos [km]."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def validate_carriers(
    rec: Recording,
    noise: NoiseModel,
    detections: pd.DataFrame,
    threshold_db: float,
    marginal_z: float = 5.0,
    confirmed_steady_db: float = 1.0,
    same_site_km: float = 50.0,
) -> pd.DataFrame:
    """Tabla con una fila por carrier del JSON: medidas reales, estado y avisos.

    Estado:
      - Confirmed:      solapa con una detección propia, o su exceso continuo es ≥ confirmed_steady_db
      - Marginal:       exceso continuo estadísticamente significativo (z ≥ marginal_z) pero muy débil
      - Not confirmed:  no hay energía medible en esa frecuencia
    """
    carriers = rec.meta.get("doppler_geolocation", {}).get("carriers", [])
    n_bins = len(rec.offset_hz)
    duration_s = (rec.times[-1] - rec.times[0]).total_seconds()

    # Escala de ruido de cada medida, estimada sobre toda la banda (robusta: MAD)
    excess = steady_excess(noise.profile_db)
    away_dc = np.abs(rec.offset_hz) > 20e3
    excess_sigma = 1.4826 * np.median(np.abs(excess[away_dc] - np.median(excess[away_dc])))
    p95 = np.percentile(noise.snr_db, 95, axis=0)       # nivel que la señal supera el 5 % del tiempo
    global_floor = np.median(noise.profile_db)           # suelo "ingenuo": un único valor para toda la banda

    rows = []
    for c in carriers:
        j = int(round(c["freq_offset_hz"] / rec.bin_hz)) + n_bins // 2
        win = slice(max(j - 1, 0), min(j + 2, n_bins))   # ±1 bin: tolerancia de cuantización
        steady_db = float(excess[win].max())
        steady_z = steady_db / excess_sigma
        burst_db = float(p95[win].max())
        frac_above = float((noise.snr_db[:, win].max(axis=1) > threshold_db).mean())
        naive_db = float(noise.profile_db[j] - global_floor)

        # ¿Coincide con alguna detección propia (con ±2 bins de margen)?
        hit = ""
        if not detections.empty:
            tol = 2 * rec.bin_hz / 1e3
            f_khz = c["freq_offset_hz"] / 1e3
            m = (detections["f_min_offset_khz"] - tol <= f_khz) & (f_khz <= detections["f_max_offset_khz"] + tol)
            if m.any():
                hit = ", ".join(f"D{d}" for d in detections.loc[m, "det_id"])

        if hit or steady_db >= confirmed_steady_db:
            status = "Confirmed"
        elif steady_z >= marginal_z:
            status = "Marginal"
        else:
            status = "Not confirmed"

        # Coherencia de metadatos
        flags = []
        if not 0 <= c["tca_s"] <= duration_s:
            flags.append(f"TCA outside recording ({c['tca_s']:+.0f} s)")
        em = c.get("emitter")
        if em and em.get("ambiguous_left_right"):
            flags.append("L/R ambiguous")

        rows.append({
            "id": c["id"],
            "freq_mhz": round(c["abs_freq_mhz"], 6),
            "offset_khz": round(c["freq_offset_hz"] / 1e3, 1),
            "json_confidence": c["confidence"],
            "modulation_json": c.get("modulation_fft", ""),
            "status": status,
            "steady_excess_db": round(steady_db, 2),
            "steady_z": round(steady_z, 1),
            "burst_p95_snr_db": round(burst_db, 2),
            "frac_frames_above_thr": round(frac_above, 3),
            "naive_snr_db": round(naive_db, 2),
            "matching_detection": hit,
            "tca_s": c["tca_s"],
            "has_geoloc": em is not None,
            "lat": em["lat"] if em else np.nan,
            "lon": em["lon"] if em else np.nan,
            "error_km": em["error_km"] if em else np.nan,
            "flags": flags,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Emisores "distintos" geolocalizados en el mismo sitio: sospechoso de artefacto del ajuste
    geo = df[df["has_geoloc"]]
    for i, r in geo.iterrows():
        d = haversine_km(r["lat"], r["lon"], geo["lat"].to_numpy(), geo["lon"].to_numpy())
        n_same = int((d < same_site_km).sum()) - 1
        if n_same > 0:
            df.at[i, "flags"] = df.at[i, "flags"] + [f"same site as {n_same} others (<{same_site_km:.0f} km)"]
    df["flags"] = df["flags"].apply(" | ".join)
    return df
