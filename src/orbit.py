"""Órbita del satélite a partir del TLE (sgp4) y geometría básica emisor-satélite.

Aproximaciones (suficientes para visualizar y para comprobaciones de coherencia, no para geolocalizar con precisión):
- Rotación TEME -> ECEF solo con GMST (se ignoran nutación y movimiento del polo: error de decenas de metros).
- Tierra esférica de radio 6371 km.
"""

import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday

EARTH_RADIUS_KM = 6371.0


def _gmst_rad(jd: float, fr: float) -> float:
    """Tiempo sidéreo medio de Greenwich (IAU 1982): ángulo de rotación de la Tierra."""
    t = ((jd - 2451545.0) + fr) / 36525.0
    sec = 67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t**2 - 6.2e-6 * t**3
    return np.radians((sec % 86400) / 240.0)


def ground_track(meta: dict, start, end, step_s: float = 5.0) -> pd.DataFrame:
    """Posición del satélite (ECEF, lat, lon, altura) entre start y end."""
    sat = Satrec.twoline2rv(meta["tle"]["line1"], meta["tle"]["line2"])
    rows = []
    for t in pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{step_s}s"):
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        err, r, _ = sat.sgp4(jd, fr)
        if err:
            continue
        g = _gmst_rad(jd, fr)
        # TEME (inercial) -> ECEF (gira con la Tierra)
        x = r[0] * np.cos(g) + r[1] * np.sin(g)
        y = -r[0] * np.sin(g) + r[1] * np.cos(g)
        z = r[2]
        rows.append({
            "time_utc": t, "x": x, "y": y, "z": z,
            "lat": np.degrees(np.arctan2(z, np.hypot(x, y))),
            "lon": np.degrees(np.arctan2(y, x)),
            "alt_km": np.sqrt(x * x + y * y + z * z) - EARTH_RADIUS_KM,
        })
    return pd.DataFrame(rows)


def to_ecef(lat, lon, r=EARTH_RADIUS_KM):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)])


def closest_approach(track: pd.DataFrame, lat: float, lon: float) -> dict:
    """Instante en que el satélite pasa más cerca de un punto en tierra (TCA geométrico)."""
    p = to_ecef(lat, lon)
    d = np.sqrt((track["x"] - p[0]) ** 2 + (track["y"] - p[1]) ** 2 + (track["z"] - p[2]) ** 2)
    i = int(np.argmin(d))
    return {"tca_utc": track["time_utc"].iloc[i], "slant_km": float(d.iloc[i]),
            "at_edge": i in (0, len(track) - 1)}   # en un extremo -> el mínimo real está fuera del intervalo


def _local_xy(lat0, lon0, lat, lon):
    """Proyección plana local (km) alrededor de (lat0, lon0)."""
    kx = np.radians(1) * EARTH_RADIUS_KM * np.cos(np.radians(lat0))
    ky = np.radians(1) * EARTH_RADIUS_KM
    return (lon - lon0) * kx, (lat - lat0) * ky, kx, ky


def _cross_track_unit(track: pd.DataFrame, i: int):
    """Vector unitario perpendicular a la traza en el punto i (en km locales)."""
    j0, j1 = max(i - 1, 0), min(i + 1, len(track) - 1)
    lat0, lon0 = track["lat"].iloc[i], track["lon"].iloc[i]
    dx, dy, _, _ = _local_xy(lat0, lon0, track["lat"].iloc[j1], track["lon"].iloc[j1])
    bx, by, _, _ = _local_xy(lat0, lon0, track["lat"].iloc[j0], track["lon"].iloc[j0])
    ax, ay = dx - bx, dy - by
    norm = np.hypot(ax, ay)
    return -ay / norm, ax / norm   # perpendicular (a la izquierda del sentido de avance)


def mirror_point(track: pd.DataFrame, lat: float, lon: float) -> tuple[float, float]:
    """Solución simétrica al otro lado de la traza (ambigüedad izquierda/derecha), aproximada."""
    i = int(np.argmin((track["lat"] - lat) ** 2 + ((track["lon"] - lon) * np.cos(np.radians(lat))) ** 2))
    lat0, lon0 = track["lat"].iloc[i], track["lon"].iloc[i]
    ux, uy = _cross_track_unit(track, i)
    px, py, kx, ky = _local_xy(lat0, lon0, lat, lon)
    s = px * ux + py * uy          # distancia con signo a la traza
    mx, my = px - 2 * s * ux, py - 2 * s * uy
    return lat0 + my / ky, lon0 + mx / kx


def doppler_candidates(track: pd.DataFrame, tca_utc, tau_s: float, speed_kms: float) -> list[dict]:
    """Posiciones posibles del emisor a partir del ajuste Doppler (modelo rectilíneo).

    d_min (oblicua) = tau · v. Distancia en tierra ≈ √(d_min² − h²), a cada lado de la traza en el TCA.
    """
    i = int(np.argmin(np.abs((track["time_utc"] - pd.Timestamp(tca_utc)).dt.total_seconds())))
    lat0, lon0, h = track["lat"].iloc[i], track["lon"].iloc[i], track["alt_km"].iloc[i]
    d_slant = tau_s * speed_kms
    ground = float(np.sqrt(max(d_slant**2 - h**2, 0.0)))
    ux, uy = _cross_track_unit(track, i)
    _, _, kx, ky = _local_xy(lat0, lon0, lat0, lon0)
    out = []
    for side, sgn in (("left", 1), ("right", -1)):
        out.append({"side": side, "lat": lat0 + sgn * ground * uy / ky, "lon": lon0 + sgn * ground * ux / kx,
                    "ground_km": ground, "slant_km": d_slant, "subsat_lat": lat0, "subsat_lon": lon0})
    return out


def speed_kms(track: pd.DataFrame) -> float:
    """Velocidad del satélite respecto a la Tierra que gira (diferencias finitas en ECEF) [km/s].

    Es la que importa para el Doppler visto por un emisor fijo en tierra.
    """
    xyz = track[["x", "y", "z"]].to_numpy()
    dt = track["time_utc"].diff().dt.total_seconds().to_numpy()[1:]
    return float(np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt))


def ground_speed_kms(track: pd.DataFrame) -> float:
    """Velocidad del punto subsatélite sobre el suelo [km/s]."""
    h = float(track["alt_km"].median())
    return speed_kms(track) * EARTH_RADIUS_KM / (EARTH_RADIUS_KM + h)
