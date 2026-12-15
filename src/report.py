"""Informe exportable: detecciones propias + validación de las carriers del JSON en una sola tabla."""

import pandas as pd

from src.data_io import Recording

# Columnas del informe: solo las que tienen sentido para los dos tipos de fila.
# El detalle completo de cada tipo va en los CSV separados (detecciones / validación).
COLUMNS = [
    "source", "id", "status", "freq_mhz", "offset_khz",
    "measured_db", "measured_metric",
    "t_start_utc", "t_end_utc", "tca_utc", "tca_source",
    "json_confidence", "lat", "lon", "error_km", "notes",
]

# Separador dentro de 'notes': ni coma ni punto y coma, para no romper el CSV en ninguna configuración regional
NOTE_SEP = " | "


def _fmt_time(t) -> str | None:
    return None if pd.isna(t) else pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def build_report(rec: Recording, detections: pd.DataFrame, validation: pd.DataFrame,
                 geo: pd.DataFrame, doppler, main_det_id: int | None) -> pd.DataFrame:
    """Una fila por señal. source = 'own_detection' (de este análisis) o 'json_carrier' (del JSON)."""
    fc = rec.meta["center_frequency_hz"]
    rows = []

    # --- Detecciones propias ---
    for d in detections.itertuples():
        notes = [f"{d.type}, {d.f_min_offset_khz:+.1f} to {d.f_max_offset_khz:+.1f} kHz, drift {d.drift_khz:.1f} kHz"]
        if d.note:
            notes.append(d.note)
        row = {
            "source": "own_detection", "id": f"D{d.det_id}",
            "status": "IQ image" if d.note else "Detected",
            "freq_mhz": d.f_peak_mhz,
            "offset_khz": round((d.f_peak_mhz * 1e6 - fc) / 1e3, 1),
            "measured_db": d.peak_snr_db, "measured_metric": "peak SNR",
            "t_start_utc": _fmt_time(d.t_start_utc), "t_end_utc": _fmt_time(d.t_end_utc),
        }
        # La señal principal lleva el resumen del ajuste Doppler
        if main_det_id is not None and d.det_id == main_det_id and doppler is not None and doppler.params:
            p = doppler.params
            row.update({"tca_utc": _fmt_time(p["tca_utc"]), "tca_source": "Doppler fit"})
            notes.append(
                f"main signal: f0 {(fc + p['f0_offset_hz']) / 1e6:.6f} MHz, max shift ±{p['max_shift_hz'] / 1e3:.1f} kHz, "
                f"excursion measured {doppler.measured_excursion_hz / 1e3:.1f} kHz / model {2 * p['max_shift_hz'] / 1e3:.1f} kHz, "
                f"fit RMS {doppler.residual_rms_hz:.0f} Hz"
            )
        row["notes"] = NOTE_SEP.join(notes)
        rows.append(row)

    # --- Carriers del JSON ---
    geo_idx = geo.set_index("id") if not geo.empty else pd.DataFrame()
    for v in validation.itertuples():
        g = geo_idx.loc[v.id] if v.id in geo_idx.index else None
        notes = [f"{v.modulation_json} (JSON)", f"burst p95 SNR {v.burst_p95_snr_db:.2f} dB"]
        if v.flags:
            notes.append(v.flags)
        if g is not None:
            notes.append(f"JSON closest_approach {g.json_tca_utc:%H:%M:%S} (Δ {g.tca_mismatch_s:+.0f} s vs TLE)")
            notes.append(f"mirror {g.mirror_lat:.3f} {g.mirror_lon:.3f}")
        rows.append({
            "source": "json_carrier", "id": f"C{v.id}", "status": v.status,
            "freq_mhz": v.freq_mhz, "offset_khz": v.offset_khz,
            "measured_db": v.steady_excess_db, "measured_metric": "excess over neighbours",
            "json_confidence": v.json_confidence,
            "lat": v.lat, "lon": v.lon, "error_km": v.error_km,
            "tca_utc": _fmt_time(g.tle_tca_utc) if g is not None else None,
            "tca_source": "TLE geometry" if g is not None else None,
            "notes": NOTE_SEP.join(notes),
        })

    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def to_csv(df: pd.DataFrame, excel_es: bool) -> bytes:
    """CSV listo para descargar.

    excel_es=True: separador ';' y coma decimal, que es lo que espera Excel con configuración
    regional española (con ',' metería cada fila entera en una sola columna).
    excel_es=False: CSV estándar (',' y punto decimal), el que leen pandas, Python, BI, etc.
    utf-8-sig añade la marca BOM para que Excel muestre bien acentos y símbolos (Δ, ±).
    """
    if excel_es:
        return df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    return df.to_csv(index=False).encode("utf-8-sig")


def report_filename(rec: Recording, suffix: str) -> str:
    """Nombre de fichero con satélite y hora de inicio, p. ej. FO022_20260703T101412_report.csv"""
    t0 = pd.Timestamp(rec.meta["timestamp_start"]).strftime("%Y%m%dT%H%M%S")
    return f"{rec.meta['sat_id']}_{t0}_{suffix}.csv"
