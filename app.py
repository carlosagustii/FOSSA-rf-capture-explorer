"""App Streamlit para visualizar y validar una captura RF de un satélite FOSSA."""

from pathlib import Path

import numpy as np
import pandas as pd

import streamlit as st

from src.data_io import load_recording, summary
from src.detection import detect, estimate_noise
from src.doppler import implied_speed_ms, track_signal
from src.plots import (
    STATUS_COLORS, add_carrier_lines, add_detection_boxes, add_track, carrier_snr_bars, carrier_zoom,
    color_limits, doppler_curve, noise_profile, waterfall,
)
from src.mapping import build_map, emitter_geometry, mirror_pairs
from src.report import build_report, report_filename, to_csv
from src.orbit import doppler_candidates, ground_speed_kms, ground_track, speed_kms
from src.validation import validate_carriers
from streamlit_folium import st_folium

DATA_DIR = Path(__file__).parent
DEFAULT_FFT = DATA_DIR / "00000028.fft"
DEFAULT_JSON = DATA_DIR / "signal.json"

st.set_page_config(page_title="FOSSA RF capture explorer", layout="wide")
st.title("FOSSA RF capture explorer")
st.caption("Visualización de la grabación y validación de las detecciones del JSON frente al espectro real.")


@st.cache_data
def get_recording(fft_bytes: bytes, json_bytes: bytes):
    # Se cachea por contenido para no releer el fichero en cada interacción.
    return load_recording(fft_bytes, json_bytes)


# --- Carga de ficheros: por defecto los del repo, opcionalmente subidos ---
with st.sidebar:
    st.header("Datos")
    up_fft = st.file_uploader("Fichero .fft", type=["fft"])
    up_json = st.file_uploader("Metadatos .json", type=["json"])

fft_bytes = up_fft.getvalue() if up_fft else DEFAULT_FFT.read_bytes()
json_bytes = up_json.getvalue() if up_json else DEFAULT_JSON.read_bytes()
rec = get_recording(fft_bytes, json_bytes)


@st.cache_data
def get_noise(fft_bytes: bytes, json_bytes: bytes):
    # El modelo de ruido solo depende de los datos: se calcula una vez por fichero.
    return estimate_noise(get_recording(fft_bytes, json_bytes))


noise = get_noise(fft_bytes, json_bytes)

# --- 1. Resumen de la captura ---
st.header("1. Resumen de la captura")
info = summary(rec)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Satélite", info["Satélite"])
c2.metric("Frecuencia central", f"{info['Frecuencia central [MHz]']:.3f} MHz")
c3.metric("Ancho de banda", f"{info['Ancho de banda [MHz]']:.1f} MHz")
c4.metric("Inicio (UTC)", info["Inicio (UTC)"][11:])

with st.expander("Todos los metadatos"):
    st.table({k: str(v) for k, v in info.items()})
    st.code(rec.meta["tle"]["line1"] + "\n" + rec.meta["tle"]["line2"], language=None)

if info["Tramas en el .fft"] != info["Tramas esperadas (1 s/trama)"]:
    st.warning(
        f"El .fft tiene {info['Tramas en el .fft']} tramas, pero entre inicio y fin hay "
        f"{info['Duración según JSON [s]']:.0f} s (se esperarían {info['Tramas esperadas (1 s/trama)']} "
        f"tramas de 1 s). Supuesto: tramas repartidas uniformemente → periodo efectivo "
        f"{rec.frame_period_s:.3f} s/trama. Los tiempos absolutos tienen por tanto una "
        f"incertidumbre de hasta ~{info['Duración según JSON [s]'] - info['Tramas en el .fft']:.0f} s."
    )

# --- 2. Waterfall ---
st.header("2. Waterfall")
st.caption(
    "Frecuencia absoluta en X, tiempo UTC en Y (hacia abajo) y potencia en color. "
    "Arrastra para hacer zoom y haz doble clic para volver a la vista completa."
)

with st.sidebar:
    st.header("Waterfall")
    auto_min, auto_max = color_limits(rec.power_db)
    # Rango de color: por defecto percentiles 1-99.9 para que se vea el ruido y las señales débiles.
    zmin, zmax = st.slider(
        "Rango de color [dB]",
        min_value=float(rec.power_db.min().round()),
        max_value=float(rec.power_db.max().round()),
        value=(round(auto_min, 1), round(auto_max, 1)),
        step=0.5,
    )
    colorscale = st.selectbox("Paleta", ["Viridis", "Inferno", "Turbo", "Greys"])

    st.header("Detección")
    threshold_db = st.slider("Umbral de SNR [dB]", 1.0, 20.0, 6.0, 0.5)
    st.caption(f"≈ {threshold_db / noise.sigma_db:.0f} σ del ruido (σ = {noise.sigma_db:.2f} dB)")
    min_frames = st.slider("Duración mínima [tramas]", 1, 30, 5)
    merge_frames = st.slider("Unir huecos de hasta [tramas]", 0, 30, 10)
    show_boxes = st.checkbox("Marcar detecciones en el waterfall", value=True)

    st.header("Seguimiento Doppler")
    track_snr = st.slider("SNR mínima para el seguimiento [dB]", 3.0, 15.0, 6.0, 0.5)
    show_track = st.checkbox("Pintar el modelo Doppler en el waterfall", value=True)

    st.header("Carriers del JSON")
    show_carriers = st.checkbox("Pintar carriers del JSON en el waterfall", value=True)

    st.header("Mapa")
    show_mirrors = st.checkbox("Mostrar posiciones espejo (ambigüedad I/D)", value=True)
    show_candidates = st.checkbox("Mostrar estimación propia de la señal principal", value=True)

detections, det_mask = detect(rec, noise.snr_db, threshold_db, min_frames=min_frames, merge_frames=merge_frames)

# Señal principal = la detección más fuerte que no sea una imagen IQ.
candidates = detections[detections["note"] == ""] if not detections.empty else detections
main = candidates.iloc[0] if not candidates.empty else None
doppler = (
    track_signal(rec, noise.snr_db, main.t_peak_utc, main.f_peak_mhz, min_snr_db=track_snr)
    if main is not None else None
)
fc = rec.meta["center_frequency_hz"]
validation = validate_carriers(rec, noise, detections, threshold_db)

fig_wf = waterfall(rec, zmin, zmax, colorscale)
if show_boxes and not detections.empty:
    add_detection_boxes(fig_wf, detections, rec)
if show_track and doppler is not None:
    add_track(fig_wf, doppler.track, fc)
if show_carriers and not validation.empty:
    add_carrier_lines(fig_wf, validation, rec)
st.plotly_chart(fig_wf, width="stretch")

# --- 3. Suelo de ruido y detecciones ---
st.header("3. Suelo de ruido y detección automática")
st.markdown(
    "El suelo se modela como **perfil por bin** (mediana en el tiempo → forma del filtro del receptor) "
    "**+ desplazamiento por trama** (mediana en frecuencia → franjas horizontales). "
    "La SNR de cada píxel es su potencia menos ese suelo. Los píxeles por encima del umbral se agrupan "
    "en detecciones con componentes conexas (`scipy.ndimage.label`); el pico de DC (fuga del oscilador local) se excluye."
)
# Subida del suelo en los extremos de la banda (caída del filtro / ganancia no plana del receptor).
abs_off = np.abs(rec.offset_hz)
bw = rec.meta["rf_bandwidth_hz"]
edge_db = float(np.median(noise.profile_db[abs_off > 0.45 * bw]))
center_db = float(np.median(noise.profile_db[(abs_off > 10e3) & (abs_off < 0.425 * bw)]))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Suelo de ruido",f"{np.median(noise.floor_db):.1f} dB")
c2.metric("σ del ruido", f"{noise.sigma_db:.2f} dB")
c3.metric(
    "Suelo en bordes (|Δf| > 900 kHz)",
    f"{edge_db - center_db:+.1f} dB",
)
c4.metric("Detecciones", len(detections))
st.plotly_chart(noise_profile(rec, noise.profile_db), width="stretch")

if detections.empty:
    st.info("No hay detecciones con estos parámetros. Prueba a bajar el umbral.")
else:
    st.dataframe(
        detections.drop(columns=["_label"]),
        hide_index=True,
        width="stretch",
        column_config={
            "t_start_utc": st.column_config.DatetimeColumn("Inicio", format="HH:mm:ss"),
            "t_end_utc": st.column_config.DatetimeColumn("Fin", format="HH:mm:ss"),
            "t_peak_utc": st.column_config.DatetimeColumn("t pico", format="HH:mm:ss"),
        },
    )

# --- 4. Curva Doppler de la señal principal ---
st.header("4. Curva Doppler de la señal principal")
st.markdown(
    "Un emisor fijo en tierra se recibe desde un LEO con una frecuencia que **baja** a lo largo del paso: "
    "por encima de la nominal mientras el satélite se acerca, igual en el punto de máxima aproximación (TCA) "
    "y por debajo al alejarse. Se sigue el pico trama a trama (con interpolación parabólica) y se ajusta "
    "el modelo de paso rectilíneo `f(t) = f0 − A·(t−TCA)/√((t−TCA)² + τ²)`."
)
if doppler is None:
    st.info("No hay ninguna detección que seguir. Baja el umbral de detección.")
else:
    st.caption(f"Semilla: D{int(main.det_id)} (pico {main.peak_snr_db} dB en {main.f_peak_mhz:.4f} MHz).")
    pr = doppler.params
    c1, c2, c3 = st.columns(3)
    c1.metric("Excursión medida", f"{doppler.measured_excursion_hz / 1e3:.1f} kHz")
    if pr:
        json_exc = rec.meta.get("doppler_geolocation", {}).get("pass_excursion_hz")
        c2.metric("Excursión del modelo (2A)", f"{2 * pr['max_shift_hz'] / 1e3:.1f} kHz",
                  delta=f"{(2 * pr['max_shift_hz'] - json_exc) / 1e3:+.1f} kHz vs JSON" if json_exc else None,
                  delta_color="off")
        c3.metric("Frecuencia nominal f0", f"{(fc + pr['f0_offset_hz']) / 1e6:.5f} MHz")
        c4, c5, c6 = st.columns(3)
        c4.metric("TCA", pr["tca_utc"].strftime("%H:%M:%S") + " UTC")
        c5.metric("Desplazamiento máx. A", f"± {pr['max_shift_hz'] / 1e3:.1f} kHz")
        c6.metric("Velocidad radial implícita", f"{implied_speed_ms(pr['max_shift_hz'], fc + pr['f0_offset_hz']) / 1e3:.2f} km/s")
        st.caption(
            f"Residuo RMS del ajuste: {doppler.residual_rms_hz:.0f} Hz ({doppler.residual_rms_hz / rec.bin_hz:.2f} bins) · "
            f"τ = {pr['tau_s']:.0f} s · pendiente máx. {pr['max_rate_hz_s']:.0f} Hz/s · "
            f"{int(doppler.track['used'].sum())} tramas usadas."
        )
    else:
        st.warning("No hay suficientes tramas con SNR para ajustar el modelo.")
    st.plotly_chart(doppler_curve(doppler.track, fc), width="stretch")

# --- 5. Validación de las carriers del JSON ---
st.header("5. Validación de las carriers del JSON")
st.markdown(
    "Para cada carrier se comprueba si hay energía real en su frecuencia (±1 bin), con dos medidas:\n"
    "- **Exceso continuo**: el bin frente a sus vecinos en el espectro promedio. Detecta portadoras permanentes, "
    "que el suelo por bin absorbería.\n"
    "- **SNR p95 por trama**: lo que supera la señal el 5 % del tiempo. Detecta ráfagas (OOK, tramas cortas).\n\n"
    "La **SNR ingenua** (frente a un único suelo global) se muestra solo para comparar: en los bordes de la banda "
    "da 1–2 dB por la forma del filtro del receptor, no por una señal.\n\n"
    "**Confirmed**: solapa con una detección propia o exceso continuo ≥ 1 dB · "
    "**Marginal**: exceso continuo significativo (z ≥ 5) pero débil · **Not confirmed**: sin energía medible."
)
if validation.empty:
    st.info("El JSON no contiene carriers.")
else:
    counts = validation["status"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Carriers en el JSON", len(validation))
    c2.metric("Confirmed", int(counts.get("Confirmed", 0)))
    c3.metric("Marginal", int(counts.get("Marginal", 0)))
    c4.metric("Not confirmed", int(counts.get("Not confirmed", 0)))

    n_tca_out = int(validation["flags"].str.contains("TCA outside").sum())
    n_geo = int(validation["has_geoloc"].sum())
    n_same = int(validation["flags"].str.contains("same site").sum())
    st.warning(
        f"**Coherencia de metadatos:** {n_tca_out} de {len(validation)} carriers tienen el TCA fuera de la grabación "
        f"(0–{(rec.times[-1] - rec.times[0]).total_seconds():.0f} s). "
        f"{n_same} de las {n_geo} geolocalizaciones caen en el mismo punto (< 50 km entre sí). "
        f"La señal más fuerte de la grabación (paso 4) no aparece en la lista."
    )

    st.plotly_chart(carrier_snr_bars(validation), width="stretch")

    def _color_status(v):
        return f"color: {STATUS_COLORS.get(v, '')}; font-weight: bold"

    # El Styler ignora el redondeo del DataFrame: se fija el formato de cada columna numérica.
    fmt = {"freq_mhz": "{:.6f}", "offset_khz": "{:.1f}", "json_confidence": "{:.3f}", "tca_s": "{:.1f}",
           "lat": "{:.4f}", "lon": "{:.4f}", "error_km": "{:.1f}", "steady_z": "{:.1f}",
           "frac_frames_above_thr": "{:.3f}"}
    fmt |= {c: "{:.2f}" for c in ("steady_excess_db", "burst_p95_snr_db", "naive_snr_db")}
    st.dataframe(
        validation.drop(columns=["has_geoloc"])
        .style.map(_color_status, subset=["status"])
        .format(fmt, na_rep="—"),
        hide_index=True,
        width="stretch",
    )

    sel = st.selectbox(
        "Ver el espectro alrededor de una carrier",
        validation["id"],
        index=int(validation["steady_z"].idxmax()),
        format_func=lambda i: f"C{i} — {validation.set_index('id').at[i, 'status']}",
    )
    row = next(validation[validation["id"] == sel].itertuples())
    st.plotly_chart(carrier_zoom(rec, noise.profile_db, row), width="stretch")

# --- 6. Mapa de emisores ---
st.header("6. Mapa de emisores")


@st.cache_data
def get_track(json_bytes: bytes):
    # Traza ±15 min alrededor de la grabación (los TCA del JSON caen fuera de ella).
    m = get_recording(fft_bytes, json_bytes).meta
    t0, t1 = pd.Timestamp(m["timestamp_start"]), pd.Timestamp(m["timestamp_end"])
    return ground_track(m, t0 - pd.Timedelta(minutes=15), t1 + pd.Timedelta(minutes=15), step_s=2)


track = get_track(json_bytes)
geo = emitter_geometry(validation, track, rec.meta)
pairs = mirror_pairs(geo, validation)

st.error(
    "**Ambigüedad izquierda/derecha.** Con un solo satélite, el Doppler depende de la distancia a la traza "
    "pero no del lado: cada solución tiene una gemela simétrica al otro lado de la línea azul. "
    f"Las {int(validation['has_geoloc'].sum())} geolocalizaciones del JSON están marcadas como ambiguas; "
    "ninguna debería reportarse sin una segunda pasada o un segundo satélite."
)

if not geo.empty:
    n_bad = int((geo["tca_mismatch_s"].abs() > 60).sum())
    lines = [
        f"- **{n_bad} de {len(geo)}** emisores tienen un `closest_approach_utc` que difiere más de 60 s "
        f"del que da la órbita (TLE) para su propia posición."
    ]
    if pairs:
        # Agrupa: empieza por el emisor cuyo espejo coincide con más emisores y no repite los ya citados.
        shown, groups = set(), []
        for a, bs in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
            if a in shown:
                continue
            groups.append(f"C{a} ↔ " + ", ".join(f"C{b}" for b in bs))
            shown |= {a, *bs}
        lines.append("- Espejos: la posición reflejada de un emisor coincide con la de otro(s), es decir, "
                     "son la misma solución a ambos lados de la traza: " + "; ".join(groups) + ".")
    st.markdown("\n".join(lines))

candidates, cand_radius = None, None
if show_candidates and doppler is not None and doppler.params:
    pr = doppler.params
    candidates = doppler_candidates(track, pr["tca_utc"], pr["tau_s"], speed_kms(track))
    # Incertidumbre a lo largo de la traza: las tramas que faltan desplazan el TCA hasta ese tiempo.
    missing_s = (rec.times[-1] - rec.times[0]).total_seconds() - (len(rec.times) - 1) * float(rec.meta["fft_time_avg"])
    cand_radius = missing_s * ground_speed_kms(track)
    st.markdown(
        f"**Señal principal (paso 4), estimación propia:** con τ = {pr['tau_s']:.0f} s el satélite pasó a "
        f"≈ {candidates[0]['slant_km']:.0f} km de ella ({candidates[0]['ground_km']:.0f} km en tierra) en el TCA "
        f"{pr['tca_utc']:%H:%M:%S} UTC. Dos soluciones posibles (moradas), una a cada lado. Es una aproximación de "
        f"orden de magnitud (modelo rectilíneo); el círculo de {cand_radius:.0f} km refleja la incertidumbre del TCA por las tramas que faltan."
    )

fmap = build_map(validation, geo, track, rec.times[0], rec.times[-1], candidates, cand_radius, show_mirrors)
st_folium(fmap, height=560, use_container_width=True, returned_objects=[])

if not geo.empty:
    with st.expander("Geometría de cada emisor geolocalizado"):
        st.dataframe(geo, hide_index=True, width="stretch",
                     column_config={c: st.column_config.DatetimeColumn(format="HH:mm:ss")
                                    for c in ("json_tca_utc", "tle_tca_utc")})

# --- 7. Exportar informe ---
st.header("7. Exportar informe")
st.markdown(
    "Una fila por señal: `own_detection` (detecciones de este análisis) o `json_carrier` (carriers del JSON con "
    "su validación). `measured_db` es la SNR de pico en las detecciones y el exceso sobre los bins vecinos en las "
    "carriers (`measured_metric` lo indica). El detalle completo de cada tipo está en los dos CSV separados. "
    "Refleja los parámetros actuales de la barra lateral."
)
report = build_report(rec, detections, validation, geo, doppler, int(main.det_id) if main is not None else None)
# Para mostrar: celdas que no aplican a ese tipo de fila como '—' en vez de 'None'
st.dataframe(
    report.style.format(
        {"freq_mhz": "{:.6f}", "offset_khz": "{:.1f}", "measured_db": "{:.2f}", "json_confidence": "{:.3f}",
         "lat": "{:.4f}", "lon": "{:.4f}", "error_km": "{:.1f}"},
        na_rep="—",
    ),
    hide_index=True,
    width="stretch",
)

csv_format = st.radio(
    "Formato del CSV",
    ["Excel (configuración española: ';' y coma decimal)", "Estándar (',' y punto decimal: pandas, Python, BI)"],
    horizontal=True,
)
excel_es = csv_format.startswith("Excel")
detail_val = validation.merge(geo, on="id", how="left") if not geo.empty else validation

c1, c2, c3 = st.columns(3)
c1.download_button("Informe completo (CSV)", to_csv(report, excel_es), report_filename(rec, "report"),
                   mime="text/csv", type="primary", width="stretch")
c2.download_button("Detecciones propias (CSV)", to_csv(detections.drop(columns=["_label"], errors="ignore"), excel_es),
                   report_filename(rec, "detections"), mime="text/csv", width="stretch")
c3.download_button("Validación JSON (CSV)", to_csv(detail_val.drop(columns=["has_geoloc"], errors="ignore"), excel_es),
                   report_filename(rec, "json_validation"), mime="text/csv", width="stretch")
