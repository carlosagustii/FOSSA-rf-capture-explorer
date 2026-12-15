"""Figuras plotly de la app (waterfall y las que se añadan en pasos posteriores)."""

import numpy as np
import plotly.graph_objects as go

from src.data_io import Recording


def color_limits(power_db: np.ndarray, low_pct: float = 1, high_pct: float = 99.9) -> tuple[float, float]:
    """Límites de color por percentiles: evita que el pico de DC aplaste el contraste del ruido."""
    return float(np.percentile(power_db, low_pct)), float(np.percentile(power_db, high_pct))


def waterfall(rec: Recording, zmin: float, zmax: float, colorscale: str = "Viridis") -> go.Figure:
    """Waterfall: frecuencia absoluta [MHz] en X, tiempo UTC en Y (hacia abajo), potencia [dB] en color."""
    fig = go.Figure(
        go.Heatmap(
            z=rec.power_db,
            x=rec.freq_hz / 1e6,
            y=rec.times,
            zmin=zmin,
            zmax=zmax,
            colorscale=colorscale,
            colorbar=dict(title="dB"),
            # El tooltip enseña además el offset respecto a la central, útil para comparar con el JSON.
            customdata=np.broadcast_to(rec.offset_hz / 1e3, rec.power_db.shape),
            hovertemplate=(
                "f = %{x:.4f} MHz (%{customdata:+.1f} kHz)<br>"
                "t = %{y|%H:%M:%S} UTC<br>P = %{z:.1f} dB<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Frecuencia [MHz]",
        yaxis_title="Tiempo [UTC]",
        yaxis=dict(autorange="reversed", tickformat="%H:%M:%S"),  # tiempo hacia abajo, como en un receptor
        height=650,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def noise_profile(rec: Recording, profile_db: np.ndarray) -> go.Figure:
    """Perfil del suelo de ruido en frecuencia: deja ver la forma del filtro del receptor y el pico de DC."""
    fig = go.Figure(go.Scatter(x=rec.freq_hz / 1e6, y=profile_db, mode="lines", name="Suelo (mediana temporal)"))
    fig.update_layout(
        xaxis_title="Frecuencia [MHz]", yaxis_title="Suelo de ruido [dB]",
        height=280, margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def add_detection_boxes(fig: go.Figure, detections, rec: Recording, color: str = "red") -> go.Figure:
    """Dibuja un rectángulo (tiempo x frecuencia) y una etiqueta por cada detección sobre el waterfall."""
    half_bin = rec.bin_hz / 2e6
    f0 = rec.meta["center_frequency_hz"] / 1e6
    for d in detections.itertuples():
        x0 = f0 + d.f_min_offset_khz / 1e3 - half_bin
        x1 = f0 + d.f_max_offset_khz / 1e3 + half_bin
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=d.t_start_utc, y1=d.t_end_utc,
                      line=dict(color=color, width=2))
        fig.add_annotation(x=x1, y=d.t_start_utc, text=f"D{d.det_id}", showarrow=False,
                           xanchor="left", yanchor="top", font=dict(color=color, size=12))
    return fig


def doppler_curve(track, center_hz: float) -> go.Figure:
    """Frecuencia de la señal seguida frente al tiempo, con el modelo Doppler ajustado encima."""
    used = track[track["used"]]
    weak = track[~track["used"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=weak["time_utc"], y=(center_hz + weak["offset_hz"]) / 1e6, mode="markers", name="SNR baja (no se usa)",
        marker=dict(size=4, color="lightgray"),
    ))
    fig.add_trace(go.Scatter(
        x=used["time_utc"], y=(center_hz + used["offset_hz"]) / 1e6, mode="markers", name="Medida",
        marker=dict(size=5, color=used["snr_db"], colorscale="Viridis", colorbar=dict(title="SNR dB"), showscale=True),
        hovertemplate="%{x|%H:%M:%S}<br>%{y:.5f} MHz<extra></extra>",
    ))
    if track["model_hz"].notna().any():
        fig.add_trace(go.Scatter(
            x=track["time_utc"], y=(center_hz + track["model_hz"]) / 1e6, mode="lines", name="Modelo Doppler",
            line=dict(color="red", width=2),
        ))
    fig.update_layout(
        xaxis_title="Tiempo [UTC]", yaxis_title="Frecuencia [MHz]", height=420,
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08),
    )
    return fig


def add_track(fig: go.Figure, track, center_hz: float) -> go.Figure:
    """Superpone el modelo Doppler ajustado sobre el waterfall."""
    if track["model_hz"].notna().any():
        fig.add_trace(go.Scatter(
            x=(center_hz + track["model_hz"]) / 1e6, y=track["time_utc"], mode="lines",
            name="Modelo Doppler", line=dict(color="red", width=1, dash="dot"), showlegend=False,
        ))
    return fig


STATUS_COLORS = {"Confirmed": "#2ca02c", "Marginal": "#ff9f1c", "Not confirmed": "#d62728"}


def add_carrier_lines(fig: go.Figure, validation, rec: Recording) -> go.Figure:
    """Línea vertical por cada carrier del JSON sobre el waterfall, coloreada según su validación."""
    for r in validation.itertuples():
        color = STATUS_COLORS.get(r.status, "white")
        fig.add_vline(x=r.freq_mhz, line=dict(color=color, width=1, dash="dash"))
        fig.add_annotation(x=r.freq_mhz, y=rec.times[0], text=f"C{r.id}", showarrow=False,
                           yanchor="bottom", font=dict(color=color, size=9), textangle=-90)
    return fig


def carrier_snr_bars(validation) -> go.Figure:
    """Compara, carrier a carrier, la SNR 'ingenua' (suelo global) con las medidas locales reales."""
    x = [f"C{i}" for i in validation["id"]]
    fig = go.Figure([
        go.Bar(x=x, y=validation["naive_snr_db"], name="SNR ingenua (suelo global)", marker_color="lightgray"),
        go.Bar(x=x, y=validation["steady_excess_db"], name="Exceso continuo (vs vecinos)",
               marker_color=[STATUS_COLORS[s] for s in validation["status"]]),
        go.Bar(x=x, y=validation["burst_p95_snr_db"], name="SNR p95 por trama (ráfagas)", marker_color="#1f77b4"),
    ])
    fig.update_layout(barmode="group", yaxis_title="dB", height=360,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
    return fig


def carrier_zoom(rec: Recording, profile_db: np.ndarray, carrier, half_bins: int = 40) -> go.Figure:
    """Espectro promedio alrededor de una carrier: si hubiera señal se vería un pico en la línea."""
    n = len(rec.offset_hz)
    j = int(round(carrier.offset_khz * 1e3 / rec.bin_hz)) + n // 2
    sl = slice(max(j - half_bins, 0), min(j + half_bins + 1, n))
    mean_db = rec.power_db[:, sl].mean(axis=0)
    fig = go.Figure([
        go.Scatter(x=rec.freq_hz[sl] / 1e6, y=mean_db, mode="lines", name="Media temporal"),
        go.Scatter(x=rec.freq_hz[sl] / 1e6, y=profile_db[sl], mode="lines", name="Suelo (mediana)",
                   line=dict(dash="dot")),
    ])
    fig.add_vline(x=carrier.freq_mhz, line=dict(color=STATUS_COLORS[carrier.status], dash="dash"))
    fig.update_layout(xaxis_title="Frecuencia [MHz]", yaxis_title="Potencia [dB]", height=320,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
    return fig
