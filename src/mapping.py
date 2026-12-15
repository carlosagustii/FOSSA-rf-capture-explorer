"""Mapa folium de los emisores del JSON, la traza del satélite y la estimación propia de la señal principal."""

import folium
import numpy as np
import pandas as pd

from src.orbit import closest_approach, mirror_point
from src.plots import STATUS_COLORS
from src.validation import haversine_km


def emitter_geometry(validation: pd.DataFrame, track: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Para cada emisor geolocalizado: TCA según el TLE frente al del JSON, y su posición espejo."""
    carriers = {c["id"]: c for c in meta.get("doppler_geolocation", {}).get("carriers", [])}
    rows = []
    for r in validation[validation["has_geoloc"]].itertuples():
        em = carriers[r.id]["emitter"]
        ca = closest_approach(track, r.lat, r.lon)
        json_tca = pd.Timestamp(em["closest_approach_utc"])
        m_lat, m_lon = mirror_point(track, r.lat, r.lon)
        rows.append({
            "id": r.id,
            "json_tca_utc": json_tca,
            "tle_tca_utc": ca["tca_utc"],
            "tca_mismatch_s": round((json_tca - ca["tca_utc"]).total_seconds()),
            "min_slant_km": round(ca["slant_km"]),
            "mirror_lat": round(m_lat, 4),
            "mirror_lon": round(m_lon, 4),
        })
    return pd.DataFrame(rows)


def mirror_pairs(geo: pd.DataFrame, validation: pd.DataFrame, tol_km: float = 100.0) -> dict[int, list[int]]:
    """Emisores cuya posición espejo coincide con otro emisor: son la misma solución ambigua."""
    pos = validation.set_index("id")[["lat", "lon"]]
    out = {}
    for g in geo.itertuples():
        others = pos.drop(index=g.id).dropna()
        d = haversine_km(g.mirror_lat, g.mirror_lon, others["lat"].to_numpy(), others["lon"].to_numpy())
        hits = list(others.index[d < tol_km])
        if hits:
            out[g.id] = hits
    return out


def build_map(
    validation: pd.DataFrame,
    geo: pd.DataFrame,
    track: pd.DataFrame,
    rec_start,
    rec_end,
    candidates: list[dict] | None = None,
    candidate_radius_km: float | None = None,
    show_mirrors: bool = True,
) -> folium.Map:
    """Mapa con capas: traza, emisores del JSON (con círculo de error), espejos y candidatos propios."""
    pts = validation.dropna(subset=["lat"])
    center = [pts["lat"].mean(), pts["lon"].mean()] if not pts.empty else [track["lat"].mean(), track["lon"].mean()]
    fmap = folium.Map(location=center, zoom_start=4, tiles="OpenStreetMap")

    # --- Traza del satélite: fina fuera de la grabación, gruesa durante la grabación ---
    lay_track = folium.FeatureGroup(name="Traza del satélite (TLE)")
    folium.PolyLine(track[["lat", "lon"]].values.tolist(), color="#555", weight=1, dash_array="4").add_to(lay_track)
    in_rec = track[(track["time_utc"] >= pd.Timestamp(rec_start)) & (track["time_utc"] <= pd.Timestamp(rec_end))]
    folium.PolyLine(in_rec[["lat", "lon"]].values.tolist(), color="#1f77b4", weight=4,
                    tooltip="Traza durante la grabación").add_to(lay_track)
    for label, row in (("Inicio grabación", in_rec.iloc[0]), ("Fin grabación", in_rec.iloc[-1])):
        folium.CircleMarker([row.lat, row.lon], radius=4, color="#1f77b4", fill=True,
                            tooltip=f"{label} {row.time_utc:%H:%M:%S} UTC").add_to(lay_track)
    lay_track.add_to(fmap)

    # --- Emisores del JSON ---
    lay_em = folium.FeatureGroup(name="Emisores del JSON")
    lay_mir = folium.FeatureGroup(name="Posición espejo (ambigüedad I/D)", show=show_mirrors)
    geo_idx = geo.set_index("id") if not geo.empty else pd.DataFrame()
    for r in pts.itertuples():
        color = STATUS_COLORS.get(r.status, "gray")
        g = geo_idx.loc[r.id] if r.id in geo_idx.index else None
        popup = (
            f"<b>Carrier C{r.id}</b><br>{r.freq_mhz:.6f} MHz · {r.modulation_json}<br>"
            f"Confianza JSON: {r.json_confidence:.3f}<br>"
            f"<b>Validación en el .fft: {r.status}</b> (exceso {r.steady_excess_db:+.2f} dB)<br>"
            f"Posición: {r.lat:.4f}, {r.lon:.4f} ± {r.error_km:.1f} km<br>"
        )
        if g is not None:
            popup += (f"TCA JSON {g.json_tca_utc:%H:%M:%S} vs TLE {g.tle_tca_utc:%H:%M:%S} "
                      f"(Δ {g.tca_mismatch_s:+.0f} s)<br>")
        if r.flags:
            popup += f"<i>{r.flags}</i>"
        # Círculo de error con el radio real en metros
        folium.Circle([r.lat, r.lon], radius=r.error_km * 1000, color=color, fill=True, fill_opacity=0.15,
                      weight=1).add_to(lay_em)
        folium.CircleMarker([r.lat, r.lon], radius=4, color=color, fill=True, fill_opacity=1,
                            tooltip=f"C{r.id} · {r.status}", popup=folium.Popup(popup, max_width=320)).add_to(lay_em)
        if g is not None:
            folium.Circle([g.mirror_lat, g.mirror_lon], radius=r.error_km * 1000, color=color, fill=False,
                          weight=1, dash_array="5", tooltip=f"Espejo de C{r.id}").add_to(lay_mir)
            folium.PolyLine([[r.lat, r.lon], [g.mirror_lat, g.mirror_lon]], color=color, weight=0.5,
                            dash_array="2,6").add_to(lay_mir)
    lay_em.add_to(fmap)
    lay_mir.add_to(fmap)

    # --- Estimación propia de la señal principal (a partir del ajuste Doppler) ---
    if candidates:
        lay_c = folium.FeatureGroup(name="Señal principal: posiciones posibles")
        c0 = candidates[0]
        folium.Marker([c0["subsat_lat"], c0["subsat_lon"]], tooltip="Satélite en el TCA de la señal principal",
                      icon=folium.Icon(color="blue", icon="satellite", prefix="fa")).add_to(lay_c)
        for c in candidates:
            folium.PolyLine([[c["subsat_lat"], c["subsat_lon"]], [c["lat"], c["lon"]]], color="purple",
                            weight=1, dash_array="4").add_to(lay_c)
            if candidate_radius_km:
                folium.Circle([c["lat"], c["lon"]], radius=candidate_radius_km * 1000, color="purple",
                              fill=True, fill_opacity=0.08, weight=1).add_to(lay_c)
            folium.Marker(
                [c["lat"], c["lon"]],
                tooltip=f"Señal principal, solución {c['side']} (aprox.)",
                popup=f"Distancia en tierra a la traza ≈ {c['ground_km']:.0f} km "
                      f"(oblicua {c['slant_km']:.0f} km)",
                icon=folium.Icon(color="purple", icon="question", prefix="fa"),
            ).add_to(lay_c)
        lay_c.add_to(fmap)

    # Encuadre: emisores, candidatos y la traza durante la grabación (no la traza completa)
    lats = list(pts["lat"]) + list(in_rec["lat"]) + [c["lat"] for c in candidates or []]
    lons = list(pts["lon"]) + list(in_rec["lon"]) + [c["lon"] for c in candidates or []]
    fmap.location = [(min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2]
    span = max(max(lons) - min(lons), 1.5 * (max(lats) - min(lats)), 1.0)
    # Zoom aproximado para que el área quepa en ~700 px (cada nivel de zoom duplica la escala)
    fmap.options["zoom"] = int(np.clip(np.floor(np.log2(360 / span * 700 / 256 / 2)), 2, 10))

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap
