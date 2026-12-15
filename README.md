# FOSSA RF capture explorer

A Streamlit app to visualise an S-band capture from the FOSSA satellite **FO022** and to **check the carriers and geolocations reported in its metadata against the real spectrum**.

FOSSA sells RF intelligence: detecting emitters from space and locating them. A customer acts on the list of emitters. The most useful thing an analyst can add is to answer one question: *does the recording actually support what the pipeline reports?* This app answers it step by step.

## Input data

| File | Content |
|---|---|
| `00000028.fft` | Spectrogram. float32 little-endian, 445 frames × 1024 bins, power in dB, fftshift-ed (DC at bin 512), 1 s averaging per frame |
| `signal.json` | Metadata: satellite, TLE, centre frequency 2.075 GHz, 2 MHz bandwidth, start/end timestamps, and 29 "carriers" (15 with a Doppler geolocation) |

## What the app does

1. **Capture summary.** Shows satellite, time, frequency and bandwidth. It also flags that the file has 445 frames while the JSON spans 480 s.
2. **Waterfall.** Interactive plotly heatmap with real axes: frequency in MHz and time in UTC. Zoom and colour range are adjustable.
3. **Noise floor and detection.**
   - The noise floor is modelled as a per-bin profile plus a per-frame offset, both computed with medians. This captures the receiver's filter shape and slow gain drifts.
   - Pixels above a configurable SNR threshold are grouped into detections with connected components (`scipy.ndimage`).
   - The DC spike (LO leakage) is excluded.
   - A detection that is the mirror image (−f) of a much stronger one is flagged as an **IQ image**, a receiver artefact.
4. **Doppler curve of the main signal.**
   - The strongest signal is tracked frame by frame, with sub-bin resolution from parabolic interpolation.
   - A straight-pass model is fitted: `f(t) = f0 − A·(t−TCA)/√((t−TCA)² + τ²)`.
   - The fit gives the nominal frequency, maximum Doppler shift, time of closest approach (TCA) and the implied radial speed.
5. **Validation of the JSON carriers.** Each carrier is measured in the `.fft` in two ways:
   - **Steady excess**: the bin against its spectral neighbours. This catches continuous carriers.
   - **p95 per-frame SNR**: catches bursty signals.
   - A "naive" SNR against a single global floor is shown alongside, to show how it inflates readings at the band edges.
   - Each carrier is labelled **Confirmed / Marginal / Not confirmed** and gets metadata checks: TCA outside the recording, duplicated locations.
6. **Map (folium).**
   - JSON emitters with their error circles, coloured by validation status.
   - The satellite ground track computed from the TLE (`sgp4`).
   - The **mirror position** of each fix, which comes from the left/right ambiguity.
   - For each emitter, the TCA computed from the TLE, compared with the one in the JSON.
   - A rough estimate of where the main signal could be.
7. **Export.**
   - One CSV report, with one row per signal (own detections plus JSON carriers).
   - Two detailed CSVs.
   - Choice of Excel-friendly (`;`, decimal comma) or standard format.

## Findings (with default settings)

**1. The strongest signal in the recording is not in the JSON carrier list.** A carrier drifts down from about +145 kHz to +53 kHz with the classic S-shaped Doppler curve of a fixed ground emitter. It peaks at **27.6 dB SNR**. The fit gives:
- f0 = **2075.0975 MHz**
- max shift **±50.7 kHz**, i.e. a full-pass excursion of **101.4 kHz** (75.6 kHz measured within the recording)
- TCA **10:18:59 UTC**
- fit RMS **80 Hz**
- implied radial speed **7.33 km/s**, as expected for a ~510 km LEO

The JSON's own `pass_excursion_hz` (96.5 kHz) and `pass_max_shift_hz` (48.3 kHz) match this signal, yet it is not reported as a carrier.

**2. None of the 29 JSON carriers is confirmed by the spectrum.**
- 28 show no measurable energy at their frequency: steady excess ≤ 0.04 dB, against a 0.04 dB noise scale.
- One (C17, −668 kHz) is **marginal**: 0.34 dB, z ≈ 8, and it fades halfway through the recording.
- Integrating along a Doppler-shaped track does not reveal them either, with a sensitivity of about 0.03 dB.
- Their reported confidences are 0.92–0.985.

**3. The apparent 1–2 dB of the edge carriers is the receiver's filter shape, not signal.** The noise floor rises by about 1.6 dB in the outer ~100 kHz of each band edge. Measured against a global floor, the carriers there (C1, C2, C24) appear at 0.95–1.7 dB. Measured against their neighbours, they are at 0.0 dB.

**4. The geolocation metadata is internally inconsistent.**
- 14 of 29 carriers have a TCA outside the 0–480 s recording.
- 12 of the 15 fixes land in the same spot near the Strait of Gibraltar, within 50 km of each other.
- C29 (off Libya) is the exact **left/right mirror** of that cluster across the ground track. It is the same ambiguous solution, not a separate emitter.
- For all 15 fixes, `closest_approach_utc` disagrees with the TLE geometry for their own position. For example, the orbit says the satellite passed closest to Gibraltar at 10:20:46, while the JSON says 10:14:43 or 10:25:31.
- All 15 fixes are flagged as left/right ambiguous.

**5. Recording artefacts.**
- A ~20 dB weaker mirror of the main signal at negative offsets is an IQ image.
- There is a constant spur at +19.5 kHz.
- 35 frames are missing: 445 frames over 480 s. The app assumes uniform spacing (1.08 s/frame), so absolute times carry up to ~35 s uncertainty.

**Hypothesis, not a conclusion.** If the JSON frequencies are shifted by half the band (±1 MHz), which is what an fftshift being applied twice would do, the two highest-confidence carriers (C1 and C2) and two others (C4, C13) fall exactly on the real signal's Doppler curve. C1 lands at its nominal frequency. That is 4 hits where ~1.5 would be expected by chance, but the reported TCAs do not line up. It is worth checking in the processing pipeline.

**Rough location of the main signal.** The fitted τ ≈ 101 s gives a closest-approach slant range of about 770 km, roughly 580 km on the ground from the track at 10:18:59. The emitter is therefore either near the **Pyrenees (42.5 N, 1.0 E)** or near **Naples (40.3 N, 14.4 E)**. The uncertainty along the track is ~250 km because of the missing frames. This is an order-of-magnitude estimate to cue further collection, not a fix.

## Run locally

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run app.py
```

The app loads the two data files from the repository by default. Other captures with the same format can be uploaded from the sidebar.

## Project structure

```
app.py               Streamlit UI: sidebar controls and the 7 sections
src/data_io.py       Reads .fft + JSON and builds frequency/time axes
src/detection.py     Noise floor model, SNR, detections, IQ-image flag
src/doppler.py       Signal tracking and Doppler curve fit
src/validation.py    Checks JSON carriers against the spectrum
src/orbit.py         Ground track from the TLE (sgp4), closest approach, mirror points
src/mapping.py       Folium map
src/plots.py         Plotly figures
src/report.py        CSV report
pyproject.toml       Dependencies (uv). requirements.txt is exported from uv.lock
```

## Assumptions and limitations

- **Frame timing.** Frames are assumed to be evenly spread between `timestamp_start` and `timestamp_end`.
- **Doppler model.** The fit uses a straight-line, constant-speed pass. It ignores Earth curvature and rotation, so τ and the derived range are approximate.
- **Orbit.** TEME→ECEF uses GMST only, on a spherical Earth. This is good enough for consistency checks, not for precise geolocation.
- **Mirror positions.** They are reflected across the local ground track with a flat-Earth approximation.
- **Validation tolerance.** Carriers are checked at ±1 bin (±2 kHz) around the reported frequency.
