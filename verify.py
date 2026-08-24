"""Self-check for the CMB sonification pipeline.

Run with:  .venv/Scripts/python.exe verify.py

Checks the data loaders against published values, the sky geometry against
spherical-trigonometry invariants, and each audio engine against what it
claims to produce.  Exits non-zero if anything fails.
"""

from __future__ import annotations

import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np

import matplotlib

matplotlib.use("Agg")

from cmbsonify import data, plots, sonify

PASS, FAIL = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    mark = "  ok  " if condition else " FAIL "
    print(f"[{mark}] {name}" + (f"  --  {detail}" if detail else ""))


def close(value: float, expected: float, tolerance: float) -> bool:
    return abs(value - expected) <= tolerance


# ---------------------------------------------------------------------------
print("\n--- Planck power spectra " + "-" * 45)
# ---------------------------------------------------------------------------

spec = data.load_planck_spectrum("TT-full")
check(
    "Planck TT loads with the full multipole range",
    len(spec) > 2000 and spec.x.min() == 2 and spec.x.max() >= 2500,
    f"{len(spec)} points, l = {spec.x.min():.0f}-{spec.x.max():.0f}",
)

theory = data.load_planck_theory()
tt_220 = float(theory["TT"][theory["ell"] == 220][0])
check(
    "first-peak height matches the published value",
    close(tt_220, 5730.0, 60.0),
    f"D_l(220) = {tt_220:.0f} uK^2, published ~5730",
)

ell, cl = data.theory_cl(2500)
sky_rms = float(np.sqrt(np.sum((2 * ell[2:] + 1) * cl[2:]) / (4 * np.pi)))
check(
    "integrated spectrum gives the right sky RMS",
    100.0 < sky_rms < 125.0,
    f"{sky_rms:.1f} uK, expected ~110 uK",
)

# Published Planck 2018 TT peak positions.
expected_peaks = [220.0, 537.5, 810.8, 1120.9, 1444.2, 1776.0, 2081.0]
peak_ell, peak_height = sonify.find_acoustic_peaks(theory["ell"], theory["TT"], 7, 5)
errors = [
    abs(found - want) / want * 100 for found, want in zip(peak_ell, expected_peaks)
]
check(
    "all seven acoustic peaks found within 3 percent",
    len(peak_ell) == 7 and max(errors) < 3.0,
    "l = " + ", ".join(f"{p:.0f}" for p in peak_ell)
    + f" (max error {max(errors):.1f}%)",
)

ratios = peak_ell / peak_ell[0]
check(
    "peak ratios are anharmonic, as baryon loading requires",
    2.3 < ratios[1] < 2.6 and 3.5 < ratios[2] < 3.9,
    "ratios = " + ", ".join(f"{r:.2f}" for r in ratios[:4]),
)

ee_peaks, _ = sonify.find_acoustic_peaks(theory["ell"], np.abs(theory["EE"]), 7, 5)
check(
    "EE peaks interleave with TT peaks",
    all(peak_ell[i] < ee_peaks[i] < peak_ell[i + 1] for i in range(3)),
    "EE l = " + ", ".join(f"{p:.0f}" for p in ee_peaks[:4]),
)

# ---------------------------------------------------------------------------
print("\n--- COBE/FIRAS " + "-" * 55)
# ---------------------------------------------------------------------------

firas = data.load_firas()
blackbody = data.planck_blackbody(firas.x, 2.725)
residual = firas.meta["residual_kJy"] / 1000.0
closure = float(np.max(np.abs(firas.y - (blackbody + residual))))
check(
    "Planck's law reproduces the tabulated monopole",
    closure / float(firas.y.max()) < 1e-4,
    f"max mismatch {closure:.2e} MJy/sr = {closure/firas.y.max()*100:.1e} % of peak",
)

peak_nu = float(firas.x[np.argmax(blackbody)])
check(
    "blackbody peaks at the right frequency",
    close(peak_nu, 5.45, 0.5),
    f"{peak_nu:.2f} /cm ({peak_nu*29.979:.0f} GHz)",
)

ppm = float(np.std(firas.meta["residual_kJy"]) / 1000.0 / firas.y.max() * 1e6)
check(
    "residuals are a few hundred ppm of the peak",
    ppm < 500,
    f"{ppm:.0f} ppm",
)

# ---------------------------------------------------------------------------
print("\n--- simulated sky " + "-" * 52)
# ---------------------------------------------------------------------------

patch = data.simulate_cmb_patch(size_deg=20, n_pix=256, seed=1, beam_fwhm_arcmin=5)
check(
    "simulated patch has the right temperature RMS",
    90.0 < patch["rms_uK"] < 130.0,
    f"{patch['rms_uK']:.1f} uK",
)

# Two different seeds must give different skies with the same statistics.
other = data.simulate_cmb_patch(size_deg=20, n_pix=256, seed=2, beam_fwhm_arcmin=5)
check(
    "different seeds give different realisations, same statistics",
    not np.allclose(patch["map"], other["map"])
    and abs(patch["rms_uK"] - other["rms_uK"]) / patch["rms_uK"] < 0.15,
    f"rms {patch['rms_uK']:.1f} vs {other['rms_uK']:.1f} uK",
)

# ---------------------------------------------------------------------------
print("\n--- sky geometry " + "-" * 53)
# ---------------------------------------------------------------------------

from astropy import units as u  # noqa: E402
from astropy_healpix import HEALPix  # noqa: E402

nside = 64
hp = HEALPix(nside=nside, order="nested")
lon, lat = hp.healpix_to_lonlat(np.arange(hp.npix))
lon_d, lat_d = lon.to_value(u.deg), lat.to_value(u.deg)
rng = np.random.default_rng(0)
sky = {
    "values": 120.0 * np.sin(np.deg2rad(3 * lon_d)) * np.cos(np.deg2rad(2 * lat_d))
    + 40.0 * rng.standard_normal(hp.npix),
    "nside": nside,
    "order": "nested",
    "label": "synthetic test map",
    "source": "synthetic",
}

scan = data.great_circle_scan(sky, 0, 0, heading_deg=0, arc_deg=360, n_samples=361)
i90 = int(np.argmin(np.abs(scan.arclength_deg - 90)))
check(
    "heading 0 passes over the pole a quarter turn along",
    close(float(scan.galactic_b[i90]), 90.0, 0.01),
    f"b = {scan.galactic_b[i90]:+.3f} deg at 90 deg along",
)

equator = data.great_circle_scan(sky, 0, 0, heading_deg=90, arc_deg=360, n_samples=361)
check(
    "heading 90 stays on the galactic equator",
    float(np.abs(equator.galactic_b).max()) < 1e-9,
    f"max |b| = {np.abs(equator.galactic_b).max():.1e} deg",
)

oblique = data.great_circle_scan(sky, 123, 45, heading_deg=37, arc_deg=360, n_samples=200)
xyz = np.stack(
    [
        np.cos(np.deg2rad(oblique.galactic_b)) * np.cos(np.deg2rad(oblique.galactic_l)),
        np.cos(np.deg2rad(oblique.galactic_b)) * np.sin(np.deg2rad(oblique.galactic_l)),
        np.sin(np.deg2rad(oblique.galactic_b)),
    ],
    axis=1,
)
pole = np.cross(xyz[0], xyz[50])
pole /= np.linalg.norm(pole)
check(
    "an oblique path really is a great circle",
    float(np.abs(xyz @ pole).max()) < 1e-9,
    f"max deviation {np.abs(xyz @ pole).max():.1e}",
)

rough = data.great_circle_scan(sky, 0, 30, 45, 360, 400, smooth_fwhm_deg=0.0)
smoothed = data.great_circle_scan(sky, 0, 30, 45, 360, 400, smooth_fwhm_deg=5.0)
check(
    "smoothing lowers variance and preserves the mean",
    smoothed.temperature_uK.std() < rough.temperature_uK.std()
    and abs(smoothed.temperature_uK.mean() - rough.temperature_uK.mean()) < 1.0,
    f"rms {rough.temperature_uK.std():.1f} -> {smoothed.temperature_uK.std():.1f} uK",
)

# ---------------------------------------------------------------------------
print("\n--- audio engines " + "-" * 52)
# ---------------------------------------------------------------------------

series = spec.clip_x(2, 2000).resample(200)
result = sonify.render_astronify(
    series.x, series.y, sonify.AstronifyOptions(note_duration=0.25, note_spacing=0.04)
)
check(
    "Astronify renders a playable WAV",
    result.wav[:4] == b"RIFF" and result.n_notes == 200 and len(result.wav) > 10000,
    f"{result.n_notes} notes, {result.duration:.1f} s, {len(result.wav)/1024:.0f} KB",
)
check(
    "pitch follows the data monotonically",
    np.corrcoef(result.flux, result.pitch)[0, 1] > 0.99,
    f"corr(value, pitch) = {np.corrcoef(result.flux, result.pitch)[0, 1]:.4f}",
)

inverted = sonify.render_astronify(
    series.x, series.y,
    sonify.AstronifyOptions(note_duration=0.25, note_spacing=0.04, invert=True),
)
check(
    "inverting the mapping flips the pitch direction",
    np.corrcoef(inverted.flux, inverted.pitch)[0, 1] < -0.99,
    f"corr = {np.corrcoef(inverted.flux, inverted.pitch)[0, 1]:.4f}",
)

# The synthesis claim: the audio's own spectrum is the CMB spectrum.
contrast, f_min, f_max = 1.6, 55.0, 2500.0
samples, info = sonify.primordial_sound(
    theory["ell"], theory["TT"], duration=20, f_min=f_min, f_max=f_max,
    contrast=contrast, stereo_width=0.0, seed=3,
)
mono = samples if samples.ndim == 1 else samples.mean(axis=1)
n = 1 << 19
measured = np.abs(np.fft.rfft(mono[:n] * np.hanning(n)))
freqs = np.fft.rfftfreq(n, 1.0 / 44100)
width = 601
measured = np.convolve(
    np.pad(measured, width // 2, mode="edge"), np.ones(width) / width, mode="valid"
)[: freqs.size]
band = (freqs >= f_min * 1.02) & (freqs <= f_max * 0.98)
target = np.interp(
    freqs[band],
    sonify.ell_to_frequency(theory["ell"], f_min, f_max),
    theory["TT"] ** (0.5 * contrast),
)
correlation = float(np.corrcoef(np.log(measured[band]), np.log(target))[0, 1])
check(
    "synthesised audio carries the CMB spectrum",
    correlation > 0.99,
    f"log-log correlation with target = {correlation:.4f}",
)

peak_freqs = sonify.ell_to_frequency(
    peak_ell, f_min, f_max, ell_range=(theory["ell"].min(), theory["ell"].max())
)
contrasts = []
for freq in peak_freqs[:5]:
    at_peak = measured[int(np.argmin(np.abs(freqs - freq)))]
    lo = int(np.argmin(np.abs(freqs - (freq - 120))))
    hi = int(np.argmin(np.abs(freqs - (freq + 120))))
    contrasts.append(at_peak / max(measured[lo:hi].min(), 1e-12))
check(
    "acoustic peaks are audible resonances, not just plot features",
    min(contrasts) > 1.2,
    "peak/trough = " + ", ".join(f"{c:.2f}x" for c in contrasts),
)

octaves, clip_seconds = 2.0, 6.0
glissando, _ = sonify.primordial_sound(
    theory["ell"], theory["TT"], duration=clip_seconds, f_min=200, f_max=2000,
    expansion_octaves=octaves, stereo_width=0.0, seed=0,
)


def spectral_centroid(signal: np.ndarray, at_seconds: float, window: float = 0.5) -> float:
    """Centre of mass of the spectrum in a short window around a given time.

    The window has to be short: the pitch is sliding the whole time, so a long
    window averages the glissando away and understates how far it fell.
    """
    half = int(window * 44100 / 2)
    centre = int(at_seconds * 44100)
    segment = signal[max(centre - half, 0) : max(centre - half, 0) + 2 * half]
    magnitude = np.abs(np.fft.rfft(segment * np.hanning(segment.size)))
    grid = np.fft.rfftfreq(segment.size, 1.0 / 44100)
    inside = (grid > 20) & (grid < 8000)
    return float(np.sum(grid[inside] * magnitude[inside]) / np.sum(magnitude[inside]))


t_first, t_last = 0.25, clip_seconds - 0.25
early = spectral_centroid(glissando, t_first)
late = spectral_centroid(glissando, t_last)
expected_ratio = 2.0 ** (-octaves * (t_last - t_first) / clip_seconds)
check(
    "the expansion glissando falls at the rate it promises",
    abs(late / early - expected_ratio) / expected_ratio < 0.15,
    f"centroid {early:.0f} -> {late:.0f} Hz, ratio {late/early:.3f} "
    f"vs theory {expected_ratio:.3f}",
)

chord, chord_info = sonify.peak_chord(peak_ell, peak_height, 110.0, 6.0)
check(
    "peak chord keeps the true frequency ratios",
    close(float(chord_info["freqs"][0]), 110.0, 0.01)
    and close(
        float(chord_info["freqs"][1] / chord_info["freqs"][0]),
        float(peak_ell[1] / peak_ell[0]),
        1e-6,
    ),
    "Hz = " + ", ".join(f"{f:.0f}" for f in chord_info["freqs"][:4]),
)

wav = sonify.write_wav(chord, 44100)
check("WAV encoder produces a valid header", wav[:4] == b"RIFF" and wav[8:12] == b"WAVE",
      f"{len(wav)/1024:.0f} KB")

try:
    sonify.render_astronify(np.arange(5000.0), np.random.randn(5000))
    guarded = False
except ValueError:
    guarded = True
check("note-count guard rail rejects oversized requests", guarded)

# ---------------------------------------------------------------------------
print("\n--- figures " + "-" * 58)
# ---------------------------------------------------------------------------

figures = {
    "power spectrum": plots.plot_spectrum(spec, peaks=(peak_ell, peak_height),
                                          span=(2, 2000)),
    "pitch track": plots.plot_pitch_track(result),
    "sky patch": plots.plot_patch(patch, 0.5),
    "sky scan": plots.plot_sky_scan(oblique),
    "mollweide": plots.plot_mollweide(sky, oblique, n_lon=180, n_lat=90),
    "audio spectrum": plots.plot_audio_spectrum(
        mono, 44100, freq_range=info["freq_range"], peak_freqs=peak_freqs,
        target=(info["mode_freq"], theory["TT"] ** (0.5 * contrast)),
    ),
    "peak chord": plots.plot_peak_chord(chord_info),
    "FIRAS": plots.plot_firas(firas, blackbody),
}
for name, figure in figures.items():
    check(f"figure builds: {name}", figure is not None)
    matplotlib.pyplot.close(figure)

# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("failed: " + ", ".join(FAIL))
sys.exit(1 if FAIL else 0)
