"""Streamlit front end for CMB sonification.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from cmbsonify import data, plots, sonify

st.set_page_config(
    page_title="Sonifying the Cosmic Microwave Background",
    page_icon="🌌",
    layout="wide",
)

MODES = {
    "peaks": "Power spectrum as melody",
    "sky": "A scan across the sky",
    "plasma": "The primordial plasma",
    "chord": "Acoustic peaks as a chord",
    "blackbody": "COBE/FIRAS blackbody",
}


# ---------------------------------------------------------------------------
# cached data + rendering
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_planck(key: str):
    return data.load_planck_spectrum(key)


@st.cache_data(show_spinner=False)
def get_theory():
    return data.load_planck_theory()


@st.cache_data(show_spinner=False)
def get_firas():
    return data.load_firas()


@st.cache_data(show_spinner=False)
def get_peaks(x: np.ndarray, y: np.ndarray, max_peaks: int, smooth: int):
    return sonify.find_acoustic_peaks(x, y, max_peaks=max_peaks, smooth=smooth)


@st.cache_resource(show_spinner=False)
def get_wmap():
    return data.load_wmap_ilc()


@st.cache_data(show_spinner=False)
def get_patch(size_deg: float, n_pix: int, seed: int, beam: float):
    return data.simulate_cmb_patch(
        size_deg=size_deg, n_pix=n_pix, seed=seed, beam_fwhm_arcmin=beam
    )


@st.cache_data(show_spinner=False)
def render_notes(x: np.ndarray, y: np.ndarray, opts: dict):
    return sonify.render_astronify(x, y, opts)


@st.cache_data(show_spinner=False)
def render_plasma(x: np.ndarray, y: np.ndarray, **kwargs):
    samples, info = sonify.primordial_sound(x, y, **kwargs)
    wav = sonify.write_wav(samples, kwargs.get("sample_rate", 44100))
    # Only a mono copy is needed for the spectrum plot; keeping the full
    # stereo float64 array would put tens of MB into the cache per render.
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    return wav, mono.astype(np.float32), info


@st.cache_data(show_spinner=False)
def render_chord(peak_ell: np.ndarray, peak_height: np.ndarray, **kwargs):
    samples, info = sonify.peak_chord(peak_ell, peak_height, **kwargs)
    return sonify.write_wav(samples, kwargs.get("sample_rate", 44100)), samples, info


def show(fig):
    """Render a matplotlib figure and release it."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def audio_block(wav: bytes, filename: str, caption: str = ""):
    st.audio(wav, format="audio/wav")
    left, right = st.columns([1, 3])
    with left:
        st.download_button(
            "Download WAV",
            data=wav,
            file_name=filename,
            mime="audio/wav",
            width="stretch",
        )
    with right:
        if caption:
            st.caption(caption)


def note_controls(prefix: str, defaults: dict) -> dict:
    """Sidebar controls shared by every Astronify-driven mode."""
    st.sidebar.markdown("#### Sound mapping")
    lo, hi = st.sidebar.select_slider(
        "Pitch range (Hz)",
        options=[110, 165, 220, 330, 440, 660, 880, 1320, 1760, 2640, 3520],
        value=defaults.get("pitch", (220, 1760)),
        key=f"{prefix}_pitch",
    )
    stretch = st.sidebar.selectbox(
        "Value-to-pitch stretch",
        ["linear", "log", "sqrt", "asinh", "sinh"],
        index=["linear", "log", "sqrt", "asinh", "sinh"].index(
            defaults.get("stretch", "linear")
        ),
        key=f"{prefix}_stretch",
        help="How data values are compressed before becoming pitches. "
        "'log' and 'asinh' bring out low-amplitude structure.",
    )
    invert = st.sidebar.checkbox(
        "Invert pitch (high value = low note)", value=False, key=f"{prefix}_invert"
    )
    clip = st.sidebar.checkbox(
        "Clip outliers (1st-99th percentile)",
        value=defaults.get("clip", False),
        key=f"{prefix}_clip",
        help="Stops a single extreme point from squashing everything else "
        "into a narrow band of pitches.",
    )

    st.sidebar.markdown("#### Tempo")
    spacing = st.sidebar.slider(
        "Note spacing (s)", 0.01, 0.30, defaults.get("spacing", 0.05), 0.005,
        key=f"{prefix}_spacing",
    )
    duration = st.sidebar.slider(
        "Note duration (s)", 0.15, 1.50, defaults.get("duration", 0.30), 0.05,
        key=f"{prefix}_duration",
    )
    gain = st.sidebar.slider(
        "Gain", 0.01, 0.25, 0.06, 0.01, key=f"{prefix}_gain"
    )

    return sonify.AstronifyOptions(
        pitch_lo=lo,
        pitch_hi=hi,
        center_pitch=float(np.sqrt(lo * hi)),
        zero_point="median",
        stretch=stretch,
        minmax_percent=(1.0, 99.0) if clip else None,
        invert=invert,
        note_duration=duration,
        note_spacing=spacing,
        gain=gain,
    )


def provenance(*lines: str):
    with st.expander("Data provenance"):
        for line in lines:
            st.markdown(f"- {line}")


# ---------------------------------------------------------------------------
# header
# ---------------------------------------------------------------------------

st.title("Sonifying the Cosmic Microwave Background")
st.markdown(
    "The CMB is the oldest light in the universe, released 380,000 years after "
    "the Big Bang. Its temperature is almost perfectly uniform &mdash; but the "
    "one-part-in-100,000 ripples across it are the fossilised **sound waves** of "
    "the primordial plasma. This app turns those measurements back into "
    "something you can hear."
)

st.sidebar.title("Controls")
mode_key = st.sidebar.radio(
    "Sonification mode",
    list(MODES),
    format_func=lambda k: MODES[k],
    key="mode",
)
st.sidebar.divider()


# ---------------------------------------------------------------------------
# mode 1 -- power spectrum as melody
# ---------------------------------------------------------------------------

if mode_key == "peaks":
    st.subheader("The angular power spectrum, read out loud")
    st.markdown(
        "Planck measured how much temperature variation the sky carries at each "
        "angular scale. Large multipole $\\ell$ means small angles. Each data "
        "point becomes one note: **the pitch tracks $\\mathcal{D}_\\ell$**, so "
        "the acoustic peaks arrive as a rising and falling melodic figure. "
        "Rendered with [Astronify](https://astronify.readthedocs.io)."
    )

    spectrum_key = st.sidebar.selectbox(
        "Planck 2018 spectrum",
        list(data.PLANCK_SPECTRA),
        format_func=lambda k: data.PLANCK_SPECTRA[k][2],
        key="peaks_spec",
    )
    spec = get_planck(spectrum_key)

    ell_lo, ell_hi = st.sidebar.slider(
        "Multipole range",
        int(spec.x.min()), int(spec.x.max()),
        (int(spec.x.min()), min(2000, int(spec.x.max()))),
        key="peaks_range",
    )
    n_notes = st.sidebar.slider("Number of notes", 30, 1200, 240, 10, key="peaks_n")
    log_x = st.sidebar.checkbox("Log multipole axis on plot", value=False, key="peaks_logx")
    opts = note_controls("peaks", {"spacing": 0.05, "duration": 0.30})

    clipped = spec.clip_x(ell_lo, ell_hi).resample(n_notes)

    # Peak markers come from the best-fit theory curve for *this* spectrum:
    # the unbinned data are far too noisy to locate the high-l peaks, and the
    # EE peaks sit where the TT peaks do not, so TT markers on an EE plot would
    # be plain wrong.
    theory = get_theory()
    column = {"TT-full": "TT", "TT-binned": "TT", "TE-binned": "TE",
              "EE-binned": "EE"}[spectrum_key]
    peaks = get_peaks(theory["ell"], np.abs(theory[column]), 7, 5)
    if spec.model is None:
        spec = data.Spectrum(
            x=spec.x, y=spec.y, yerr=spec.yerr,
            model=np.interp(spec.x, theory["ell"], theory[column]),
            label=spec.label, x_label=spec.x_label, y_label=spec.y_label,
            source=spec.source, meta=spec.meta,
        )

    columns = st.columns(4)
    columns[0].metric("Notes", f"{len(clipped)}")
    columns[1].metric("Length", f"{sonify.estimated_duration(len(clipped), opts):.1f} s")
    columns[2].metric("Multipoles", f"{ell_lo}–{ell_hi}")
    columns[3].metric(
        "Angular scale", f"{180/max(ell_hi,1):.2f}°–{180/max(ell_lo,1):.1f}°"
    )

    show(plots.plot_spectrum(spec, log_x=log_x, peaks=peaks, span=(ell_lo, ell_hi)))

    with st.spinner("Rendering with Astronify…"):
        try:
            result = render_notes(clipped.x, clipped.y, opts)
        except Exception as exc:  # noqa: BLE001 - surface the reason to the user
            st.error(f"Could not render: {exc}")
            st.stop()

    audio_block(
        result.wav,
        f"cmb_{spectrum_key}_l{ell_lo}-{ell_hi}.wav",
        f"{result.n_notes} notes · {result.duration:.1f} s · pitch "
        f"{result.pitch.min():.0f}–{result.pitch.max():.0f} Hz",
    )
    show(plots.plot_pitch_track(result, y_label=spec.y_label))

    st.info(
        "**Listen for:** the big swell at the start is the first acoustic peak "
        "at $\\ell \\approx 220$ &mdash; the fundamental mode of the plasma, "
        "about 1° across on the sky. The dips and swells after it are the "
        "overtones, damping away towards high $\\ell$ as photon diffusion "
        "smears out the smallest ripples."
    )
    provenance(
        f"**{spec.label}** &mdash; {spec.source}, file `{spec.meta['file']}`.",
        "Peak markers are located on the best-fit $\\Lambda$CDM curve "
        "(`plikHM-TTTEEE-lowl-lowE-lensing`) rather than the noisy unbinned data.",
    )


# ---------------------------------------------------------------------------
# mode 2 -- sky scan
# ---------------------------------------------------------------------------

elif mode_key == "sky":
    st.subheader("Dragging a needle across the microwave sky")
    st.markdown(
        "Here the sonification follows a **path across the sky**, one note per "
        "sample, pitch tracking the temperature at that spot. Hot spots go up, "
        "cold spots go down. The texture you hear is the ~1° blob size of the CMB."
    )

    have_map = data.wmap_map_is_cached()
    source_options = ["Simulated patch"] + (["Real sky (WMAP 9-year ILC)"] if have_map else [])
    source = st.sidebar.selectbox("Sky", source_options, key="sky_source")

    if not have_map:
        st.sidebar.info(f"Real full-sky map not downloaded ({data.WMAP_ILC_MB:.0f} MB).")
        if st.sidebar.button("Download WMAP 9-year ILC map", width="stretch"):
            bar = st.sidebar.progress(0.0, text="Starting download…")

            def report(done, total):
                fraction = min(done / total, 1.0) if total else 0.0
                bar.progress(fraction, text=f"{done/1e6:.1f} / {total/1e6:.1f} MB")

            try:
                data.load_wmap_ilc(progress=report)
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"Download failed: {exc}")

    n_samples = st.sidebar.slider("Samples along path", 60, 1200, 400, 20, key="sky_n")

    if source.startswith("Real"):
        start_l = st.sidebar.slider("Start galactic longitude l (°)", 0, 359, 0, 1, key="sky_l")
        start_b = st.sidebar.slider("Start galactic latitude b (°)", -90, 90, 0, 1, key="sky_b")
        heading = st.sidebar.slider(
            "Heading (°)", 0, 179, 0, 1, key="sky_head",
            help="0 heads towards the galactic poles; 90 runs along the galactic plane.",
        )
        arc = st.sidebar.slider("Arc length (°)", 30, 360, 360, 10, key="sky_arc")
        smooth = st.sidebar.slider(
            "Smoothing along track (° FWHM)", 0.0, 3.0, 0.5, 0.1, key="sky_smooth",
            help="Low-pass filter applied along the scan before it becomes notes.",
        )
    else:
        patch_size = st.sidebar.slider("Patch size (°)", 5, 40, 20, 1, key="sky_size")
        seed = st.sidebar.number_input("Random seed", 0, 9999, 0, 1, key="sky_seed")
        row_fraction = st.sidebar.slider(
            "Scan line position", 0.0, 1.0, 0.5, 0.01, key="sky_row"
        )

    opts = note_controls("sky", {"spacing": 0.04, "duration": 0.25, "clip": True})

    if source.startswith("Real"):
        with st.spinner("Loading the full-sky map…"):
            sky = get_wmap()
        scan = data.great_circle_scan(
            sky, start_l_deg=start_l, start_b_deg=start_b, heading_deg=heading,
            arc_deg=arc, n_samples=n_samples, smooth_fwhm_deg=smooth,
        )
        near_plane = float(np.mean(np.abs(scan.galactic_b) < 10.0)) * 100.0
        columns = st.columns(4)
        columns[0].metric("Samples", f"{n_samples}")
        columns[1].metric("RMS", f"{np.nanstd(scan.temperature_uK):.0f} µK")
        columns[2].metric("Range", f"{np.ptp(scan.temperature_uK):.0f} µK")
        columns[3].metric("Near galactic plane", f"{near_plane:.0f} %")
        show(plots.plot_mollweide(sky, scan))
        if near_plane > 5:
            st.warning(
                "Part of this path runs close to the galactic plane (|b| < 10°), "
                "where the ILC map still carries Milky Way emission. Those "
                "stretches are our own galaxy, not the primordial sky."
            )
    else:
        patch = get_patch(float(patch_size), 512, int(seed), 5.0)
        scan = data.scan_simulated_patch(patch, row_fraction, n_samples)
        columns = st.columns(4)
        columns[0].metric("Samples", f"{n_samples}")
        columns[1].metric("Patch RMS", f"{patch['rms_uK']:.0f} µK")
        columns[2].metric("Pixel size", f"{patch['pix_arcmin']:.1f}′")
        columns[3].metric("Field", f"{patch_size}° × {patch_size}°")
        left, right = st.columns([1, 1])
        with left:
            show(plots.plot_patch(patch, row_fraction))
        with right:
            show(plots.plot_sky_scan(scan))
        st.caption(
            "This patch is **simulated** &mdash; a Gaussian realisation of the "
            "Planck best-fit power spectrum. Its statistics match the real sky; "
            "the particular hot and cold spots do not exist."
        )

    if source.startswith("Real"):
        show(plots.plot_sky_scan(scan))

    with st.spinner("Rendering with Astronify…"):
        try:
            result = render_notes(scan.arclength_deg, scan.temperature_uK, opts)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not render: {exc}")
            st.stop()

    audio_block(
        result.wav,
        "cmb_sky_scan.wav",
        f"{result.n_notes} notes · {result.duration:.1f} s",
    )
    show(plots.plot_pitch_track(result, y_label=r"$\Delta T\ [\mu K]$"))

    provenance(
        f"**{scan.source}**",
        "Great circles are sampled with bilinear interpolation via "
        "`astropy-healpix`; smoothing is a Gaussian filter along the track.",
    )


# ---------------------------------------------------------------------------
# mode 3 -- primordial plasma
# ---------------------------------------------------------------------------

elif mode_key == "plasma":
    st.subheader("The plasma itself")
    st.markdown(
        "This is not a mapping of data onto notes &mdash; it is a change of "
        "units. The angular power spectrum *is* the spectrum of standing sound "
        "waves in the photon-baryon plasma, so every multipole is placed at an "
        "audio frequency, given amplitude $\\sqrt{\\mathcal{D}_\\ell}$ and a "
        "random phase, and inverse-Fourier-transformed into a waveform. "
        "The acoustic peaks become audible **resonances**."
    )

    spectrum_key = st.sidebar.selectbox(
        "Spectrum", list(data.PLANCK_SPECTRA) + ["theory-TT"],
        format_func=lambda k: data.PLANCK_SPECTRA[k][2] if k in data.PLANCK_SPECTRA
        else "Best-fit ΛCDM theory TT",
        index=len(data.PLANCK_SPECTRA),
        key="plasma_spec",
    )
    if spectrum_key == "theory-TT":
        theory = get_theory()
        ell_all, power_all = theory["ell"], theory["TT"]
        source_label = "Planck 2018 best-fit ΛCDM TT"
    else:
        spec = get_planck(spectrum_key)
        ell_all, power_all = spec.x, np.abs(spec.y)
        source_label = spec.label

    ell_lo, ell_hi = st.sidebar.slider(
        "Multipole range", int(ell_all.min()), int(ell_all.max()),
        (int(ell_all.min()), min(2000, int(ell_all.max()))), key="plasma_range",
    )
    duration = st.sidebar.slider("Duration (s)", 3, 60, 20, 1, key="plasma_dur")

    st.sidebar.markdown("#### Frequency mapping")
    f_min = st.sidebar.slider("Lowest multipole at (Hz)", 20, 400, 55, 5, key="plasma_fmin")
    f_max = st.sidebar.slider("Highest multipole at (Hz)", 500, 8000, 2500, 100, key="plasma_fmax")
    log_scale = st.sidebar.checkbox(
        "Logarithmic ℓ → frequency", value=False, key="plasma_log",
        help="Log mapping spreads the low multipoles out; linear keeps the "
        "peak spacing even, which is closer to a harmonic series.",
    )

    st.sidebar.markdown("#### Character")
    contrast = st.sidebar.slider(
        "Peak emphasis", 0.5, 4.0, 1.6, 0.1, key="plasma_contrast",
        help="1.0 is faithful (amplitude = √power). Higher exaggerates the "
        "acoustic peaks so they are easier to hear. Artistic, not physical.",
    )
    expansion = st.sidebar.slider(
        "Cosmic expansion glissando (octaves)", 0.0, 5.0, 0.0, 0.5, key="plasma_exp",
        help="Sweeps the whole sound downwards, standing in for the stretching "
        "of every wavelength as the universe expands.",
    )
    width = st.sidebar.slider("Stereo width", 0.0, 1.0, 0.4, 0.05, key="plasma_width")
    seed = st.sidebar.number_input("Phase seed", 0, 9999, 0, 1, key="plasma_seed")

    keep = (ell_all >= ell_lo) & (ell_all <= ell_hi)
    ell_use, power_use = ell_all[keep], power_all[keep]
    peaks = get_peaks(ell_use, power_use, 7, 5)

    with st.spinner("Synthesising…"):
        wav, samples, info = render_plasma(
            ell_use, power_use, duration=float(duration), f_min=float(f_min),
            f_max=float(f_max), log_scale=log_scale, contrast=float(contrast),
            expansion_octaves=float(expansion), stereo_width=float(width),
            seed=int(seed),
        )

    columns = st.columns(4)
    columns[0].metric("Modes sounded", f"{info['n_modes']}")
    columns[1].metric("Frequency span", f"{info['freq_range'][0]:.0f}–{info['freq_range'][1]:.0f} Hz")
    columns[2].metric("Duration", f"{info['duration']:.0f} s")
    columns[3].metric("Multipoles", f"{ell_lo}–{ell_hi}")

    audio_block(wav, f"cmb_primordial_l{ell_lo}-{ell_hi}.wav", "Headphones recommended.")

    peak_freqs = None
    if len(peaks[0]):
        # The peaks have to be placed on the mapping defined by the *whole*
        # multipole range, not rescaled to their own span.
        peak_freqs = sonify.ell_to_frequency(
            np.asarray(peaks[0]), f_min, f_max, log_scale,
            ell_range=(float(ell_use.min()), float(ell_use.max())),
        )
    show(
        plots.plot_audio_spectrum(
            samples,
            44100,
            freq_range=info["freq_range"],
            peak_freqs=peak_freqs,
            target=(info["mode_freq"], np.power(np.maximum(power_use, 0.0),
                                                0.5 * contrast)),
        )
    )

    st.info(
        "**Listen for:** a deep roar with tonal colour rather than a flat hiss. "
        "The numbered lines above mark where the acoustic peaks landed, and the "
        "measured spectrum of the audio tracks the CMB spectrum it was built "
        "from &mdash; those bumps are what your ear picks up as resonances."
    )
    st.caption(
        "The phases are random because the CMB gives us amplitudes only; the "
        "phases of individual primordial modes are not observable. Approach "
        "after J. Cramer's 2003 CMB sound."
    )
    provenance(f"**{source_label}** &mdash; ESA Planck Legacy Archive.")


# ---------------------------------------------------------------------------
# mode 4 -- peaks as a chord
# ---------------------------------------------------------------------------

elif mode_key == "chord":
    st.subheader("The acoustic peaks as a chord")
    st.markdown(
        "The peaks of $\\mathcal{D}_\\ell$ are the harmonics of a standing wave "
        "&mdash; but a strange one. A vibrating string gives overtones at "
        "1 : 2 : 3 : 4. The CMB gives roughly **1 : 2.4 : 3.7 : 5.1**, because "
        "the baryons weighing down the plasma pull the compression peaks up and "
        "push the rarefaction peaks down. This mode places the first peak at a "
        "pitch of your choosing and keeps every other peak at its true ratio, "
        "so you hear that anharmonicity directly."
    )

    source_choice = st.sidebar.selectbox(
        "Peaks measured from", ["Best-fit ΛCDM theory TT", "Planck TT data (binned)"],
        key="chord_src",
    )
    if source_choice.startswith("Best"):
        theory = get_theory()
        ell_all, power_all = theory["ell"], theory["TT"]
        smooth_default = 5
    else:
        spec = get_planck("TT-binned")
        ell_all, power_all = spec.x, spec.y
        smooth_default = 3

    n_peaks = st.sidebar.slider("Peaks to sound", 2, 7, 5, 1, key="chord_n")
    peaks = get_peaks(ell_all, power_all, n_peaks, smooth_default)

    fundamental = st.sidebar.slider(
        "First peak at (Hz)", 55, 440, 110, 5, key="chord_f0"
    )
    duration = st.sidebar.slider("Duration (s)", 2, 30, 10, 1, key="chord_dur")
    stagger = st.sidebar.slider(
        "Stagger entries (s per partial)", 0.0, 3.0, 1.2, 0.1, key="chord_stag",
        help="Let the harmonics enter one at a time instead of all at once.",
    )

    if not len(peaks[0]):
        st.error("No acoustic peaks found in that spectrum.")
        st.stop()

    with st.spinner("Synthesising…"):
        wav, samples, info = render_chord(
            np.asarray(peaks[0]), np.asarray(peaks[1]),
            fundamental_hz=float(fundamental), duration=float(duration),
            stagger=float(stagger),
        )

    rows = [
        {
            "peak": i + 1,
            "multipole ℓ": round(float(pe), 1),
            "angular scale": f"{180/float(pe):.2f}°",
            "ratio to 1st": round(float(ratio), 3),
            "pitch (Hz)": round(float(freq), 1),
            "amplitude": round(float(weight), 3),
        }
        for i, (pe, ratio, freq, weight) in enumerate(
            zip(info["peak_ell"], info["ratios"], info["freqs"], info["weights"])
        )
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    audio_block(wav, "cmb_peak_chord.wav")

    show(plots.plot_peak_chord(info))
    spec_for_plot = data.Spectrum(
        x=ell_all, y=power_all, label=f"{source_choice}: peaks located",
        x_label=r"multipole moment $\ell$", y_label=r"$\mathcal{D}_\ell\ [\mu K^2]$",
        source="",
    )
    show(plots.plot_spectrum(spec_for_plot, peaks=peaks))

    harmonic = np.arange(1, len(info["ratios"]) + 1)
    deviation = (info["ratios"] - harmonic) / harmonic * 100
    st.caption(
        "Deviation from a plain harmonic series (1 : 2 : 3 …): "
        + ", ".join(f"{d:+.0f}%" for d in deviation[1:])
        + ". That mistuning is the fingerprint of baryons in the early universe."
    )


# ---------------------------------------------------------------------------
# mode 5 -- FIRAS blackbody
# ---------------------------------------------------------------------------

else:
    st.subheader("The most perfect blackbody ever measured")
    st.markdown(
        "Before the ripples, there is the spectrum itself. COBE's FIRAS "
        "instrument measured the CMB's brightness across frequency in 1990 and "
        "found a blackbody at 2.725 K with no detectable deviation &mdash; the "
        "error bars are smaller than the width of the plotted curve. Sonified, "
        "the monopole is a smooth arc. The **residuals** are where it gets "
        "interesting: they scatter around zero within their uncertainties, and "
        "they sound like it."
    )

    firas = get_firas()
    blackbody = data.planck_blackbody(firas.x, 2.725)

    channel = st.sidebar.radio(
        "What to sonify",
        ["Monopole spectrum", "Residuals from the blackbody"],
        key="bb_channel",
        help="The pitch mapping rescales whatever it is given to fill the "
        "pitch range, so the residuals are audible at full range despite "
        "being ~200 ppm of the signal.",
    )
    # The residual series has one strong outlier at the high-frequency end;
    # clipping by default keeps it from squashing the other 42 points into a
    # narrow band of pitches.
    opts = note_controls(
        "bb",
        {
            "spacing": 0.12,
            "duration": 0.40,
            "pitch": (220, 1760),
            "clip": channel.startswith("Residuals"),
        },
    )

    residual_kjy = firas.meta["residual_kJy"]
    uncertainty = firas.meta["uncertainty_kJy"]
    peak_intensity = float(np.max(firas.y))

    columns = st.columns(4)
    columns[0].metric("Temperature", "2.725 K")
    columns[1].metric("Data points", f"{len(firas)}")
    columns[2].metric(
        "Residual RMS", f"{np.std(residual_kjy):.0f} kJy/sr"
    )
    columns[3].metric(
        "as fraction of peak", f"{np.std(residual_kjy)/1000/peak_intensity*1e6:.0f} ppm"
    )

    show(plots.plot_firas(firas, model=blackbody))

    if channel.startswith("Monopole"):
        x_values, y_values = firas.x, firas.y
        filename = "cmb_firas_monopole.wav"
        hint = (
            "**Listen for:** one clean arc. Pitch rises to the peak of the "
            "blackbody near 5.4 cm⁻¹ (about 160 GHz) and falls away on the "
            "Wien side. No structure, because there is none to hear."
        )
    else:
        x_values, y_values = firas.x, residual_kjy
        filename = "cmb_firas_residuals.wav"
        hint = (
            "**Listen for:** noise. The residuals scatter within their error "
            "bars with no pattern, which is exactly the point &mdash; any real "
            "distortion of the CMB spectrum would have shown up as a shape here."
        )

    with st.spinner("Rendering with Astronify…"):
        try:
            result = render_notes(x_values, y_values, opts)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not render: {exc}")
            st.stop()

    audio_block(result.wav, filename, f"{result.n_notes} notes · {result.duration:.1f} s")
    show(plots.plot_pitch_track(result, y_label=firas.y_label))
    st.info(hint)

    provenance(
        f"**{firas.label}** &mdash; {firas.source}.",
        "The blackbody curve is computed from Planck's law at 2.725 K; it "
        "reproduces the tabulated monopole to 2×10⁻³ % once the published "
        "residuals are added back.",
    )


# ---------------------------------------------------------------------------
# footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "Note-based sonification by [Astronify](https://astronify.readthedocs.io) "
    "(Space Telescope Science Institute). Data: ESA Planck Legacy Archive "
    "(Planck 2018 results), NASA LAMBDA (WMAP DR5; COBE/FIRAS, Fixsen et al. "
    "1996). Sonification is an interpretation of data, not a recording &mdash; "
    "space is silent, and every frequency here has been shifted by many tens of "
    "octaves to reach human hearing."
)
