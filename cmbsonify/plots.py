"""Matplotlib figures for the Streamlit front end.

Every figure is built on a transparent background with light foreground colours
so it sits correctly on the app's dark theme.
"""

from __future__ import annotations

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

__all__ = [
    "CMB_CMAP",
    "plot_spectrum",
    "plot_pitch_track",
    "plot_sky_scan",
    "plot_patch",
    "plot_mollweide",
    "plot_firas",
    "plot_audio_spectrum",
    "plot_peak_chord",
]

FG = "#d6dbe4"
MUTED = "#8b93a3"
GRID = "#2a3040"
ACCENT = "#5ec8f2"
ACCENT2 = "#f2a65e"
ACCENT3 = "#c78bf2"

#: The blue-white-red ramp everyone recognises from Planck and WMAP press images.
CMB_CMAP = LinearSegmentedColormap.from_list(
    "cmb",
    ["#08039b", "#1a7ae8", "#63d0f5", "#f2f2f2", "#f8d34a", "#ec6f2b", "#8c0303"],
)


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("none")
    ax.figure.patch.set_alpha(0.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=FG, fontsize=11, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    return ax


def _legend(ax):
    legend = ax.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    return legend


def plot_spectrum(spec, log_x=False, peaks=None, span=None, figsize=(9, 3.6)):
    """The angular power spectrum, optionally with peaks and the sonified span."""
    fig, ax = plt.subplots(figsize=figsize)

    if spec.yerr is not None and np.any(spec.yerr > 0):
        ax.fill_between(
            spec.x,
            spec.y - spec.yerr,
            spec.y + spec.yerr,
            color=ACCENT,
            alpha=0.20,
            linewidth=0,
            label="1$\\sigma$ uncertainty",
        )
    ax.plot(spec.x, spec.y, color=ACCENT, linewidth=1.1, label="measured")
    if spec.model is not None:
        ax.plot(spec.x, spec.model, color=ACCENT2, linewidth=1.2, alpha=0.9,
                label="best-fit $\\Lambda$CDM")

    if peaks is not None and len(peaks[0]):
        peak_ell, peak_height = np.asarray(peaks[0]), np.asarray(peaks[1])
        # The theory curve runs further than some of the data products, so drop
        # any peak that would be marked outside the plotted range.
        inside = (peak_ell >= spec.x.min()) & (peak_ell <= spec.x.max())
        peak_ell, peak_height = peak_ell[inside], peak_height[inside]
        ax.plot(peak_ell, peak_height, "v", color=ACCENT3, markersize=7,
                label="acoustic peaks")
        for i, (pe, ph) in enumerate(zip(peak_ell, peak_height), start=1):
            ax.annotate(f"{i}", (pe, ph), textcoords="offset points",
                        xytext=(0, 10), ha="center", color=ACCENT3, fontsize=8)

    if span is not None:
        ax.axvspan(span[0], span[1], color=FG, alpha=0.06, linewidth=0)

    if log_x:
        ax.set_xscale("log")
    _style(ax, title=spec.label, xlabel=spec.x_label, ylabel=spec.y_label)
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_pitch_track(result, x_label="", y_label="", figsize=(9, 3.2)):
    """Data value and the pitch it was mapped to, side by side in time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    ax1.plot(result.onsets, result.flux, color=ACCENT, linewidth=1.0)
    _style(ax1, ylabel=y_label or "data value")

    ax2.plot(result.onsets, result.pitch, color=ACCENT2, linewidth=1.0)
    _style(ax2, xlabel="playback time [s]", ylabel="pitch [Hz]")

    fig.suptitle(
        f"{result.n_notes} notes over {result.duration:.1f} s",
        color=FG, fontsize=11,
    )
    fig.tight_layout()
    return fig


def plot_sky_scan(scan, figsize=(9, 3.0)):
    """Temperature along the scan path."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(scan.arclength_deg, scan.temperature_uK, color=ACCENT, linewidth=0.9)
    ax.axhline(0.0, color=MUTED, linewidth=0.7, alpha=0.5)
    rms = float(np.nanstd(scan.temperature_uK))
    ax.fill_between(
        scan.arclength_deg, -rms, rms, color=FG, alpha=0.06, linewidth=0,
        label=f"$\\pm$RMS = {rms:.0f} $\\mu$K",
    )
    _style(
        ax,
        title=scan.label,
        xlabel="angular distance along scan [deg]",
        ylabel=r"$\Delta T\ [\mu K]$",
    )
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_patch(patch, row_fraction=None, figsize=(5.4, 5.0)):
    """The simulated sky patch, with the scan line drawn on it."""
    fig, ax = plt.subplots(figsize=figsize)
    grid = patch["map"]
    extent = [0, patch["size_deg"], 0, patch["size_deg"]]
    limit = 3.0 * grid.std()
    image = ax.imshow(
        grid, origin="lower", extent=extent, cmap=CMB_CMAP,
        vmin=-limit, vmax=limit, interpolation="bilinear",
    )
    if row_fraction is not None:
        y = row_fraction * patch["size_deg"]
        ax.axhline(y, color="#ffffff", linewidth=1.4, alpha=0.85)
        ax.axhline(y, color="#000000", linewidth=0.5, alpha=0.6)

    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label(r"$\Delta T\ [\mu K]$", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor(GRID)

    _style(ax, title=patch["label"], xlabel="degrees", ylabel="degrees")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_mollweide(sky, scan=None, n_lon=720, n_lat=360, figsize=(9, 4.8)):
    """Full-sky Mollweide view of a HEALPix map, with the scan track overlaid.

    The map is resampled onto a regular longitude/latitude grid rather than
    drawn pixel by pixel; at this figure size the difference is invisible and
    it avoids needing a HEALPix-aware renderer.
    """
    from astropy import units as u
    from astropy_healpix import HEALPix

    hp = HEALPix(nside=sky["nside"], order=sky["order"])
    lon = np.linspace(180.0, -180.0, n_lon)  # galactic longitude increases left
    lat = np.linspace(-90.0, 90.0, n_lat)
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    values = np.asarray(sky["values"], dtype=float)
    image = hp.interpolate_bilinear_lonlat(
        (lon_grid.ravel() % 360.0) * u.deg, lat_grid.ravel() * u.deg, values
    )
    image = np.asarray(image, dtype=float).reshape(lat_grid.shape)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="mollweide")
    limit = float(np.nanpercentile(np.abs(image), 99.0))
    mesh = ax.pcolormesh(
        np.deg2rad(lon_grid), np.deg2rad(lat_grid), image,
        cmap=CMB_CMAP, vmin=-limit, vmax=limit, shading="auto", rasterized=True,
    )

    if scan is not None:
        track_lon = ((scan.galactic_l + 180.0) % 360.0) - 180.0
        # Break the polyline where it wraps around the edge of the projection.
        jump = np.abs(np.diff(track_lon)) > 180.0
        segments = np.split(np.arange(track_lon.size), np.where(jump)[0] + 1)
        for k, seg in enumerate(segments):
            if seg.size < 2:
                continue
            ax.plot(
                np.deg2rad(-track_lon[seg]), np.deg2rad(scan.galactic_b[seg]),
                color="#00ff9c", linewidth=1.6, alpha=0.95,
                label="scan path" if k == 0 else None,
            )
        ax.plot(
            np.deg2rad(-track_lon[0]), np.deg2rad(scan.galactic_b[0]),
            "o", color="#00ff9c", markersize=6,
        )
        _legend(ax)

    bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.045, pad=0.06)
    bar.set_label(r"$\Delta T\ [\mu K]$", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor(GRID)

    ax.set_title(sky["label"], color=FG, fontsize=11, pad=14)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xticklabels([])
    fig.patch.set_alpha(0.0)
    fig.tight_layout()
    return fig


def plot_firas(spec, model=None, figsize=(9, 3.6)):
    """FIRAS monopole against a blackbody, with residuals underneath."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1.4]}
    )

    ax1.plot(spec.x, spec.y, "o", color=ACCENT, markersize=4.5, label="FIRAS monopole")
    if model is not None:
        ax1.plot(spec.x, model, color=ACCENT2, linewidth=1.4,
                 label="2.725 K blackbody")
    _style(ax1, title=spec.label, ylabel=spec.y_label)
    _legend(ax1)

    residual = spec.meta["residual_kJy"]
    sigma = spec.meta["uncertainty_kJy"]
    ax2.errorbar(spec.x, residual, yerr=sigma, fmt="o", color=ACCENT3,
                 markersize=3.5, elinewidth=1.0, capsize=2)
    ax2.axhline(0.0, color=MUTED, linewidth=0.8, alpha=0.6)
    _style(ax2, xlabel=spec.x_label, ylabel="residual\n[kJy/sr]")

    fig.tight_layout()
    return fig


def plot_audio_spectrum(samples, sample_rate, freq_range=None, peak_freqs=None,
                        target=None, figsize=(9, 3.2)):
    """Measured spectrum of the rendered audio, against what was asked for.

    This is the check that the synthesis did what it claims. Two things make
    the structure visible where a naive FFT plot hides it: random-phase noise
    scatters roughly 100% bin to bin, so the spectrum needs heavy smoothing
    before an envelope emerges, and the axes have to be cropped to the band
    that was actually synthesised -- over a full 12-decade y-axis a 1.5x
    resonance is a flat line.
    """
    data = np.asarray(samples, dtype=float)
    if data.ndim == 2:
        data = data.mean(axis=1)
    n = min(data.size, 1 << 19)
    spectrum = np.abs(np.fft.rfft(data[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    if freq_range is None:
        f_lo, f_hi = float(freqs[1]), float(freqs[-1])
    else:
        f_lo, f_hi = float(freq_range[0]), float(freq_range[1])
    band = (freqs >= f_lo) & (freqs <= f_hi)

    # Smooth over ~1% of the band, which cuts the Rayleigh scatter enough for
    # the acoustic peaks to stand clear of it.
    width = int(max(np.count_nonzero(band) * 0.01, 31))
    width += 1 - width % 2
    kernel = np.ones(width) / width
    smoothed = np.convolve(np.pad(spectrum, width // 2, mode="edge"), kernel,
                           mode="valid")[: spectrum.size]

    measured = smoothed[band]
    scale = measured.mean() if measured.size and measured.mean() > 0 else 1.0
    measured = measured / scale

    fig, ax = plt.subplots(figsize=figsize)

    # The target is drawn first and wide, so that where the two agree it shows
    # as a halo around the measured line rather than vanishing underneath it.
    if target is not None:
        target_f, target_a = target
        order = np.argsort(np.asarray(target_f, dtype=float))
        wanted = np.interp(freqs[band], np.asarray(target_f)[order],
                           np.asarray(target_a, dtype=float)[order])
        if wanted.mean() > 0:
            wanted = wanted / wanted.mean()
        ax.semilogy(freqs[band], np.maximum(wanted, 1e-9), color=ACCENT2,
                    linewidth=3.4, alpha=0.55, solid_capstyle="round",
                    label="target: CMB spectrum")

    ax.semilogy(freqs[band], np.maximum(measured, 1e-9), color=ACCENT,
                linewidth=1.0, label="rendered audio")

    if peak_freqs is not None and len(peak_freqs):
        for i, freq in enumerate(peak_freqs, start=1):
            if not (f_lo <= freq <= f_hi):
                continue
            ax.axvline(freq, color=ACCENT3, linewidth=0.9, alpha=0.55,
                       linestyle=":")
            ax.annotate(f"{i}", (freq, measured.max() * 1.35), ha="center",
                        color=ACCENT3, fontsize=8)

    ax.set_xlim(f_lo, f_hi)
    if measured.size:
        ax.set_ylim(measured.min() * 0.55, measured.max() * 2.2)
    _style(ax, title="Spectrum of the rendered audio (numbered: acoustic peaks)",
           xlabel="audio frequency [Hz]", ylabel="relative amplitude")
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_peak_chord(info, figsize=(9, 2.8)):
    """The peak-to-partial mapping as a stem plot."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.vlines(info["freqs"], 0, info["weights"], color=ACCENT, linewidth=2.5)
    ax.plot(info["freqs"], info["weights"], "o", color=ACCENT2, markersize=6)
    for freq, weight, ell, ratio in zip(
        info["freqs"], info["weights"], info["peak_ell"], info["ratios"]
    ):
        ax.annotate(
            f"$\\ell$={ell:.0f}\n{freq:.0f} Hz\n{ratio:.2f}$\\times$",
            (freq, weight), textcoords="offset points", xytext=(0, 9),
            ha="center", color=MUTED, fontsize=8,
        )
    ax.set_ylim(0, 1.45)
    _style(ax, title="Acoustic peaks as harmonic partials",
           xlabel="audio frequency [Hz]", ylabel="relative amplitude")
    fig.tight_layout()
    return fig
