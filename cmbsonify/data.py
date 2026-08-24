"""Data access for CMB sonification.

Every loader returns plain numpy arrays in documented physical units, so the
sonification layer never has to know where a dataset came from.

Real observational datasets
---------------------------
* **Planck 2018 angular power spectra** (ESA Planck Legacy Archive) -- the TT,
  TE and EE spectra plus the best-fit LCDM theory curve.
* **COBE/FIRAS monopole spectrum** (NASA LAMBDA) -- Fixsen et al. 1996, the
  measurement that pinned the CMB to a 2.725 K blackbody.
* **WMAP 9-year ILC map** (NASA LAMBDA) -- a real full-sky CMB temperature map,
  HEALPix Nside=512, about 25 MB, downloaded on demand.

Simulated dataset
-----------------
* A flat-sky Gaussian realisation drawn from the Planck best-fit spectrum.  It
  is *not* observational data, but its statistics are those of the real sky, so
  it is the honest stand-in when the full-sky map has not been downloaded.
"""

from __future__ import annotations

import pathlib
import urllib.request
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Spectrum",
    "SkyScan",
    "PLANCK_SPECTRA",
    "load_planck_spectrum",
    "load_planck_theory",
    "theory_cl",
    "load_firas",
    "planck_blackbody",
    "wmap_map_is_cached",
    "load_wmap_ilc",
    "simulate_cmb_patch",
    "great_circle_scan",
    "scan_simulated_patch",
]

PKG_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PKG_DIR.parent / "data"
CACHE_DIR = DATA_DIR / "cache"

_PLA = "https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID="
_LAMBDA = "https://lambda.gsfc.nasa.gov/data"

WMAP_ILC_URL = f"{_LAMBDA}/map/dr5/dfp/ilc/wmap_ilc_9yr_v5.fits"
WMAP_ILC_MB = 25.2

#: Planck 2018 spectra bundled with the repository.
#: key -> (filename, remote id, human label, y-axis label)
PLANCK_SPECTRA = {
    "TT-full": (
        "COM_PowerSpect_CMB-TT-full_R3.01.txt",
        "COM_PowerSpect_CMB-TT-full_R3.01.txt",
        "Planck 2018 TT (unbinned)",
        r"$\mathcal{D}_\ell^{TT}\ [\mu K^2]$",
    ),
    "TT-binned": (
        "COM_PowerSpect_CMB-TT-binned_R3.01.txt",
        "COM_PowerSpect_CMB-TT-binned_R3.01.txt",
        "Planck 2018 TT (binned)",
        r"$\mathcal{D}_\ell^{TT}\ [\mu K^2]$",
    ),
    "TE-binned": (
        "COM_PowerSpect_CMB-TE-binned_R3.02.txt",
        "COM_PowerSpect_CMB-TE-binned_R3.02.txt",
        "Planck 2018 TE (binned)",
        r"$\mathcal{D}_\ell^{TE}\ [\mu K^2]$",
    ),
    "EE-binned": (
        "COM_PowerSpect_CMB-EE-binned_R3.02.txt",
        "COM_PowerSpect_CMB-EE-binned_R3.02.txt",
        "Planck 2018 EE (binned)",
        r"$\mathcal{D}_\ell^{EE}\ [\mu K^2]$",
    ),
}

_THEORY_FILE = "COM_PowerSpect_CMB-base-theory_R3.01.txt"
_THEORY_ID = (
    "COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt"
)
_FIRAS_FILE = "firas_monopole_spec_v1.txt"
_FIRAS_URL = f"{_LAMBDA}/cobe/firas/monopole_spec/firas_monopole_spec_v1.txt"


@dataclass
class Spectrum:
    """A 1-D series ready to be sonified.

    ``x`` is the independent variable (multipole, frequency, arc length ...)
    and ``y`` is the quantity that will drive pitch.
    """

    x: np.ndarray
    y: np.ndarray
    yerr: np.ndarray | None = None
    model: np.ndarray | None = None
    label: str = ""
    x_label: str = ""
    y_label: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.x.size)

    def clip_x(self, lo: float, hi: float) -> "Spectrum":
        """Return a copy restricted to ``lo <= x <= hi``."""
        keep = (self.x >= lo) & (self.x <= hi)
        return Spectrum(
            x=self.x[keep],
            y=self.y[keep],
            yerr=None if self.yerr is None else self.yerr[keep],
            model=None if self.model is None else self.model[keep],
            label=self.label,
            x_label=self.x_label,
            y_label=self.y_label,
            source=self.source,
            meta=dict(self.meta),
        )

    def resample(self, n: int) -> "Spectrum":
        """Interpolate onto ``n`` evenly spaced points in ``x``."""
        if n >= self.x.size:
            return self
        new_x = np.linspace(self.x[0], self.x[-1], n)
        order = np.argsort(self.x)
        return Spectrum(
            x=new_x,
            y=np.interp(new_x, self.x[order], self.y[order]),
            yerr=None
            if self.yerr is None
            else np.interp(new_x, self.x[order], self.yerr[order]),
            model=None
            if self.model is None
            else np.interp(new_x, self.x[order], self.model[order]),
            label=self.label,
            x_label=self.x_label,
            y_label=self.y_label,
            source=self.source,
            meta=dict(self.meta),
        )


@dataclass
class SkyScan:
    """Temperature samples taken along a path across the sky."""

    arclength_deg: np.ndarray
    temperature_uK: np.ndarray
    galactic_l: np.ndarray
    galactic_b: np.ndarray
    label: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)

    def as_spectrum(self) -> Spectrum:
        return Spectrum(
            x=self.arclength_deg,
            y=self.temperature_uK,
            label=self.label,
            x_label="angular distance along scan [deg]",
            y_label=r"$\Delta T\ [\mu K]$",
            source=self.source,
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# download helpers
# ---------------------------------------------------------------------------


def _fetch(url: str, dest: pathlib.Path, progress=None, chunk: int = 1 << 20) -> pathlib.Path:
    """Download ``url`` to ``dest`` atomically, reporting progress in bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cmb-sonification/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with open(tmp, "wb") as handle:
            while True:
                block = response.read(chunk)
                if not block:
                    break
                handle.write(block)
                done += len(block)
                if progress is not None:
                    progress(done, total)
    tmp.replace(dest)
    return dest


def _local_or_download(filename: str, url: str, progress=None) -> pathlib.Path:
    """Prefer the bundled copy in ``data/``, then the cache, then the network."""
    bundled = DATA_DIR / filename
    if bundled.exists():
        return bundled
    cached = CACHE_DIR / filename
    if cached.exists():
        return cached
    return _fetch(url, cached, progress=progress)


# ---------------------------------------------------------------------------
# Planck power spectra
# ---------------------------------------------------------------------------


def load_planck_spectrum(key: str = "TT-full") -> Spectrum:
    """Load a Planck 2018 angular power spectrum.

    Columns are ``l, Dl, -dDl, +dDl`` plus, for the binned products, the
    best-fit model.  ``Dl = l(l+1)C_l / 2pi`` in micro-Kelvin squared.
    """
    if key not in PLANCK_SPECTRA:
        raise KeyError(
            f"unknown Planck spectrum {key!r}; choose from {sorted(PLANCK_SPECTRA)}"
        )
    filename, remote_id, label, y_label = PLANCK_SPECTRA[key]
    path = _local_or_download(filename, _PLA + remote_id)
    table = np.loadtxt(path)
    # The published errors are asymmetric; their mean is a fine symmetric
    # stand-in for drawing an error band.
    yerr = 0.5 * (table[:, 2] + table[:, 3]) if table.shape[1] >= 4 else None
    model = table[:, 4] if table.shape[1] >= 5 else None
    return Spectrum(
        x=table[:, 0],
        y=table[:, 1],
        yerr=yerr,
        model=model,
        label=label,
        x_label=r"multipole moment $\ell$",
        y_label=y_label,
        source="ESA Planck Legacy Archive (Planck 2018 release)",
        meta={"kind": key, "file": path.name},
    )


def load_planck_theory() -> dict[str, np.ndarray]:
    """Best-fit LCDM theory spectra (TT, TE, EE, BB, PP) in micro-Kelvin squared."""
    path = _local_or_download(_THEORY_FILE, _PLA + _THEORY_ID)
    table = np.loadtxt(path)
    return {
        "ell": table[:, 0],
        "TT": table[:, 1],
        "TE": table[:, 2],
        "EE": table[:, 3],
        "BB": table[:, 4],
        "PP": table[:, 5],
    }


def theory_cl(ell_max: int = 2500) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ell, C_l)`` in micro-Kelvin squared for ``ell = 0..ell_max``.

    The published table starts at l = 2.  The monopole and dipole are left at
    zero, which is what any CMB analysis does anyway: they are dominated by the
    absolute temperature and by our motion through the CMB rest frame, not by
    primordial structure.
    """
    theory = load_planck_theory()
    ell_full = np.arange(ell_max + 1, dtype=float)
    cl = np.zeros_like(ell_full)
    src_ell = theory["ell"].astype(int)
    keep = src_ell <= ell_max
    l_used = src_ell[keep]
    dl_used = theory["TT"][keep]
    cl[l_used] = 2.0 * np.pi * dl_used / (l_used * (l_used + 1.0))
    return ell_full, cl


# ---------------------------------------------------------------------------
# COBE / FIRAS
# ---------------------------------------------------------------------------


def load_firas() -> Spectrum:
    """COBE/FIRAS CMB monopole spectrum (Fixsen et al. 1996, Table 4).

    File columns: frequency [1/cm], monopole [MJy/sr], residual [kJy/sr],
    1-sigma uncertainty [kJy/sr], modelled Galaxy spectrum [kJy/sr].
    """
    path = _local_or_download(_FIRAS_FILE, _FIRAS_URL)
    table = np.loadtxt(path)
    return Spectrum(
        x=table[:, 0],
        y=table[:, 1],
        yerr=table[:, 3] / 1000.0,  # kJy/sr -> MJy/sr
        label="COBE/FIRAS CMB monopole",
        x_label=r"frequency [cm$^{-1}$]",
        y_label="intensity [MJy/sr]",
        source="NASA LAMBDA; Fixsen et al. 1996, ApJ 473, 576",
        meta={
            "residual_kJy": table[:, 2],
            "uncertainty_kJy": table[:, 3],
            "galaxy_kJy": table[:, 4],
            "T_cmb_K": 2.725,
        },
    )


def planck_blackbody(nu_icm: np.ndarray, temperature_k: float = 2.725) -> np.ndarray:
    """Blackbody intensity in MJy/sr for frequencies given in 1/cm."""
    h = 6.62607015e-34
    c = 2.99792458e8
    k_b = 1.380649e-23
    nu_hz = np.asarray(nu_icm, dtype=float) * 100.0 * c
    x = h * nu_hz / (k_b * temperature_k)
    b_nu = (2.0 * h * nu_hz**3 / c**2) / np.expm1(x)  # W m^-2 sr^-1 Hz^-1
    return b_nu * 1e20  # -> MJy/sr


# ---------------------------------------------------------------------------
# WMAP full-sky map
# ---------------------------------------------------------------------------


def wmap_map_path() -> pathlib.Path:
    return CACHE_DIR / "wmap_ilc_9yr_v5.fits"


def wmap_map_is_cached() -> bool:
    return wmap_map_path().exists()


def load_wmap_ilc(progress=None) -> dict:
    """Load the WMAP 9-year Internal Linear Combination CMB map.

    Returns the HEALPix ``values`` in micro-Kelvin together with ``nside`` and
    ordering.  Downloads about 25 MB the first time it is called.
    """
    from astropy.io import fits

    path = wmap_map_path()
    if not path.exists():
        _fetch(WMAP_ILC_URL, path, progress=progress)

    with fits.open(path) as hdul:
        hdu = hdul[1]
        header = hdu.header
        columns = [c.name for c in hdu.columns]
        # The ILC product stores temperature in the first column; stay tolerant
        # about its exact spelling across LAMBDA releases.
        name = next(
            (c for c in columns if c.upper().startswith(("TEMP", "I_STOKES", "SIGNAL"))),
            columns[0],
        )
        raw = np.asarray(hdu.data[name]).astype(np.float64).ravel()
        nside = int(header.get("NSIDE", 512))
        order = str(header.get("ORDERING", "NESTED")).strip().lower()
        unit = str(header.get("TUNIT1", "mK")).strip().lower()

    scale = 1000.0 if unit.startswith("mk") else 1.0  # -> micro-Kelvin
    return {
        "values": raw * scale,
        "nside": nside,
        "order": "nested" if order.startswith("nest") else "ring",
        "label": "WMAP 9-year ILC CMB map",
        "source": "NASA LAMBDA (WMAP DR5), Bennett et al. 2013",
        "unit": "uK",
        "npix": raw.size,
    }


# ---------------------------------------------------------------------------
# simulated sky
# ---------------------------------------------------------------------------


def simulate_cmb_patch(
    size_deg: float = 20.0,
    n_pix: int = 512,
    ell_max: int = 2500,
    seed: int | None = 0,
    beam_fwhm_arcmin: float = 5.0,
) -> dict:
    """Draw a flat-sky Gaussian realisation of the Planck best-fit spectrum.

    This is a simulation, not data.  The point is that its statistics -- the
    characteristic degree-scale hot and cold blobs -- are those of the real sky,
    because the amplitudes come from the measured power spectrum.

    The Fourier amplitudes are given the shape of ``C_l``, then the map is
    rescaled so its variance matches ``sum (2l+1) C_l / 4pi`` over the
    multipoles included.  Fixing the normalisation this way sidesteps the usual
    FFT convention traps and is exact in the flat-sky limit.
    """
    rng = np.random.default_rng(seed)
    ell_grid, cl = theory_cl(ell_max)

    size_rad = np.deg2rad(size_deg)
    pix_rad = size_rad / n_pix
    # Fourier wavenumbers in cycles per radian; multipole l = 2*pi*k.
    k = np.fft.fftfreq(n_pix, d=pix_rad)
    kx, ky = np.meshgrid(k, k, indexing="xy")
    ell_2d = 2.0 * np.pi * np.hypot(kx, ky)

    cl_2d = np.interp(ell_2d, ell_grid, cl, left=0.0, right=0.0)
    cl_2d[ell_2d > ell_max] = 0.0

    beam_1d = np.ones_like(ell_grid)
    if beam_fwhm_arcmin > 0:
        sigma = np.deg2rad(beam_fwhm_arcmin / 60.0) / np.sqrt(8.0 * np.log(2.0))
        cl_2d = cl_2d * np.exp(-((ell_2d * sigma) ** 2))
        beam_1d = np.exp(-((ell_grid * sigma) ** 2))

    noise = rng.normal(size=(n_pix, n_pix)) + 1j * rng.normal(size=(n_pix, n_pix))
    patch = np.fft.ifft2(noise * np.sqrt(cl_2d)).real

    # Normalise to the exact theoretical RMS of the multipoles included.
    keep = (ell_grid >= 2) & (ell_grid <= ell_max)
    target_var = np.sum(
        (2 * ell_grid[keep] + 1) * cl[keep] * beam_1d[keep]
    ) / (4.0 * np.pi)
    current = patch.std()
    if current > 0:
        patch *= np.sqrt(target_var) / current

    return {
        "map": patch,  # micro-Kelvin
        "size_deg": size_deg,
        "n_pix": n_pix,
        "pix_arcmin": size_deg * 60.0 / n_pix,
        "label": f"Simulated CMB patch ({size_deg:g} deg across, seed {seed})",
        "source": "Gaussian realisation of the Planck 2018 best-fit LCDM spectrum",
        "rms_uK": float(patch.std()),
        "beam_fwhm_arcmin": beam_fwhm_arcmin,
    }


def scan_simulated_patch(
    patch: dict, row_fraction: float = 0.5, n_samples: int = 400
) -> SkyScan:
    """Take a straight horizontal cut across a simulated patch."""
    grid = patch["map"]
    n_pix = grid.shape[0]
    row = int(np.clip(round(row_fraction * (n_pix - 1)), 0, n_pix - 1))
    cols = np.linspace(0, n_pix - 1, n_samples)
    values = np.interp(cols, np.arange(n_pix), grid[row])
    arc = cols / (n_pix - 1) * patch["size_deg"]
    return SkyScan(
        arclength_deg=arc,
        temperature_uK=values,
        galactic_l=np.full(n_samples, np.nan),
        galactic_b=np.full(n_samples, np.nan),
        label=f"Cut across {patch['label']}",
        source=patch["source"],
        meta={"row": row, "simulated": True},
    )


def _great_circle_lonlat(
    start_l_deg: float, start_b_deg: float, heading_deg: float, arc_deg, n: int
):
    """Longitude/latitude in degrees along a great circle, in galactic coords.

    ``heading_deg`` is measured at the starting point: 0 heads towards
    increasing latitude, 90 towards increasing longitude.
    """
    lon0 = np.deg2rad(start_l_deg)
    lat0 = np.deg2rad(start_b_deg)
    heading = np.deg2rad(heading_deg)

    # Orthonormal frame at the start point.
    u = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    north = np.array(
        [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)]
    )
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    tangent = np.cos(heading) * north + np.sin(heading) * east

    s = np.deg2rad(np.linspace(0.0, arc_deg, n))
    points = np.outer(np.cos(s), u) + np.outer(np.sin(s), tangent)
    lon = np.rad2deg(np.arctan2(points[:, 1], points[:, 0])) % 360.0
    lat = np.rad2deg(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
    return np.rad2deg(s), lon, lat


def great_circle_scan(
    sky: dict,
    start_l_deg: float = 0.0,
    start_b_deg: float = 0.0,
    heading_deg: float = 90.0,
    arc_deg: float = 360.0,
    n_samples: int = 600,
    smooth_fwhm_deg: float = 0.0,
    oversample: int = 8,
) -> SkyScan:
    """Sample a HEALPix sky map along a great circle.

    Sampling is bilinear, so the scan is not quantised onto pixel centres.

    Smoothing is applied as a Gaussian filter *along the scan*, after
    oversampling the path.  A true spherical beam would need a full harmonic
    transform (healpy, which has no Windows wheels); a 1-D filter is all this
    needs, since its only job is to tame pixel-scale noise before the values
    become notes.  ``smooth_fwhm_deg`` is therefore an along-track width.
    """
    from astropy import units as u
    from astropy_healpix import HEALPix

    dense_n = max(n_samples * max(int(oversample), 1), n_samples)
    arc_dense, lon, lat = _great_circle_lonlat(
        start_l_deg, start_b_deg, heading_deg, arc_deg, dense_n
    )

    hp = HEALPix(nside=sky["nside"], order=sky["order"])
    values = np.asarray(sky["values"], dtype=float)
    temps = np.asarray(
        hp.interpolate_bilinear_lonlat(lon * u.deg, lat * u.deg, values), dtype=float
    )

    if smooth_fwhm_deg > 0 and dense_n > 1:
        step_deg = arc_dense[1] - arc_dense[0]
        sigma_pix = (smooth_fwhm_deg / 2.3548200450309493) / max(step_deg, 1e-9)
        if sigma_pix > 0.5:
            temps = _gaussian_filter_1d(temps, sigma_pix, wrap=np.isclose(arc_deg, 360.0))

    # Decimate the temperatures back down to the requested number of notes, but
    # recompute the coordinates from the great circle rather than interpolating
    # them: latitude turns a corner at the poles, and interpolating across that
    # cusp would report a pole crossing as 89.95 degrees.
    idx = np.linspace(0, dense_n - 1, n_samples)
    temps_out = np.interp(idx, np.arange(dense_n), temps)
    arc, lon_out, lat_out = _great_circle_lonlat(
        start_l_deg, start_b_deg, heading_deg, arc_deg, n_samples
    )

    return SkyScan(
        arclength_deg=arc,
        temperature_uK=temps_out,
        galactic_l=lon_out,
        galactic_b=lat_out,
        label=(
            f"{sky['label']}: great circle from (l, b) = "
            f"({start_l_deg:g}, {start_b_deg:g}), heading {heading_deg:g}"
        ),
        source=sky["source"],
        meta={
            "simulated": False,
            "smooth_fwhm_deg": smooth_fwhm_deg,
            "arc_deg": arc_deg,
        },
    )


def _gaussian_filter_1d(values: np.ndarray, sigma_pix: float, wrap: bool = False) -> np.ndarray:
    """Gaussian smoothing along a 1-D track, without a scipy dependency."""
    radius = int(np.ceil(4.0 * sigma_pix))
    if radius < 1:
        return values
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_pix) ** 2)
    kernel /= kernel.sum()
    mode = "wrap" if wrap else "edge"
    padded = np.pad(values, radius, mode=mode)
    return np.convolve(padded, kernel, mode="valid")
