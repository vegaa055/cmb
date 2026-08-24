# Sonifying the Cosmic Microwave Background

A Streamlit app that turns real CMB measurements into sound, using
[Astronify](https://astronify.readthedocs.io) for note-based sonification plus
two purpose-built synthesis engines.

The CMB's temperature ripples are the fossilised **sound waves** of the
photon-baryon plasma that filled the universe before recombination. The
acoustic peaks in the angular power spectrum are literally the harmonics of
that standing wave, so turning the spectrum back into audio is closer to a
change of units than to a metaphor.

```bash
./run.sh          # or: .\run.ps1 on PowerShell
```

Then open <http://localhost:8501>.

## Five modes

| Mode | Engine | What you hear |
| --- | --- | --- |
| **Power spectrum as melody** | Astronify | Each multipole becomes one note, pitch tracking $\mathcal{D}_\ell$. The acoustic peaks arrive as a melodic figure. |
| **A scan across the sky** | Astronify | A path across the microwave sky, one note per sample. Hot spots up, cold spots down. |
| **The primordial plasma** | inverse FFT | The CMB power spectrum used *as* an audio power spectrum. The acoustic peaks become audible resonances. |
| **Acoustic peaks as a chord** | additive synthesis | The peaks sounded together at their true frequency ratios &mdash; 1 : 2.4 : 3.7, not 1 : 2 : 3. |
| **COBE/FIRAS blackbody** | Astronify | The 2.725 K blackbody as a smooth arc, and its residuals as the noise they are. |

## Data

Everything except the full-sky map ships in `data/` (about 400 KB), so the app
runs offline.

| Dataset | Source | Notes |
| --- | --- | --- |
| Planck 2018 TT, TE, EE spectra | [ESA Planck Legacy Archive](https://pla.esac.esa.int) | binned and unbinned, with uncertainties |
| Planck 2018 best-fit ΛCDM theory spectra | ESA PLA | `plikHM-TTTEEE-lowl-lowE-lensing` |
| COBE/FIRAS monopole spectrum | [NASA LAMBDA](https://lambda.gsfc.nasa.gov) | Fixsen et al. 1996, ApJ 473, 576 |
| WMAP 9-year ILC map | NASA LAMBDA | HEALPix Nside 512, ~25 MB, downloaded on demand from inside the app |
| Simulated CMB patch | generated locally | flat-sky Gaussian realisation of the Planck best-fit spectrum |

The simulated patch is clearly labelled as a simulation everywhere it appears.
Its statistics match the real sky &mdash; the amplitudes come from the measured
power spectrum &mdash; but the particular hot and cold spots are not real.

## Layout

```
app.py                    Streamlit front end
cmbsonify/data.py         loaders, sky geometry, flat-sky simulation
cmbsonify/sonify.py       the three audio engines
cmbsonify/astro_worker.py subprocess that drives Astronify/pyo
cmbsonify/plots.py        matplotlib figures
verify.py                 32 checks against published values and invariants
data/                     bundled datasets; data/cache/ holds downloads
```

## Install

Astronify depends on `pyo`, which publishes no wheels past CPython 3.11 on
Windows, so the project pins a 3.11 environment. `run.sh` / `run.ps1` build it
with [uv](https://docs.astral.sh/uv/) on first launch:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

`healpy` is not used: it has no Windows wheels. Full-sky maps are handled with
`astropy-healpix` instead, and smoothing is applied along the scan track rather
than as a spherical-harmonic beam &mdash; see the note in
`data.great_circle_scan`.

## Verification

```bash
.venv/Scripts/python.exe verify.py
```

The checks that matter most:

- the first acoustic peak comes out at $\mathcal{D}_\ell = 5730\ \mu K^2$,
  matching the published value;
- all seven TT peaks are located within 3% of their published multipoles, and
  the EE peaks correctly interleave with them;
- integrating the spectrum gives a sky RMS of 112 µK, as it should;
- Planck's law reproduces the tabulated FIRAS monopole to 2×10⁻³ %;
- great-circle scans satisfy the spherical invariants (a pole crossing lands at
  exactly ±90°, an oblique path stays on one great circle to 1e-15);
- the synthesised plasma audio's own measured spectrum correlates with the CMB
  spectrum it was built from at 0.9991 in log-log, with the acoustic peaks
  standing 1.3–1.9× above the neighbouring troughs.

That last one is the important one: the app plots the rendered audio's spectrum
next to the target so you can see that the resonances you hear are the ones the
data put there.

## Honest caveats

- **Sonification is interpretation, not recording.** Space is silent. Every
  frequency here has been shifted up by many tens of octaves.
- **The phases are random.** The CMB gives us amplitudes only; the phases of
  individual primordial modes are not observable. The plasma engine draws them
  from a seeded RNG, which is why changing the seed changes the texture but not
  the spectrum. (Approach after J. Cramer's 2003 CMB sound.)
- **"Peak emphasis" is an artistic control.** At 1.0 the amplitude is
  $\sqrt{\text{power}}$, which is faithful. Above that, the peaks are being
  exaggerated to make them easier to hear.
- **The WMAP ILC map still contains the Milky Way** near the galactic plane.
  The app flags any scan path that spends time at |b| < 10°.
