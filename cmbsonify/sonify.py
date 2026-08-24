"""Turning CMB measurements into sound.

Three engines, each answering a different question.

``render_astronify``
    Astronify's note-based mapping: every data point becomes a sine tone whose
    pitch tracks the value.  This is the engine for *reading* a dataset by ear
    -- you hear the shape of the curve, point by point.

``primordial_sound``
    Direct spectral synthesis.  The CMB angular power spectrum is used as the
    power spectrum of an audio signal, so the acoustic peaks become audible
    resonances.  This is the closest thing to hearing the plasma itself, after
    John Cramer's 2003 CMB sound.

``peak_chord``
    The acoustic peaks alone, sounded together as a chord.  The peaks of
    ``D_l`` really are harmonics of a standing wave, so this makes the harmonic
    series explicit.
"""

from __future__ import annotations

import io
import pathlib
import subprocess
import sys
import tempfile
import wave

import numpy as np

__all__ = [
    "AstronifyResult",
    "AstronifyOptions",
    "render_astronify",
    "primordial_sound",
    "peak_chord",
    "find_acoustic_peaks",
    "ell_to_frequency",
    "write_wav",
    "estimated_duration",
]

_WORKER = pathlib.Path(__file__).resolve().parent / "astro_worker.py"

#: Guard rails, so a stray slider cannot ask for a 40-minute render.
MAX_NOTES = 4000
MAX_DURATION_S = 300.0


# ---------------------------------------------------------------------------
# WAV helpers
# ---------------------------------------------------------------------------


def write_wav(samples: np.ndarray, sample_rate: int = 44100, peak: float = 0.89) -> bytes:
    """Encode float samples as 16-bit PCM WAV bytes.

    ``samples`` is either 1-D (mono) or shape ``(n, 2)`` (stereo).  The signal
    is peak-normalised; silence is passed through untouched rather than being
    amplified into noise.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    n_channels = data.shape[1]

    high = np.max(np.abs(data)) if data.size else 0.0
    if high > 0:
        data = data * (peak / high)
    ints = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(n_channels)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(ints.tobytes())
    return buffer.getvalue()


def _fade(samples: np.ndarray, sample_rate: int, seconds: float = 0.08) -> np.ndarray:
    """Apply a raised-cosine fade at both ends to avoid clicks."""
    n = int(min(seconds * sample_rate, samples.shape[0] // 2))
    if n < 2:
        return samples
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    envelope = np.ones(samples.shape[0])
    envelope[:n] = ramp
    envelope[-n:] = ramp[::-1]
    if samples.ndim == 2:
        envelope = envelope[:, None]
    return samples * envelope


# ---------------------------------------------------------------------------
# Astronify engine
# ---------------------------------------------------------------------------


class AstronifyOptions(dict):
    """Options for :func:`render_astronify` (a dict, so it hashes cleanly for caching)."""

    def __init__(
        self,
        pitch_lo: float = 220.0,
        pitch_hi: float = 1760.0,
        center_pitch: float = 440.0,
        zero_point: str | float = "median",
        stretch: str = "linear",
        minmax_percent: tuple[float, float] | None = None,
        invert: bool = False,
        note_duration: float = 0.3,
        note_spacing: float = 0.05,
        gain: float = 0.06,
    ):
        super().__init__(
            pitch_lo=pitch_lo,
            pitch_hi=pitch_hi,
            center_pitch=center_pitch,
            zero_point=zero_point,
            stretch=stretch,
            minmax_percent=minmax_percent,
            invert=invert,
            # pyo builds the note envelope from breakpoints at duration - 0.1 s,
            # so anything shorter than that produces a malformed envelope.
            note_duration=max(float(note_duration), 0.15),
            note_spacing=max(float(note_spacing), 0.005),
            gain=float(np.clip(gain, 0.005, 0.5)),
        )


class AstronifyResult:
    """A rendered sonification plus the note data behind it."""

    def __init__(self, wav: bytes, pitch: np.ndarray, onsets: np.ndarray,
                 time: np.ndarray, flux: np.ndarray, duration: float):
        self.wav = wav
        self.pitch = pitch
        self.onsets = onsets
        self.time = time
        self.flux = flux
        self.duration = duration

    @property
    def n_notes(self) -> int:
        return int(self.pitch.size)


def estimated_duration(n_points: int, opts: dict) -> float:
    """Audio length in seconds for an evenly sampled series, before rendering."""
    return max(n_points - 1, 0) * float(opts["note_spacing"]) + float(opts["note_duration"])


def render_astronify(
    x: np.ndarray,
    y: np.ndarray,
    opts: dict | None = None,
    python_executable: str | None = None,
    timeout: float = 300.0,
) -> AstronifyResult:
    """Sonify ``y`` against ``x`` with Astronify, returning WAV bytes.

    The render happens in a subprocess; see :mod:`cmbsonify.astro_worker` for
    why.  Raises ``RuntimeError`` with the worker's stderr if it fails.
    """
    opts = dict(opts or AstronifyOptions())
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 2:
        raise ValueError("need at least two finite data points to sonify")
    if x.size > MAX_NOTES:
        raise ValueError(
            f"{x.size} notes exceeds the {MAX_NOTES}-note limit; resample the series first"
        )

    duration = estimated_duration(x.size, opts)
    if duration > MAX_DURATION_S:
        raise ValueError(
            f"that would render {duration:.0f} s of audio; the limit is "
            f"{MAX_DURATION_S:.0f} s -- use fewer notes or tighter spacing"
        )

    with tempfile.TemporaryDirectory(prefix="cmbsonify-") as tmp:
        tmp_path = pathlib.Path(tmp)
        param_path = tmp_path / "params.npz"
        wav_path = tmp_path / "out.wav"
        meta_path = tmp_path / "meta.npz"

        np.savez(param_path, x=x, y=y, opts=np.array(opts, dtype=object))
        completed = subprocess.run(
            [
                python_executable or sys.executable,
                str(_WORKER),
                str(param_path),
                str(wav_path),
                str(meta_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if completed.returncode != 0 or not wav_path.exists():
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"Astronify render failed:\n{detail[-2000:]}")

        wav_bytes = wav_path.read_bytes()
        # np.load hands back a lazy NpzFile that holds the file open, which on
        # Windows makes the TemporaryDirectory cleanup fail; copy and close.
        with np.load(meta_path) as meta:
            pitch = np.array(meta["pitch"])
            onsets = np.array(meta["onsets"])
            time_col = np.array(meta["time"])
            flux = np.array(meta["flux"])

    return AstronifyResult(
        wav=wav_bytes,
        pitch=pitch,
        onsets=onsets,
        time=time_col,
        flux=flux,
        duration=float(onsets[-1] + opts["note_duration"]),
    )


# ---------------------------------------------------------------------------
# Primordial plasma engine
# ---------------------------------------------------------------------------


def ell_to_frequency(
    ell: np.ndarray,
    f_min: float,
    f_max: float,
    log_scale: bool = False,
    ell_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Map multipoles onto an audio frequency range.

    ``ell_range`` fixes the endpoints of the mapping.  Passing it explicitly
    matters when converting a handful of values (the acoustic peaks, say) that
    have to land on the same scale as the full spectrum.
    """
    ell = np.asarray(ell, dtype=float)
    if ell_range is None:
        lo, hi = float(np.min(ell)), float(np.max(ell))
    else:
        lo, hi = float(ell_range[0]), float(ell_range[1])
    if hi <= lo:
        return np.full_like(ell, f_min)
    if log_scale:
        lo = max(lo, 1e-6)
        t = (np.log(np.maximum(ell, 1e-6)) - np.log(lo)) / (np.log(hi) - np.log(lo))
        return f_min * (f_max / f_min) ** t
    t = (ell - lo) / (hi - lo)
    return f_min + t * (f_max - f_min)


#: Kept for readability at the call sites inside this module.
_ell_to_frequency = ell_to_frequency


def primordial_sound(
    ell: np.ndarray,
    power: np.ndarray,
    duration: float = 20.0,
    sample_rate: int = 44100,
    f_min: float = 40.0,
    f_max: float = 3000.0,
    log_scale: bool = False,
    contrast: float = 1.0,
    expansion_octaves: float = 0.0,
    stereo_width: float = 0.35,
    seed: int | None = 0,
) -> tuple[np.ndarray, dict]:
    """Synthesise sound whose power spectrum *is* the CMB power spectrum.

    The angular power spectrum is a spectrum of standing sound waves in the
    photon-baryon plasma, so treating it as an audio power spectrum is not a
    metaphor -- it is a change of units.  Each multipole is placed at an audio
    frequency, given amplitude ``sqrt(power)`` and a random phase; the inverse
    FFT then produces the waveform.  The random phases are the honest part:
    the CMB gives us the amplitudes only, and the phases of the primordial
    modes are not observable.

    Parameters
    ----------
    ell, power
        The spectrum to sound.  ``power`` is normally ``D_l`` in micro-Kelvin
        squared; only its shape matters, the result is peak-normalised.
    contrast
        Exponent applied to the power before taking the amplitude.  1.0 is
        faithful (amplitude = sqrt(power)); higher values exaggerate the
        acoustic peaks so they are easier to pick out.  This is an artistic
        knob, not physics.
    expansion_octaves
        Glissando downwards over the clip, standing in for the stretching of
        the wavelengths as the universe expands.  0 keeps the pitch fixed.
    stereo_width
        0 gives mono; higher values decorrelate the two channels' phases.

    Returns
    -------
    samples, info
        ``samples`` has shape ``(n, 2)`` when ``stereo_width > 0``.
    """
    rng = np.random.default_rng(seed)
    ell = np.asarray(ell, dtype=float)
    power = np.asarray(power, dtype=float)

    good = np.isfinite(ell) & np.isfinite(power)
    ell, power = ell[good], power[good]
    if ell.size < 2:
        raise ValueError("need at least two spectrum points")

    duration = float(np.clip(duration, 1.0, MAX_DURATION_S))
    expansion_octaves = float(np.clip(expansion_octaves, 0.0, 6.0))

    # Playback rate falls from 1 to 2**-expansion_octaves over the clip, so the
    # source material has to be longer than the output when the glissando is on.
    n_out = int(duration * sample_rate)
    t_out = np.arange(n_out) / sample_rate
    if expansion_octaves > 0:
        k = np.log(2.0) * expansion_octaves / duration
        rate = np.exp(-k * t_out)
        source_time = (1.0 - np.exp(-k * t_out)) / k  # integral of rate
    else:
        rate = np.ones(n_out)
        source_time = t_out
    n_src = int(np.ceil(source_time[-1] * sample_rate)) + 4

    # Build the amplitude spectrum on the FFT bin grid.
    freqs = np.fft.rfftfreq(n_src, d=1.0 / sample_rate)
    mode_freq = _ell_to_frequency(ell, f_min, f_max, log_scale)
    order = np.argsort(mode_freq)
    amplitude = np.power(np.maximum(power, 0.0), 0.5 * max(contrast, 1e-3))
    spec_amp = np.interp(
        freqs, mode_freq[order], amplitude[order], left=0.0, right=0.0
    )
    spec_amp[(freqs < min(mode_freq)) | (freqs > max(mode_freq))] = 0.0
    spec_amp[0] = 0.0
    if spec_amp.size:
        spec_amp[-1] = 0.0

    channels = []
    n_channels = 2 if stereo_width > 0 else 1
    base_phase = rng.uniform(0.0, 2.0 * np.pi, size=freqs.size)
    for channel in range(n_channels):
        if channel == 0 or stereo_width <= 0:
            phase = base_phase
        else:
            jitter = rng.uniform(-np.pi, np.pi, size=freqs.size)
            phase = base_phase + float(np.clip(stereo_width, 0, 1)) * jitter
        source = np.fft.irfft(spec_amp * np.exp(1j * phase), n=n_src)
        if expansion_octaves > 0:
            idx = source_time * sample_rate
            source = np.interp(idx, np.arange(n_src), source)
            # Falling playback rate stretches the waveform and drops its
            # amplitude with it; compensate so the loudness stays level.
            source = source / np.sqrt(np.maximum(rate, 1e-6))
        else:
            source = source[:n_out]
        channels.append(source[:n_out])

    samples = np.stack(channels, axis=1) if n_channels == 2 else channels[0]
    samples = _fade(samples, sample_rate, seconds=min(0.25, duration / 8))

    info = {
        "duration": duration,
        "sample_rate": sample_rate,
        "ell_range": (float(ell.min()), float(ell.max())),
        "freq_range": (float(np.min(mode_freq)), float(np.max(mode_freq))),
        "mode_freq": mode_freq,
        "n_modes": int(ell.size),
        "expansion_octaves": expansion_octaves,
    }
    return samples, info


# ---------------------------------------------------------------------------
# Acoustic peaks as a chord
# ---------------------------------------------------------------------------


def _running_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Odd-window running mean with edge padding, preserving length."""
    window = max(int(window), 1)
    if window % 2 == 0:
        window += 1
    if window <= 1 or values.size <= window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(np.pad(values, window // 2, mode="edge"), kernel, mode="valid")


def find_acoustic_peaks(
    ell: np.ndarray, dl: np.ndarray, max_peaks: int = 7, smooth: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    """Locate the acoustic peaks of a ``D_l`` spectrum.

    Returns ``(peak_ell, peak_height)`` sorted by multipole.

    The peaks span two orders of magnitude in height -- the first towers over
    the seventh -- so searching for prominence in ``D_l`` directly finds only
    the first two or three.  Dividing by a broad running mean flattens the
    overall decline first, which puts every peak on a comparable footing, and
    the heights are then read back off the lightly smoothed spectrum.
    """
    from scipy.signal import find_peaks

    ell = np.asarray(ell, dtype=float)
    dl = np.asarray(dl, dtype=float)
    good = np.isfinite(ell) & np.isfinite(dl)
    ell, dl = ell[good], dl[good]
    if ell.size < 5:
        return np.array([]), np.array([])

    smoothed = _running_mean(dl, smooth)
    envelope = _running_mean(smoothed, max(ell.size // 6, 5))
    flat = smoothed / np.where(np.abs(envelope) > 1e-12, envelope, 1e-12)

    distance = max(ell.size // 30, 3)
    idx, _ = find_peaks(flat, prominence=0.06, distance=distance)
    if idx.size == 0:
        return np.array([]), np.array([])

    # Keep the most prominent peaks, then restore multipole order.
    order = np.argsort(flat[idx])[::-1][:max_peaks]
    idx = np.sort(idx[order])

    # Flattening shifts a maximum slightly downhill, so recover each peak's
    # position from D_l itself: snap to the nearby local maximum and refine it
    # with a parabola through the three points around it.
    half = max(distance // 2, 2)
    peak_ell, peak_height = [], []
    for i in idx:
        lo = max(i - half, 0)
        hi = min(i + half + 1, smoothed.size)
        j = lo + int(np.argmax(smoothed[lo:hi]))
        if 0 < j < smoothed.size - 1:
            y0, y1, y2 = smoothed[j - 1], smoothed[j], smoothed[j + 1]
            denominator = y0 - 2.0 * y1 + y2
            shift = 0.5 * (y0 - y2) / denominator if denominator != 0 else 0.0
            shift = float(np.clip(shift, -1.0, 1.0))
            step = ell[j + 1] - ell[j]
            peak_ell.append(ell[j] + shift * step)
            peak_height.append(y1 - 0.25 * (y0 - y2) * shift)
        else:
            peak_ell.append(ell[j])
            peak_height.append(smoothed[j])

    return np.asarray(peak_ell, dtype=float), np.asarray(peak_height, dtype=float)


def peak_chord(
    peak_ell: np.ndarray,
    peak_height: np.ndarray,
    fundamental_hz: float = 110.0,
    duration: float = 8.0,
    sample_rate: int = 44100,
    stagger: float = 0.0,
    seed: int | None = 0,
) -> tuple[np.ndarray, dict]:
    """Sound the acoustic peaks as partials of one chord.

    The first peak is placed at ``fundamental_hz`` and the others keep their
    true frequency ratios ``l_n / l_1``, so what you hear is the actual
    harmonic structure of the primordial standing waves.  Amplitudes follow the
    peak heights.

    ``stagger`` delays each successive partial by that many seconds, which lets
    you hear the harmonics enter one at a time.
    """
    rng = np.random.default_rng(seed)
    peak_ell = np.asarray(peak_ell, dtype=float)
    peak_height = np.asarray(peak_height, dtype=float)
    if peak_ell.size == 0:
        raise ValueError("no peaks to sound")

    duration = float(np.clip(duration, 1.0, MAX_DURATION_S))
    n = int(duration * sample_rate)
    t = np.arange(n) / sample_rate

    ratios = peak_ell / peak_ell[0]
    freqs = fundamental_hz * ratios
    weights = np.maximum(peak_height, 0.0)
    weights = weights / weights.max() if weights.max() > 0 else np.ones_like(weights)

    out = np.zeros(n)
    for i, (freq, weight) in enumerate(zip(freqs, weights)):
        if freq > 0.45 * sample_rate:
            continue
        phase = rng.uniform(0, 2 * np.pi)
        partial = weight * np.sin(2 * np.pi * freq * t + phase)
        start = i * stagger
        if start > 0:
            envelope = 1.0 / (1.0 + np.exp(-(t - start) / 0.12))
            partial = partial * envelope
        out += partial

    out = _fade(out, sample_rate, seconds=min(0.3, duration / 8))
    info = {
        "peak_ell": peak_ell,
        "freqs": freqs,
        "ratios": ratios,
        "weights": weights,
        "duration": duration,
    }
    return out, info
