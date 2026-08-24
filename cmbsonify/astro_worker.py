"""Subprocess entry point that renders a series to WAV with Astronify.

Astronify drives `pyo`, which owns a process-global audio server.  Running it
inside the long-lived Streamlit process risks one browser session's render
colliding with another's, and any `pyo` fault would take the whole app down.
Rendering in a throwaway subprocess keeps that blast radius at zero and keeps
pyo's chatty stdout out of the app.

Usage:  python astro_worker.py <params.npz> <out.wav> <out_meta.npz>
"""

from __future__ import annotations

import sys
import warnings

warnings.filterwarnings("ignore")


def main(param_path: str, wav_path: str, meta_path: str) -> int:
    import numpy as np
    from astropy.table import Table
    from astronify.series import SoniSeries

    with np.load(param_path, allow_pickle=True) as params:
        x = np.asarray(params["x"], dtype=float)
        y = np.asarray(params["y"], dtype=float)
        opts = params["opts"].item()

    # Astronify derives note onsets from the median time step, so a degenerate
    # x axis (duplicated or descending values) has to be replaced by an index.
    if x.size < 2 or not np.all(np.diff(x) > 0) or np.median(np.diff(x)) <= 0:
        x = np.arange(x.size, dtype=float)

    series = SoniSeries(Table({"time": x, "flux": y}))
    series.note_duration = float(opts["note_duration"])
    series.note_spacing = float(opts["note_spacing"])
    series.gain = float(opts["gain"])

    pitch_args = {
        "pitch_range": [float(opts["pitch_lo"]), float(opts["pitch_hi"])],
        "center_pitch": float(opts["center_pitch"]),
        "zero_point": opts["zero_point"],
        "stretch": opts["stretch"],
        "invert": bool(opts["invert"]),
    }
    if opts.get("minmax_percent") is not None:
        pitch_args["minmax_percent"] = list(opts["minmax_percent"])
    series.pitch_mapper.pitch_map_args = pitch_args

    series.sonify()
    series.write(wav_path)

    np.savez(
        meta_path,
        pitch=np.asarray(series.data["asf_pitch"], dtype=float),
        onsets=np.asarray(series.data["asf_onsets"], dtype=float),
        time=np.asarray(series.data["time"], dtype=float),
        flux=np.asarray(series.data["flux"], dtype=float),
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
