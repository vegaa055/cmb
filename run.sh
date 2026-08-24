#!/usr/bin/env bash
# Launch the CMB sonification app.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="$here/.venv/Scripts/python.exe"
[ -x "$venv" ] || venv="$here/.venv/bin/python"
if [ ! -x "$venv" ]; then
    echo "No .venv found. Creating one with Python 3.11..."
    uv venv --python 3.11 "$here/.venv"
    uv pip install --python "$venv" -r "$here/requirements.txt"
fi
exec "$venv" -m streamlit run "$here/app.py"
