#!/usr/bin/env bash
# Install what the Raspberry Pi needs for `python -m raingauge collect` / `infer --live`.
set -euo pipefail
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

sudo apt-get update
sudo apt-get install -y python3-pip python3-venv alsa-utils libhdf5-dev pkg-config usbutils

python3 -m venv "$REPO_DIR/venv"
"$REPO_DIR/venv/bin/pip" install --upgrade pip
"$REPO_DIR/venv/bin/pip" install -r "$REPO_DIR/requirements-pi.txt"

echo
echo "Done. Activate with: source $REPO_DIR/venv/bin/activate"
echo "Check the microphone with: arecord -l"
