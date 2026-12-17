#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python reproduce.py --download --output rerun
