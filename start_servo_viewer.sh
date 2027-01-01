#!/usr/bin/env bash
# SO-ARM101 servo dashboard launcher. It does not connect to hardware by itself.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONDA_SH="$HOME/miniforge3/etc/profile.d/conda.sh"
SEEED_SDK_DIR="$HOME/Seeed_RoboController"

if [[ ! -f "$CONDA_SH" ]]; then
    printf '%s\n' '找不到 Miniforge，请确认 ~/miniforge3 的安装路径。' >&2
    exit 1
fi
if [[ ! -d "$SEEED_SDK_DIR/scservo_sdk" ]]; then
    printf '%s\n' "找不到 Seeed 舵机 SDK：$SEEED_SDK_DIR/scservo_sdk" >&2
    exit 1
fi

source "$CONDA_SH"
conda activate lerobot
export PYTHONPATH="$SEEED_SDK_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$SCRIPT_DIR"
if [[ "${1:-}" == "--rgb-hover" ]]; then
    shift
    exec python -m rua.rgb_hover "$@"
fi
if [[ "${1:-}" == "--height" ]]; then
    exec python -m rua.handeye_capture "$@"
fi
if [[ "${1:-}" == "--handeye" ]]; then
    shift
    exec python -m rua.handeye_capture "$@"
fi
exec python -m rua "$@"
