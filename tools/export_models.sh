#!/usr/bin/env bash
set -euo pipefail
if (( $# != 5 )); then
    echo "Usage: $0 SOURCE_ROOT CHECKPOINT CODEC_DIR OUTPUT_DIR {base8|dmd4}" >&2
    exit 2
fi
export LEAN_TTS_SOURCE_ROOT
LEAN_TTS_SOURCE_ROOT="$(realpath "$1")"
checkpoint="$(realpath "$2")"
codec="$(realpath "$3")"
output="$(realpath -m "$4")"
case "$5" in
    base8) branches=3; steps=8 ;;
    dmd4) branches=1; steps=4 ;;
    *) echo "Unknown preset: $5" >&2; exit 2 ;;
esac
[[ ! -e "$output" ]] || { echo "Output exists: $output" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d "$(dirname "$output")/.onnx-build.XXXXXXXX")"
trap 'echo "Build files retained in $work" >&2' ERR
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
unset ONNX_REUSE
py="${PYTHON:-python}"
"$py" "$here/export/export.py" "$checkpoint" "$work" "$branches"
"$py" "$here/export/export_append.py" "$checkpoint" "$work" "$branches"
"$py" "$here/export/export_precomputed.py" "$checkpoint" "$work" "$branches" "$steps"
rm "$work/flow_cached.onnx"
cp "$codec/"{redae_encoder,redae_decoder}.onnx "$work/"
cp "$LEAN_TTS_SOURCE_ROOT/redae_repro/SIM-EXP/tiny_hanzi_w384_f5text_rawtext/vocab.txt" "$work/"
"$py" "$here/make_manifest.py" "$work" "$5" "$(basename "$checkpoint")"
mv -Tn "$work" "$output"
[[ ! -e "$work" ]] || { echo "Output appeared during export: $output" >&2; exit 1; }
