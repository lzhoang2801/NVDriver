#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FF=${FFMPEG:-/opt/local/bin/ffmpeg}
DATA="$ROOT/tests/data"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$DATA"

gen() {
  local name=$1 size=$2 frames=$3 pix=$4 depth=$5 params=$6
  "$FF" -y -hide_banner -loglevel error -f lavfi -i "testsrc2=size=$size:rate=24" -frames:v "$frames" \
    -c:v libx265 -pix_fmt "$pix" -x265-params "log-level=error:$params" "$DATA/$name.hevc"
  "$FF" -hide_banner -loglevel trace -i "$DATA/$name.hevc" -c copy -bsf:v trace_headers -f null - >"$WORK/$name.trace" 2>&1
  "$FF" -hide_banner -loglevel debug -threads 1 -i "$DATA/$name.hevc" -f null - >"$WORK/$name.log" 2>&1
  python3 -I "$ROOT/tools/hevc_trace_expect.py" "$name" "${size%x*}" "${size#*x}" "$depth" \
    "$WORK/$name.trace" "$WORK/$name.log" >"$DATA/$name.expect"
}

gen main_bframes_slices 128x72 12 yuv420p 8 "bframes=3:slices=3:keyint=8:no-open-gop=1:ref=3"
gen main_opengop_wpp_scaling 192x128 16 yuv420p 8 "bframes=3:open-gop=1:keyint=8:min-keyint=4:scenecut=0:wpp=1:slices=2:scaling-list=default"
gen main_pyramid_ref4 128x72 12 yuv420p 8 "bframes=4:b-pyramid=1:ref=4:keyint=10:no-open-gop=1"
gen main10_bframes_slices 128x72 12 yuv420p10le 10 "bframes=3:slices=2:keyint=8:no-open-gop=1:ref=3:profile=main10"
gen main10_pyramid_wpp 192x128 16 yuv420p10le 10 "bframes=4:b-pyramid=1:ref=4:keyint=10:no-open-gop=1:wpp=1:scaling-list=default:profile=main10"
ls -la "$DATA"
