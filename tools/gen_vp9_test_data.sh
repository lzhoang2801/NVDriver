#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FF=${FFMPEG:-/opt/local/bin/ffmpeg}
DATA="$ROOT/tests/data"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$DATA"

expect() {
  local name=$1
  "$FF" -hide_banner -loglevel trace -i "$DATA/$name.ivf" -c copy -bsf:v trace_headers -f null - 2>&1 | grep "trace_headers" >"$WORK/$name.trace"
  python3 -I "$ROOT/tools/vp9_trace_expect.py" "$WORK/$name.trace" >"$DATA/$name.vp9expect"
}

gen() {
  local name=$1 size=$2 frames=$3 pix=$4; shift 4
  "$FF" -y -hide_banner -loglevel error -f lavfi -i "testsrc2=size=$size:rate=24" -frames:v "$frames" \
    -c:v libvpx-vp9 -pix_fmt "$pix" "$@" -f ivf "$DATA/$name.ivf"
  expect "$name"
}

gen2() {
  local name=$1 size=$2 frames=$3 pix=$4; shift 4
  local src=(-f lavfi -i "testsrc2=size=$size:rate=24" -frames:v "$frames")
  "$FF" -y -hide_banner -loglevel error "${src[@]}" -c:v libvpx-vp9 -pix_fmt "$pix" "$@" -pass 1 -passlogfile "$WORK/pl" -an -f null /dev/null
  "$FF" -y -hide_banner -loglevel error "${src[@]}" -c:v libvpx-vp9 -pix_fmt "$pix" "$@" -pass 2 -passlogfile "$WORK/pl" -f ivf "$DATA/$name.ivf"
  expect "$name"
}

gen p0_adapt 128x72 20 yuv420p -b:v 200k -g 10 -frame-parallel 0 -error-resilient 0
gen p0_parallel 128x72 12 yuv420p -b:v 200k -g 6 -frame-parallel 1
gen p0_errres 128x72 12 yuv420p -b:v 200k -g 6 -error-resilient 1
gen p0_lossless 96x80 8 yuv420p -lossless 1 -g 4 -frame-parallel 0
gen p0_odd 130x74 10 yuv420p -b:v 200k -g 5 -frame-parallel 0
gen p0_segment 192x108 12 yuv420p -b:v 150k -g 12 -aq-mode 3 -frame-parallel 0 -deadline realtime -cpu-used 5
gen p0_tiles 640x360 6 yuv420p -b:v 600k -g 6 -tile-columns 1 -tile-rows 2 -frame-parallel 0
gen p0_tiles4 1024x136 4 yuv420p -b:v 600k -g 4 -tile-columns 2 -frame-parallel 1
gen2 p0_altref 192x108 30 yuv420p -b:v 300k -g 30 -deadline good -cpu-used 2 -lag-in-frames 16 -auto-alt-ref 1 -frame-parallel 0
gen p2_10bit 128x72 12 yuv420p10le -b:v 300k -g 6 -frame-parallel 0 -profile:v 2
gen p0_size_a 128x72 5 yuv420p -b:v 200k -g 5
gen p0_size_b 96x80 5 yuv420p -b:v 200k -g 5
ls -la "$DATA" | grep -E "ivf|vp9expect"
