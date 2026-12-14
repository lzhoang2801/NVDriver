import csv
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

FIXTURES = Path(__file__).with_name("data") / "tu10x.json"
SELECTED = {
    "h264-high-1920x1080-vbr4000000": [0, 1, 3, 5],
    "h264-main-1280x720-cbr2000000": [0, 2],
    "h264-high-256x128-quality": [0],
    "h264-high-1280x720-vbr2000000-idr": [6, 7],
    "hevc-main-1920x1080-vbr4000000": [0, 1],
    "hevc-main10-3840x2160-vbr12000000": [0, 5],
    "hevc-main-1280x720-vbr2000000-idr": [6],
    "hevc-main10-256x128-quality": [1],
}


def words(buf):
    return list(struct.unpack("<%dI" % (len(buf) // 4), buf))


def sparse(buf):
    return [[m.start(), m.group().hex()] for m in re.finditer(rb"[^\0](?:\0{0,5}[^\0])*", buf)]


def expand(parts):
    expected = bytearray(65536)
    for off, value in parts:
        part = bytes.fromhex(value)
        assert off + len(part) <= len(expected)
        expected[off:off + len(part)] = part
    return expected


def extract(root, selected=False):
    with (root / "summary.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        name = row["case"]
        if selected and name not in SELECTED:
            continue
        d = root / "cases" / name
        buf = d / "buffers"
        hevc = name.startswith("hevc")
        profile = {"Main": 1 if hevc else 77, "Main 10": 2, "High": 100}[row["profile"]]
        width, height = map(int, row["size"].split("x"))
        headers = (d / "headers.log").read_text()
        level = int(re.search(r"\b(?:general_)?level_idc\s+\S+ = (\d+)", headers).group(1))
        assert hevc or int(row["cabac"]) == (profile == 100)
        log = (d / "trace.log").read_text()
        sizes = {int(m, 16): int(v, 16) for m, v in re.findall(r"  state (\w+).*? size=(\w+)", log)}
        scratch = 0x800000 if hevc else 0x400000
        assert sizes[0x710] == sizes[0x70c] == 65536 and sizes[0x724] == 0x100000
        assert sizes[0x720] == sizes[0x738] == sizes[0x73c] == scratch
        assert (0x72c not in sizes and 0x728 not in sizes) if hevc else sizes[0x728] == sizes[0x72c] == scratch
        samples = io.BytesIO((d / "samples.bin").read_bytes())
        if not hevc:
            assert next(buf.glob("*-e001-m724-before.bin")).read_bytes() == bytes(262144)
        pushes = [words(p.read_bytes()) for p in sorted(buf.glob("*-push*.bin"))]
        assert len(pushes) == int(row["frames"]) and pushes[0][:2] == [0x20018000, 0xc4b7]
        pushes[0] = pushes[0][2:]
        first = dict(zip(pushes[0][::2], pushes[0][1::2]))
        second = dict(zip(pushes[1][::2], pushes[1][1::2]))
        reg = lambda m: 0x20018000 | (m >> 2)
        stride = (second[reg(0x730)] - first[reg(0x730)]) << 8
        va = [second[reg(m)] if m in (0x738, 0x73c) else first.get(reg(m), 0)
              for m in (0x710, 0x720, 0x72c, 0x738, 0x73c, 0x724, 0x730, 0x718, 0x71c, 0x734, 0x70c)]
        extents = [stride] + [sizes[m] for m in (0x718, 0x734, 0x71c, 0x730)]
        ids = [int(i) for i in row["idr_inputs"].split(",")]
        for frame in SELECTED[name] if selected else range(len(pushes)):
            number = frame - max(i for i in ids if i <= frame)
            idr_id = sum(i <= frame for i in ids) - 1
            prefix = "*-e%03d-" % (frame + 1)
            record = next(buf.glob(prefix + "m718-callback.bin")).read_bytes()
            status = words(record[:128])
            assert record[128:] == bytes(65536 - 128)
            if not selected:
                size = int.from_bytes(samples.read(4), "big")
                nal = samples.read(size)
                assert size == len(nal) and status[2] == (size + 4) * 8
                output = next(buf.glob(prefix + "m71c-callback.bin")).read_bytes()
                start = status[8]
                sample = bytes(start) + b"\0\0\0\1" + nal
                assert output[:len(sample)] == sample[:len(output)]
                if not hevc:
                    rc = next(buf.glob(prefix + "m724-callback.bin")).read_bytes()
                    assert rc == bytes(76) + record[64:68] + bytes(65536 - 80)
                    assert next(buf.glob(prefix + "m70c-execute.bin")).read_bytes() == bytes(65536)
            setup = next(buf.glob(prefix + "m710-execute.bin")).read_bytes()
            assert len(setup) == 65536 and status[0] == number
            inputs = [width, height, profile, level, status[5] >> 16, frame, number, idr_id]
            yield dict(case=name, inputs=inputs, status=status, setup=sparse(setup) if selected else setup,
                       push=pushes[frame], bases=va, sizes=extents)
        if not selected:
            assert not samples.read()


def relocate_push(case, packed, offsets):
    expected = list(case["push"])
    base = 0x130000000
    vram = 0x80000000
    recon = offsets[6]
    semaphore = base + offsets[-1]
    expected[-5:-3] = [semaphore >> 32, semaphore & 0xffffffff]
    stride = case["sizes"][0]
    system_methods = {0, 7, 8, 9}
    addresses = {}
    for index, captured in enumerate(case["bases"]):
        off = offsets[index]
        if captured:
            assert (off < recon) == (index in system_methods)
            addresses[captured] = (base + off if index in system_methods else vram + off - recon) >> 8
    for i in range(1, 5 if case["case"].startswith("hevc") else 4):
        rec = case["bases"][6]
        addresses[rec + i * (stride >> 8)] = addresses[rec] + i * (stride >> 8)
    for i in range(0, len(expected) - 6, 2):
        method = (expected[i] & 0xfff) << 2
        if method not in (0x200, 0x700, 0x704, 0x300):
            expected[i + 1] = addresses[expected[i + 1]]
    assert packed[-6:] == [0x20050017, semaphore & 0xffffffff, semaphore >> 32, case["inputs"][5] + 1, 0, 0x1003]
    assert packed[:-6] == expected, (case["case"], case["inputs"], "relocated methods")


def compare_stream(binary, root, case, headers):
    name = case["case"]
    d = root / "cases" / name
    codec = name.split("-")[0]
    width, height, profile = case["inputs"][:3]
    if (name.endswith("-idr") or json.loads((d / "request.json").read_text())["full"]):
        samples = (d / "samples.bin").read_bytes()
        stream = bytearray(headers)
        while samples:
            length = int.from_bytes(samples[:4], "big")
            assert 0 < length <= len(samples) - 4
            stream += b"\0\0\0\1" + samples[4:4 + length]
            samples = samples[4 + length:]

        def decoded(data):
            cmd = ["ffmpeg", "-v", "error", "-xerror", "-hwaccel", "none", "-f", codec, "-i", "pipe:0",
                   "-f", "hash", "-hash", "sha256", "-"]
            return subprocess.check_output(cmd, input=data, timeout=30)
        assert decoded(stream) == decoded((d / ("out." + codec)).read_bytes()), name
        if name.endswith("-idr"):
            return 1, 0
        bps = 2 if profile == 2 else 1
        raw = "%dx%d.%s" % (width, height, "p010le" if bps == 2 else "nv12")
        with (root / "sources" / raw).open("rb") as src:
            frame = src.read(width * height * bps * 3 // 2)
        cmd = [binary, str(width), str(height), str(bps), "1" if codec == "h264" else "2"]
        tiled = subprocess.check_output(cmd, input=frame, timeout=15)
        captured = next((d / "buffers").glob("*-e001-m734-input.bin")).read_bytes()
        assert tiled == captured, (name, "input tiling or padding")
        return 1, 1
    return 0, 0


def check(binary, cases, root=None):
    requests = "".join(" ".join(map(str, c["inputs"])) + " " +
                       " ".join("%x" % x for x in c["status"]) + "\n" for c in cases)
    stream = io.BytesIO(subprocess.check_output([binary], input=requests.encode()))
    streams = inputs = 0
    for c in cases:
        n, length, *layout = words(stream.read(19 * 4))
        assert c["sizes"] == layout[:5], (c["case"], layout[:5], c["sizes"])
        hevc = c["case"].startswith("hevc")
        _, hist, coloc, me0, me1, state, _, _, _, _, data, _ = layout[5:]
        assert coloc - hist == me1 - me0 == state - me1 == (0x800000 if hevc else 0x400000)
        assert me0 - coloc == (0 if hevc else 0x400000) and data - state == 0x100000
        expected = c["setup"] if isinstance(c["setup"], bytes) else expand(c["setup"])
        actual = stream.read(65536)
        if actual != expected:
            off = next(i for i in range(65536) if actual[i] != expected[i])
            raise AssertionError((c["case"], c["inputs"], hex(off), actual[off], expected[off]))
        relocate_push(c, words(stream.read(n * 4)), layout[5:])
        headers = stream.read(length)
        assert headers.startswith(b"\0\0\0\1") and len(headers) == length
        if root and c["inputs"][5] == 0:
            hashed, tiled = compare_stream(binary, root, c, headers)
            streams += hashed
            inputs += tiled
    assert not stream.read()
    print("TU10x matched %d full setups, relocated pushes, buffer extents and status records" % len(cases))
    if root:
        assert (streams, inputs) == (19, 17)
        print("TU10x matched %d software-decoded streams and %d tiled input allocations" % (streams, inputs))


if __name__ == "__main__":
    if sys.argv[1] == "--extract":
        fixtures = list(extract(Path(sys.argv[2]), True))
        assert len(fixtures) == sum(map(len, SELECTED.values()))
        FIXTURES.write_text("[\n" + ",\n".join(json.dumps(c, separators=(",", ":")) for c in fixtures) + "\n]\n")
    else:
        fixtures = json.loads(FIXTURES.read_text())
        assert len(fixtures) == sum(map(len, SELECTED.values()))
        check(sys.argv[1], fixtures)
        if os.environ.get("NV_TU10X_TRACES"):
            cases = list(extract(Path(os.environ["NV_TU10X_TRACES"])))
            assert len(cases) == 669
            check(sys.argv[1], cases, Path(os.environ["NV_TU10X_TRACES"]))
