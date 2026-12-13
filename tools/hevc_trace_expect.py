import re
import sys

ST_NAMES = (
    "num_negative_pics",
    "num_positive_pics",
    "delta_poc_s0_minus1",
    "used_by_curr_pic_s0_flag",
    "delta_poc_s1_minus1",
    "used_by_curr_pic_s1_flag",
    "inter_ref_pic_set_prediction_flag",
    "delta_idx_minus1",
    "delta_rps_sign",
    "abs_delta_rps_minus1",
    "used_by_curr_pic_flag",
    "use_delta_flag",
)
RPS_NAMES = ST_NAMES + (
    "short_term_ref_pic_set_sps_flag",
    "short_term_ref_pic_set_idx",
    "num_long_term_sps",
    "num_long_term_pics",
    "lt_idx_sps",
    "poc_lsb_lt",
    "used_by_curr_pic_lt_flag",
    "delta_poc_msb_present_flag",
    "delta_poc_msb_cycle_lt",
)
LINE = re.compile(r"\[trace_headers @ 0x[0-9a-f]+\] (\d+)\s+(\S+)\s+[01]* = (-?\d+)")


def base(name):
    return name.split("[")[0]


def parse_trace(path):
    blocks = []
    current = None
    in_extradata = False
    for line in open(path, errors="replace"):
        if "[trace_headers" not in line:
            continue
        if "Extradata" in line:
            in_extradata = True
        if line.rstrip().endswith("Slice Segment Header"):
            in_extradata = False
            current = []
            blocks.append(current)
            continue
        m = LINE.search(line)
        if not m:
            if line.rstrip().endswith(("Sequence Parameter Set", "Picture Parameter Set", "Video Parameter Set")):
                current = None
            continue
        if current is not None and not in_extradata:
            current.append((int(m.group(1)), m.group(2), int(m.group(3))))
    return blocks


def summarize(block):
    d = {"first": 0, "type": 0, "ppsid": 0, "addr": 0, "lsb": 0, "stsps": 0, "stidx": 0, "rps": 0, "strps": 0, "nal": 0}
    st = {"neg": [], "pos": []}
    start = end = None
    st_start = st_end = None
    for pos, name, value in block:
        b = base(name)
        if b == "nal_unit_type":
            d["nal"] = value
        elif b == "first_slice_segment_in_pic_flag":
            d["first"] = value
        elif b == "slice_pic_parameter_set_id":
            d["ppsid"] = value
        elif b == "slice_segment_address":
            d["addr"] = value
        elif b == "slice_type":
            d["type"] = value
        elif b == "slice_pic_order_cnt_lsb":
            d["lsb"] = value
        elif b == "short_term_ref_pic_set_sps_flag":
            d["stsps"] = value
            start = pos
        elif b == "short_term_ref_pic_set_idx":
            d["stidx"] = value
    seen_rps = False
    for pos, name, value in block:
        b = base(name)
        if b in RPS_NAMES:
            seen_rps = True
            if b in ST_NAMES and st_start is None:
                st_start = pos
        elif seen_rps and b not in ("nal_unit_type",):
            end = pos
            break
    if start is not None and end is not None:
        d["rps"] = end - start
        if d["stsps"] == 0:
            first_after = None
            for pos, name, value in block:
                if pos > start and base(name) not in ST_NAMES:
                    first_after = pos
                    break
            d["strps"] = first_after - st_start if st_start is not None and first_after is not None else 0
    s0 = []
    s1 = []
    cur0 = cur1 = None
    num_neg = num_pos = 0
    for pos, name, value in block:
        b = base(name)
        if b == "num_negative_pics":
            num_neg = value
        elif b == "num_positive_pics":
            num_pos = value
        elif b == "delta_poc_s0_minus1":
            cur0 = value + 1
        elif b == "used_by_curr_pic_s0_flag":
            s0.append((cur0, value))
        elif b == "delta_poc_s1_minus1":
            cur1 = value + 1
        elif b == "used_by_curr_pic_s1_flag":
            s1.append((cur1, value))
    d["s0"] = s0
    d["s1"] = s1
    return d


def pocs(log):
    out = []
    for line in open(log, errors="replace"):
        m = re.search(r"Decoded frame with POC (\d+)/(-?\d+)", line)
        if m:
            out.append(int(m.group(2)))
    return out


def main():
    name, width, height, depth, trace, log = sys.argv[1:7]
    blocks = parse_trace(trace)
    slices = [summarize(b) for b in blocks]
    pictures = []
    for s in slices:
        if s["first"]:
            pictures.append([])
        pictures[-1].append(s)
    poc_list = pocs(log)
    if len(poc_list) != len(pictures):
        sys.exit("poc count %d != picture count %d" % (len(poc_list), len(pictures)))
    print("clip %s %s %s %s" % (name, width, height, depth))
    for index, (pic, poc) in enumerate(zip(pictures, poc_list)):
        first = pic[0]
        before = []
        after = []
        acc = 0
        for delta, used in first["s0"]:
            acc -= delta
            if used:
                before.append(poc + acc)
        acc = 0
        for delta, used in first["s1"]:
            acc += delta
            if used:
                after.append(poc + acc)
        print(
            "P %d %d %d %d %s %s"
            % (
                index,
                poc,
                first["nal"],
                len(pic),
                ",".join(map(str, before)) or "-",
                ",".join(map(str, after)) or "-",
            )
        )
        for k, s in enumerate(pic):
            print(
                "S %d %d %d %d %d %d %d %d %d %d"
                % (index, s["first"], s["type"], s["ppsid"], s["addr"], s["lsb"], s["stsps"], s["stidx"], s["rps"], s["strps"])
            )


main()
