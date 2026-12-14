"""Synthetic unit checks of native_engine: OutputAdapter (slice / pad / cast / permute / reject) and OutputCheck
(one-to-one matching, unsorted rows, duplicate rows, extra columns). Run: toolchain/py/Scripts/python.exe research/eval/test_native_engine.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_engine import ContractError, OutputAdapter, OutputCheck  # noqa: E402

f32, u8, i64 = np.dtype(np.float32), np.dtype(np.uint8), np.dtype(np.int64)


def expect_error(fn):
    try:
        fn()
    except ContractError as e:
        return str(e)
    raise AssertionError("no ContractError")


# 1. e2e rows: library 1000 rows, ONNX 300 -> first 300
a = OutputAdapter("detect", True, [("output0", (1, 300, 6), f32)], [("cat", (1, 1000, 6), f32)])
y = np.random.default_rng(0).random((1, 1000, 6), dtype=np.float32)
o = a([y])["output0"]
assert o.shape == (1, 300, 6) and np.array_equal(o, y[:, :300]), "slice"
assert a.pad_rows is None and a.notes(), a.notes()
# 2. e2e rows: library 300, ONNX 1000 -> zero-padded, pad_rows = 300
a = OutputAdapter("pose", True, [("output0", (1, 1000, 57), f32)], [("cat", (1, 300, 57), f32)])
o = a([np.ones((1, 300, 57), np.float32)])["output0"]
assert o.shape == (1, 1000, 57) and o[0, 300:].sum() == 0 and a.pad_rows == 300, "pad"
# 3. rows only for the first output of an end2end detection-family head
print("reject non-e2e rows:", expect_error(lambda: OutputAdapter("detect", False, [("output0", (1, 300, 6), f32)],
                                                                  [("c", (1, 1000, 6), f32)])))
print("reject depth shape:", expect_error(lambda: OutputAdapter("depth", False, [("output0", (1, 1, 768, 768), f32)],
                                                                 [("c", (1, 1, 192, 192), f32)])))
# 4. semantic class map from int64 -> uint8 with a range check
a = OutputAdapter("semantic", False, [("output0", (1, 4, 4), u8)], [("argmax", (1, 4, 4), i64)])
assert a([np.full((1, 4, 4), 18, np.int64)])["output0"].dtype == np.uint8
print("reject out of range:", expect_error(lambda: a([np.full((1, 4, 4), 300, np.int64)])))
print("reject float logits for a class map:", expect_error(
    lambda: OutputAdapter("semantic", False, [("output0", (1, 4, 4), u8)], [("logits", (1, 4, 4), f32)])))
# 5. segment outputs in swapped order -> matched by unique shape
a = OutputAdapter("segment", True, [("output0", (1, 1000, 38), f32), ("output1", (1, 32, 160, 160), f32)],
                  [("proto", (1, 32, 160, 160), f32), ("dets", (1, 1000, 38), f32)])
assert [s["src"] for s in a.plan] == [1, 0], a.plan
print("reject output count:", expect_error(lambda: OutputAdapter("segment", True, [("output0", (1, 1000, 38), f32),
                                                                 ("output1", (1, 32, 160, 160), f32)],
                                                                 [("dets", (1, 1000, 38), f32)])))
# 6. OutputCheck: rank-swap-robust matching and the unsorted-rows flag
rows = np.zeros((1, 1000, 6), np.float32)
rows[0, :3] = [[10, 10, 50, 50, 0.9, 1], [100, 100, 300, 200, 0.6, 2], [5, 5, 9, 9, 0.3, 0]]
nat = rows.copy()
nat[0, [0, 1]] = nat[0, [1, 0]]  # rank swap: same detections, unsorted order
nat[0, 1, :4] += 1.5             # 1.5 px box error, within tolerance
chk = OutputCheck("detect", True)
chk.update({"output0": rows}, {"output0": nat})
s = chk.summary()["output0"]
assert s["ref_rows"] == 3 and s["unmatched"] == 0 and s["unsorted"] == 1 and abs(s["match_box_max"] - 1.5) < 1e-6, s
chk = OutputCheck("detect", True)
moved = rows.copy()
moved[0, 2, :4] += 3.0           # 3 px on a 4 px box: beyond max(2 px, 5%) -> unmatched
chk.update({"output0": rows}, {"output0": moved})
s = chk.summary()["output0"]
assert s["unmatched"] == 1 and s["unsorted"] == 0, s
# 7. near-zero-score duplicate closer than the real detection: match the real one (score error 0.01, not 0.9);
#    two ORT rows on one object are matched one-to-one in score order
ref = np.zeros((1, 1000, 6), np.float32)
ref[0, :2] = [[100, 100, 200, 200, 0.9, 3], [100, 100, 200, 201, 0.4, 3]]
nat = np.zeros((1, 1000, 6), np.float32)
nat[0, :3] = [[100.4, 100, 200, 200, 0.89, 3], [100, 100, 201, 201, 0.42, 3], [100.1, 100, 200, 200, 0.001, 3]]
chk = OutputCheck("detect", True)
chk.update({"output0": ref}, {"output0": nat})
s = chk.summary()["output0"]
assert s["matched"] == 2 and s["unmatched"] == 0 and abs(s["match_conf_max"] - 0.02) < 1e-6, s
assert abs(s["match_conf_mean"] - 0.015) < 1e-6 and "_conf_sum" not in s, s
assert "match_extra_max" not in s, s
# 8. pose rows: keypoint columns compared on the matched pair (a 2.5 px keypoint error), detect rows have none
ref = np.zeros((1, 1000, 57), np.float32)
ref[0, 0, :6] = [100, 100, 200, 300, 0.9, 0]
ref[0, 0, 6:] = np.tile([150, 200, 0.95], 17)
nat = ref.copy()
nat[0, 0, 6 + 3 * 5] += 2.5  # x of keypoint 5
chk = OutputCheck("pose", True)
chk.update({"output0": ref}, {"output0": nat})
s = chk.summary()["output0"]
assert s["matched"] == 1 and abs(s["match_extra_max"] - 2.5) < 1e-6, s
print("ALL ADAPTER CHECKS PASSED")
