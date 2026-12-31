"""Run all 4 morph-hrr v1.0 breakthrough benchmarks and save results.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

_BENCH_DIR = Path(__file__).resolve().parent
_SRC_DIR = _BENCH_DIR.parent / "src"
for _p in (str(_BENCH_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_algebra_and_codec
import bench_morph_index
import bench_pretrained_smollm2
import bench_transformer_lm


def main() -> None:
    t0 = time.perf_counter()
    out: dict[str, Any] = {
        "benchmark_1_algebra_and_codec": bench_algebra_and_codec.run_benchmark(),
        "benchmark_2_pretrained_smollm2_and_qwen3": bench_pretrained_smollm2.run_benchmark(),
        "benchmark_3_transformer_lm": bench_transformer_lm.run_benchmark(),
        "benchmark_4_morph_index": bench_morph_index.run_benchmark(),
    }
    out["total_suite_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out['total_suite_elapsed_sec']}s")


if __name__ == "__main__":
    main()
