"""Run a few GEMM configs under VIZ so tinygrad saves profile.pkl and rewrites.pkl (no server without a tty).

  VIZ=1 python scripts/viz_profile.py SHAPE name[,name...] [launches]
"""
from __future__ import annotations

import _path  # noqa: F401
import sys

from hopper_wgmma.runtime import install_runtime_hooks

install_runtime_hooks()

from tinygrad import Device, Tensor, dtypes  # noqa: E402
from tinygrad.helpers import profile_marker  # noqa: E402

from hopper_wgmma.ladder import EXTRA, LADDER, SWEEP, WORKLOG, auto_cfg, build  # noqa: E402

shape, names = sys.argv[1], sys.argv[2].split(",")
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
d = [int(x) for x in shape.split("x")]; M, N, K = (d * 3) if len(d) == 1 else d
a, b = Tensor.randn(M, K, dtype=dtypes.bfloat16).realize(), Tensor.randn(K, N, dtype=dtypes.bfloat16).realize()
c = Tensor.empty(M, N, dtype=dtypes.bfloat16).realize()
for name in names:
  cfg = auto_cfg(M, N, K) if name == "auto" else {**LADDER, **SWEEP, **EXTRA, **WORKLOG}[name]
  profile_marker(name)
  launch = build(N, cfg, M, K)(a, b, c)
  for _ in range(reps): launch()
  Device["CUDA"].synchronize()
  print(f"VIZ {name} {M}x{N}x{K} x{reps}", flush=True)
