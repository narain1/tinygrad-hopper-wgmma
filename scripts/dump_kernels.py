"""Save the generated CUDA source, PTX and SASS of named configs, plus SASS opcode counts per loop body.

  python scripts/dump_kernels.py OUT_DIR SHAPE name[,name...]     (run on a Hopper GPU; needs ptxas and cuobjdump)
"""
from __future__ import annotations

import _path  # noqa: F401
import collections, json, re, subprocess, sys
from pathlib import Path

from hopper_wgmma.runtime import install_runtime_hooks

install_runtime_hooks()

from tinygrad import Device, Tensor, dtypes  # noqa: E402
from tinygrad.runtime.support import compiler_cuda  # noqa: E402

from hopper_wgmma.ladder import EXTRA, LADDER, SWEEP, WORKLOG, auto_cfg, build  # noqa: E402

out, shape, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
out.mkdir(parents=True, exist_ok=True)
captured: dict[str, tuple[str, bytes]] = {}
_orig = compiler_cuda.NVRTCCompiler.compile
def compile_and_keep(self, src: str) -> bytes:
  lib = _orig(self, src)
  if (m := re.search(r"(hopper_\w+)\(", src)): captured[m.group(1)] = (src, lib)
  return lib
compiler_cuda.NVRTCCompiler.compile = compile_and_keep

d = [int(x) for x in shape.split("x")]; M, N, K = (d * 3) if len(d) == 1 else d
a, b = Tensor.randn(M, K, dtype=dtypes.bfloat16).realize(), Tensor.randn(K, N, dtype=dtypes.bfloat16).realize()
c = Tensor.empty(M, N, dtype=dtypes.bfloat16).realize()
summary = {}
for name in names:
  cfg = auto_cfg(M, N, K) if name == "auto" else {**LADDER, **SWEEP, **EXTRA, **WORKLOG}[name]
  run = build(N, cfg, M, K); run(a, b, c)(); Device["CUDA"].synchronize()
  src, ptx = captured[run.kernel_name]
  (out / f"{name}.cu").write_text(src); (out / f"{name}.ptx").write_bytes(ptx.rstrip(b"\x00"))
  subprocess.run(["ptxas", "-arch=sm_90a", "-o", str(out / f"{name}.cubin"), str(out / f"{name}.ptx")], check=True)
  sass = subprocess.run(["cuobjdump", "-sass", str(out / f"{name}.cubin")], capture_output=True, text=True, check=True).stdout
  (out / f"{name}.sass").write_text(sass)
  ops = collections.Counter(m.group(1).split(".")[0] for m in re.finditer(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", sass))
  src_ops = {"%": src.count("%"), "/": len(re.findall(r"[^/*]/[^/*]", src)), "wgmma": src.count("wgmma.mma_async")}
  summary[name] = {"kernel": run.kernel_name, "cfg": repr(cfg), "sass_total": sum(ops.values()), "sass": dict(ops.most_common()), "src": src_ops}
  print(f"DUMP {name} total={sum(ops.values())} " + " ".join(f"{k}={ops[k]}" for k in ("HGMMA", "IMAD", "IADD3", "LOP3", "SHF", "LEA", "ISETP", "SYNCS", "BRA", "IMAD.HI") if ops.get(k)), flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
