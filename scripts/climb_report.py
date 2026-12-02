"""Print a climb result: best-of-reps us, TFLOPS and % of cuBLAS per config.

  python scripts/climb_report.py [results/climb | results/climb_shapes]

cuBLAS time is the sum of the best time of every non-tinygrad kernel it launched (split-K adds a reduction kernel)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ncu_table as T  # noqa: E402


def dims(shape: str) -> tuple[int, int, int]:
  d = [int(x) for x in shape.split("x")]
  return (d[0],) * 3 if len(d) == 1 else (d[0], d[1], d[2])


out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/climb")
files = sorted(out_dir.glob("climb-*.txt"), key=lambda p: (len(dims(p.stem[6:])) and dims(p.stem[6:])[0] * dims(p.stem[6:])[1] * dims(p.stem[6:])[2]))
print(f"{'shape':16s} {'config':10s} {'us':>9s} {'TFLOPS':>7s} {'% cuBLAS':>9s}  check")
for path in files:
  shape = path.stem[6:]; m, n, k = dims(shape)
  text = path.read_text()
  t, lab = T.parse(text), T.labels(text)
  ours = {lab[name]: us for name, us in t.items() if name.startswith("hopper_") and name in lab}
  cub = sum(us for name, us in t.items() if not name.startswith("hopper_"))
  checks = {line.split()[1]: line.split()[-1] for line in text.splitlines() if line.startswith("CHECK")}
  skips = [line for line in text.splitlines() if line.startswith("SKIP")]
  print(f"{shape:16s} {'cublas':10s} {cub:9.1f} {T.tflops(cub, m, n, k):7.1f} {100.0:8.1f}%")
  for name, us in sorted(ours.items(), key=lambda kv: kv[1]):
    print(f"{shape:16s} {name:10s} {us:9.1f} {T.tflops(us, m, n, k):7.1f} {cub / us * 100:8.1f}%  {checks.get(name, '?')}")
  for line in skips: print(f"{shape:16s} {line}")
