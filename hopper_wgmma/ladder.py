"""The optimization ladder as named configs, in the order the blog adds them."""
from __future__ import annotations

from .gated import GatedCfg, build_gated_gemm
from .gemm import WSCfg, build_gemm_ws

LADDER = {
  "tma_ring": GatedCfg(BN=128, stages=4, consumers=0),            # TMA + 4-stage pipeline, one warpgroup
  "gated_ws": GatedCfg(consumers=2),                              # warp specialization, role-gated instructions
  "role_split": WSCfg(),                                          # role-split loops + persistent CTAs + 16x8 tile order
  "role_split_regs": WSCfg(regs=(24, 240)),                       # role_split + setmaxnreg (experimental, expected no effect)
  "tma_store": WSCfg(tma_store=True),                             # + stmatrix/TMA-store epilogue
  "hilbert": WSCfg(tma_store=True, hilbert=True),                 # + Hilbert tile order
  "cluster": WSCfg(tma_store=True, cluster=2),                    # clusters of 2 with multicast B (instead of Hilbert)
  "cluster_hilbert": WSCfg(tma_store=True, hilbert=True, cluster=2),
}


def build(N: int, cfg, M: int | None = None, K: int | None = None):
  """Build the right GEMM for ``cfg``. Gated configs are square only."""
  if isinstance(cfg, GatedCfg):
    if (M, K) not in ((None, None), (N, N)): raise ValueError("the gated builder is square only")
    return build_gated_gemm(N, cfg)
  return build_gemm_ws(N, cfg, M, K)

# Extra tile shapes tried per problem shape by the sweep (BN=192 lets e.g. 3072 divide evenly over the CTAs).
SWEEP = {
  "tma_store": LADDER["tma_store"],
  "hilbert": LADDER["hilbert"],
  "tma_store_n192": WSCfg(BN=192, tma_store=True),
  "hilbert_n192": WSCfg(BN=192, tma_store=True, hilbert=True),
}

# The big-shape hill-climb, one change per step (blog worklog). w3a is the control: unrolled, but mod 3 does not fold.
WORKLOG = {
  "w0_hilbert": WSCfg(tma_store=True, hilbert=True),
  "w1_csn128": WSCfg(tma_store=True, hilbert=True, c_stage_n=128),
  "w2_stages4": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, stages=4),
  "w3a_ku4_s3": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, k_unroll=4),
  "w3_ku4": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, stages=4, k_unroll=4),
  "w4_peel": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, stages=4, k_unroll=4, peel_k0=True),
  "w5_prodnest": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, stages=4, k_unroll=4, peel_k0=True, prod_nested=True),
  "x_s3_ku3": WSCfg(tma_store=True, hilbert=True, c_stage_n=128, k_unroll=3),   # 3 stages, no divide (needs K/64 % 3 == 0)
}

# One-off comparisons quoted in the blog post.
EXTRA = {
  "tma_store_132": WSCfg(tma_store=True, num_sm=132),
  "cand": WSCfg(tma_store=True, hilbert=True, stages=4, c_stage_n=128, k_unroll=4, peel_k0=True, prod_nested=True),
}


def auto_cfg(M: int, N: int, K: int) -> WSCfg:
  """Per-shape config for `--configs auto`: balance tile arithmetic intensity, wave efficiency, and pipeline depth."""
  NK = K // 64
  ku = 4 if NK % 4 == 0 else (2 if NK % 2 == 0 else 1)

  def _make(consumers: int, BN: int) -> WSCfg:
    BM = 64 * consumers
    tiles = (M // BM) * (N // BN)
    ncl = min(128, tiles)
    hil = (tiles % ncl == 0) and tiles >= 128
    c_sn = 128 if (BN > 128 and BN % 128 == 0) else (64 if BN > 128 else 0)
    if consumers == 2 and BN == 256 and hil and ku == 4:
      return EXTRA["cand"]
    # Pick deepest pipeline that fits in SMEM (preferring power-of-2 stages=8 when it fits, else max up to 6).
    stages = 4
    for s in (8, 6, 5, 4):
      if s > NK:
        continue
      try:
        WSCfg(BN=BN, stages=s, consumers=consumers, tma_store=True, c_stage_n=c_sn)
        stages = s
        break
      except ValueError:
        continue
    return WSCfg(BN=BN, stages=stages, consumers=consumers, tma_store=True,
                 c_stage_n=c_sn, hilbert=hil, k_unroll=ku, peel_k0=True, prod_nested=True)

  tile_options = ((2, 256), (2, 192), (2, 128), (1, 256), (2, 64), (1, 128), (1, 64))
  best_cfg = None
  best_score = -1.0
  for c, bn in tile_options:
    bm = 64 * c
    if M % bm or N % bn:
      continue
    tiles = (M // bm) * (N // bn)
    waves = (tiles + 127) // 128
    util = tiles / (waves * 128.0)
    ai = (bm * bn / (bm + bn)) / (128 * 256 / 384)
    c_bonus = 1.0 if c == 2 else 0.96
    score = util * (ai ** 0.5) * c_bonus
    if score > best_score:
      try:
        cfg = _make(c, bn)
        build_gemm_ws(N, cfg, M, K)
        best_score = score
        best_cfg = cfg
      except ValueError:
        continue
  if best_cfg is None:
    raise ValueError(f"no config builds for {M}x{N}x{K}")
  return best_cfg
