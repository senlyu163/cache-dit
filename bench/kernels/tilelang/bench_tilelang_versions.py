"""Compare two versions of the TileLang SVDQ kernels with one methodology (run once per tree).

``--src`` is the ``src`` directory of the version to time, e.g. the previous implementation::

  mkdir -p /tmp/cache-dit-old && git archive 6a562550 src | tar -x -C /tmp/cache-dit-old
  python bench/kernels/tilelang/bench_tilelang_versions.py --src /tmp/cache-dit-old/src --tag old \
      --shape 4096x3072x3072
  python bench/kernels/tilelang/bench_tilelang_versions.py --src src --tag new --shape 4096x3072x3072

Operands are random NVFP4 packs (timing does not depend on the values) built with the public
``prepare_nvfp4_pack`` of each version; ``--layers`` independent layers are cycled through and
every call writes fresh output buffers that stay alive (no allocator reuse within the graph).
"""
import argparse
import json
import statistics
import sys

import torch


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--shape", action="append", required=True)
  ap.add_argument("--layers", type=int, default=4)
  ap.add_argument("--reps", type=int, default=3)
  ap.add_argument("--trials", type=int, default=7)
  ap.add_argument("--tag", default="")
  ap.add_argument("--json", default=None)
  args = ap.parse_args()
  sys.path.insert(0, args.src)
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import svdq as tl

  torch.set_grad_enabled(False)
  rank = 32
  results = {}
  for shape in args.shape:
    m, n, k = (int(v) for v in shape.split("x"))
    g = torch.Generator().manual_seed(0)
    packs, xs = [], []
    for _ in range(args.layers):
      codes = torch.randint(0, 16, (n, k), generator=g).to(torch.uint8)
      sf = (torch.rand(n, k // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)
      q = L.pack_nibbles(codes).cuda()
      ws = L.pack_sf_atoms(sf.cuda())
      up = (torch.randn(n, rank, generator=g) * 0.1).to(torch.bfloat16).cuda()
      down = (torch.randn(k, rank, generator=g) * 0.1).to(torch.bfloat16).cuda()
      bias = torch.randn(n, generator=g).to(torch.bfloat16).cuda()
      wcs = (torch.rand(n, generator=g) + 0.5).to(torch.bfloat16).cuda()
      smooth = (torch.rand(k, generator=g) + 0.5).to(torch.bfloat16).cuda()
      packs.append(tl.prepare_nvfp4_pack(q, ws, up, down, bias, wcs, smooth, alpha=1.0))
      xs.append(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
    quant = [tl.svdq_quantize_w4a4_tilelang(xs[i], packs[i]) for i in range(args.layers)]
    keep = []
    calls = args.layers * args.reps
    state = {"q": 0, "g": 0, "e": 0}

    def mk(kind):

      def run():
        i = state[kind] % args.layers
        state[kind] += 1
        if kind == "q":
          keep.append(tl.svdq_quantize_w4a4_tilelang(xs[i], packs[i]))
        elif kind == "g":
          keep.append(tl.svdq_gemm_w4a4_tilelang(*quant[i], packs[i]))
        else:
          keep.append(tl.svdq_linear_w4a4_tilelang(xs[i], packs[i]))

      return run

    graphs = {}
    for kind, name in (("q", "quant"), ("g", "gemm"), ("e", "e2e")):
      fn = mk(kind)
      s = torch.cuda.Stream()
      s.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(s):
        fn()
        fn()
      torch.cuda.current_stream().wait_stream(s)
      torch.cuda.synchronize()
      gr = torch.cuda.CUDAGraph()
      with torch.cuda.graph(gr, stream=s):
        for _ in range(calls):
          fn()
      graphs[name] = gr
    for gr in graphs.values():
      gr.replay()
    torch.cuda.synchronize()
    samples = {k_: [] for k_ in graphs}
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.trials):
      for k_, gr in graphs.items():
        st.record()
        gr.replay()
        en.record()
        en.synchronize()
        samples[k_].append(st.elapsed_time(en) * 1000 / calls)
    res = {k_: statistics.median(v) for k_, v in samples.items()}
    results[shape] = res
    print(f"{args.tag} {shape}: " + "  ".join(f"{k_} {v:7.1f} us" for k_, v in res.items()),
          flush=True)
    del keep[:]
  if args.json:
    with open(args.json, "w") as f:
      json.dump(results, f, indent=2)


if __name__ == "__main__":
  main()
