"""Evaluate timm ViT-B/16 on ImageNet-val under different precisions / SVDQuant configs.

Each invocation evaluates ONE config and writes <out>/<name>.json plus <out>/<name>_logits.npy.
bench/vit_svdq/report.py aggregates them.

The first --calib-n val images are held out: PTQ calibrates on them, and every config (including
the baselines) is scored on the remaining images only, so the numbers are comparable.
"""
import argparse
import json
import os
import time

import numpy as np
import timm
import torch

MODEL = "vit_base_patch16_224.augreg2_in21k_ft_in1k"

# name -> (kind, quant_type, extra svdq_kwargs)
CONFIGS = {
  "fp32": ("float", None, {}),
  "bf16": ("float", None, {}),
  "nvfp4_online": ("nvfp4", "nvfp4", {}),
  "svdq_nvfp4_r32_dq": ("svdq", "svdq_nvfp4_r32_dq", {}),
  "svdq_nvfp4_r64_dq": ("svdq", "svdq_nvfp4_r64_dq", {}),
  "svdq_nvfp4_r128_dq": ("svdq", "svdq_nvfp4_r128_dq", {}),
  "svdq_nvfp4_r32_ptq": ("svdq", "svdq_nvfp4_r32", {}),
  "svdq_nvfp4_r64_ptq": ("svdq", "svdq_nvfp4_r64", {}),
  "svdq_nvfp4_r128_ptq": ("svdq", "svdq_nvfp4_r128", {}),
  # same as r64 DQ but with the deterministic full SVD, to rule out randomized-SVD noise
  "svdq_nvfp4_r32_dq_hiprec": ("svdq", "svdq_nvfp4_r32_dq", {"calibrate_precision": "high"}),
  "svdq_nvfp4_r64_dq_hiprec": ("svdq", "svdq_nvfp4_r64_dq", {"calibrate_precision": "high"}),
  "svdq_nvfp4_r128_dq_hiprec": ("svdq", "svdq_nvfp4_r128_dq", {"calibrate_precision": "high"}),
}


def load_data(prefix):
  x = np.load(f"{prefix}_x.npy", mmap_mode="r")
  y = np.load(f"{prefix}_y.npy").astype(np.int64)
  return x, y


def to_input(xb, mean, std, dtype):
  t = torch.from_numpy(np.ascontiguousarray(xb)).cuda(non_blocking=True)
  t = t.permute(0, 3, 1, 2).float().div_(255)
  t = (t - mean) / std
  return t.to(dtype)


@torch.inference_mode()
def run_logits(model, x, idx, bs, mean, std, dtype):
  out = []
  for i in range(0, len(idx), bs):
    b = idx[i:i + bs]
    # fancy-indexing a memmap copies only the requested rows
    out.append(model(to_input(x[b], mean, std, dtype)).float().cpu())
  return torch.cat(out)


@torch.inference_mode()
def latency(model, bs, dtype, graph=False, warmup=15, iters=60):
  inp = torch.randn(bs, 3, 224, 224, device="cuda", dtype=dtype)
  run = lambda: model(inp)
  if graph:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
      for _ in range(3):
        model(inp)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
      model(inp)
    run = g.replay
  for _ in range(warmup):
    run()
  torch.cuda.synchronize()
  ts = []
  for _ in range(iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    run()
    e.record()
    torch.cuda.synchronize()
    ts.append(s.elapsed_time(e))
  ts = np.array(ts)
  return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
          "img_per_s": float(bs / (np.median(ts) / 1e3))}


def weight_bytes(model):
  return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
    b.numel() * b.element_size() for b in model.buffers())


def main():
  wd = int(os.environ.get("EVAL_WATCHDOG", "0"))
  if wd:  # debugging aid: dump all Python stacks and exit if a run hangs for `wd` seconds
    import faulthandler
    faulthandler.dump_traceback_later(wd, exit=True)
  ap = argparse.ArgumentParser()
  ap.add_argument("name", choices=list(CONFIGS))
  ap.add_argument("--data", default="/root/data/imagenet_val/val224")
  ap.add_argument("--out", default="bench/vit_svdq/results")
  ap.add_argument("--bs", type=int, default=100)
  ap.add_argument("--calib-n", type=int, default=1000)
  ap.add_argument("--limit", type=int, default=0, help="debug: only evaluate first N held-out images")
  ap.add_argument("--compile", action="store_true", help="also time torch.compile + CUDA Graph")
  ap.add_argument("--lat-bs", type=int, nargs="+", default=[1, 8, 32, 100])
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)

  kind, qtype, svdq_kwargs = CONFIGS[a.name]
  dtype = torch.float32 if a.name == "fp32" else torch.bfloat16
  model = timm.create_model(MODEL, pretrained=True).cuda().to(dtype).eval()
  cfg = model.pretrained_cfg
  mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
  std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)

  x, y = load_data(a.data)
  # deterministic split: random calib subset (seed 0) drawn from the whole val set
  perm = np.random.RandomState(0).permutation(len(y))
  calib_idx, eval_idx = np.sort(perm[:a.calib_n]), np.sort(perm[a.calib_n:])
  if a.limit:
    eval_idx = eval_idx[:a.limit]

  info = {"name": a.name, "model": MODEL, "dtype": str(dtype), "quant_type": qtype,
          "gpu": torch.cuda.get_device_name(), "n_eval": int(len(eval_idx)), "n_calib": int(a.calib_n),
          "bs": a.bs}
  quant_s = 0.0
  if kind != "float":
    import cache_dit
    from cache_dit import QuantizeConfig
    kwargs = dict(quant_type=qtype, repeated_blocks=["Block"], svdq_kwargs={"runtime_kernel": "tilelang", **svdq_kwargs})
    if kind == "nvfp4":
      kwargs.pop("svdq_kwargs")
      kwargs.update(backend="cache_dit")
    if kind == "svdq" and not qtype.endswith("_dq"):

      def calibrate_fn(**_):
        with torch.inference_mode():
          for i in range(0, len(calib_idx), a.bs):
            model(to_input(x[calib_idx[i:i + a.bs]], mean, std, dtype))

      kwargs["calibrate_fn"] = calibrate_fn
      kwargs["serialize_to"] = f"{a.out}/ckpt_{a.name}"
    t0 = time.time()
    model = cache_dit.quantize(model, QuantizeConfig(**kwargs))
    torch.cuda.synchronize()
    quant_s = time.time() - t0
    n_q = sum(1 for m in model.modules() if type(m).__name__.startswith("SVDQ") or "FP4" in type(m).__name__)
    info["n_quantized_modules"] = n_q
  info["quantize_seconds"] = quant_s
  info["weight_MB"] = weight_bytes(model) / 2**20

  # warm up kernels for the eval batch size (TileLang compiles per shape)
  with torch.inference_mode():
    model(to_input(x[eval_idx[:a.bs]], mean, std, dtype))

  t0 = time.time()
  logits = run_logits(model, x, eval_idx, a.bs, mean, std, dtype)
  info["eval_seconds"] = time.time() - t0
  yt = torch.from_numpy(y[eval_idx])
  top5 = logits.topk(5, dim=1).indices
  info["top1"] = float((top5[:, 0] == yt).float().mean() * 100)
  info["top5"] = float((top5 == yt[:, None]).any(1).float().mean() * 100)
  info["latency"] = {str(b): latency(model, b, dtype) for b in a.lat_bs}
  info["latency_graph"] = {str(b): latency(model, b, dtype, graph=True) for b in a.lat_bs}
  if a.compile:
    # torch.compile fuses the non-quantized ops (LayerNorm, GELU, residual, attention glue); the SVDQ
    # kernels are opaque custom ops. Timed as a CUDA Graph replay of the compiled model.
    cmodel = torch.compile(model)
    info["latency_compile_graph"] = {str(b): latency(cmodel, b, dtype, graph=True) for b in a.lat_bs}
  info["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
  tag = a.name if not a.limit else a.name + "_dbg"
  np.save(f"{a.out}/{tag}_logits.npy", logits.half().numpy())
  np.save(f"{a.out}/eval_idx.npy", eval_idx)
  with open(f"{a.out}/{tag}.json", "w") as f:
    json.dump(info, f, indent=1)
  print(json.dumps(info, indent=1))


if __name__ == "__main__":
  main()
