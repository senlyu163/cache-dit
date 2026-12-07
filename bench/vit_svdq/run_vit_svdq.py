"""End-to-end SVDQuant NVFP4 for timm ViT-B/16 on Jetson Thor: quantize, save, load, infer, evaluate.

Written for: someone who wants to quantize ``vit_base_patch16_224`` with SVDQuant (W4A4 NVFP4 + LoRA
branch) and run it at batch size 1 on a Thor-class (SM100-family) GPU with the TileLang kernels.

Steps (each one can be run alone):

  quantize   PTQ calibration on N images (batch 1) -> checkpoint (``--ckpt-dir/<name>``);
             ``--dq`` skips calibration (identity smoothing, "data-free")
  eval       ImageNet-val top-1 / top-5 at batch 1 with the quantized model (CUDA graph replay)
  latency    single-image latency: BF16 baseline vs SVDQuant (eager and CUDA graph)
  predict    top-5 classes for image files (``--images a.jpg b.jpg``)

Examples (from the repository root)::

  # quantize + evaluate + time everything, rank 32 (the best batch-1 choice), fused runtime
  PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py all --rank 32

  # only quantize, then later reuse the checkpoint
  PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py quantize --rank 64
  PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py eval latency --rank 64

  # classify two pictures
  PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py predict --rank 32 --images cat.jpg dog.jpg

Data: ``prep_imagenet_val.py`` decodes ImageNet-1k val into ``/root/data/imagenet_val/val224_timm_{x,y}.npy``
(``--data`` points at the common prefix). ``quantize`` needs it for calibration (1000 images held
out with seed 0, never used for scoring); ``eval`` scores the other 49000.

Runtime: ``--runtime fused`` (default) fuses the activation quantization into the producing
kernels (residual add + LayerNorm, GELU) and runs the patch embedding as a GEMM; ``--runtime plain``
uses the stock ``SVDQW4A4Linear`` forward. GEMM kernel configs come from ``tuning/vitb_bs1.json``
(tuned for M = 197); ``CACHE_DIT_TL_SVDQ_CONFIGS`` overrides it.
"""
from __future__ import annotations

import os

os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)  # NGC forces TF32 for FP32 GEMMs
_HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CACHE_DIT_TL_SVDQ_CONFIGS", os.path.join(_HERE, "tuning", "vitb_bs1.json"))

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, _HERE)
MODEL = "vit_base_patch16_224.augreg2_in21k_ft_in1k"  # timm's default tag of vit_base_patch16_224
DTYPE = torch.bfloat16


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def make_model() -> torch.nn.Module:
  return timm.create_model(MODEL, pretrained=True).cuda().to(DTYPE).eval()


def norm_stats(model):
  cfg = model.pretrained_cfg
  return (torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1),
          torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1))


def to_input(xb: np.ndarray, mean, std) -> torch.Tensor:
  """uint8 [B, 224, 224, 3] (timm-resized, center-cropped) -> normalized NCHW BF16."""

  t = torch.from_numpy(np.ascontiguousarray(xb)).cuda().permute(0, 3, 1, 2).float().div_(255)
  return ((t - mean) / std).to(DTYPE).contiguous()


def load_data(prefix: str, calib_n: int):
  x = np.load(f"{prefix}_x.npy", mmap_mode="r")
  y = np.load(f"{prefix}_y.npy").astype(np.int64)
  perm = np.random.RandomState(0).permutation(len(y))
  return x, y, np.sort(perm[:calib_n]), np.sort(perm[calib_n:])


def ckpt_path(a) -> str:
  return os.path.join(a.ckpt_dir, f"svdq_r{a.rank}{'_dq' if a.dq else ''}")


def graph_of(fn, static_in):
  side = torch.cuda.Stream()
  side.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(side):
    for _ in range(3):
      fn(static_in)
  torch.cuda.current_stream().wait_stream(side)
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    out = fn(static_in)
  torch.cuda.synchronize()
  return g, out


def time_median_ms(run, warmup=50, iters=300) -> float:
  """Single-image latency: every iteration starts on an idle GPU and is synchronized."""

  for _ in range(warmup):
    run()
  torch.cuda.synchronize()
  ts = []
  for _ in range(iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    run()
    e.record()
    e.synchronize()
    ts.append(s.elapsed_time(e))
  return float(np.median(ts))


# ------------------------------------------------------------------------------------------------
# steps
# ------------------------------------------------------------------------------------------------
def step_quantize(a) -> None:
  import cache_dit
  from cache_dit import QuantizeConfig

  quant_type = f"svdq_nvfp4_r{a.rank}" + ("_dq" if a.dq else "")
  path = ckpt_path(a)
  x, _, calib_idx, _ = load_data(a.data, a.calib_n)
  model = make_model()
  mean, std = norm_stats(model)
  kw = dict(quant_type=quant_type,
            repeated_blocks=["Block"],
            svdq_kwargs={
              "runtime_kernel": "tilelang",
              "calibrate_precision": a.calib_precision
            })
  if not a.dq:

    def calibrate_fn(**_):
      with torch.inference_mode():
        for i in calib_idx:  # batch size 1
          model(to_input(x[i:i + 1], mean, std))
      torch.cuda.synchronize()

    kw.update(calibrate_fn=calibrate_fn, serialize_to=path)
  t0 = time.time()
  model = cache_dit.quantize(model, QuantizeConfig(**kw))
  torch.cuda.synchronize()
  print(f"[quantize] {quant_type}: {time.time() - t0:.0f} s"
        f"{'' if a.dq else f' (calibrated on {len(calib_idx)} images at batch 1)'}")
  if a.dq:  # data-free quantization is not serialized by cache-dit: it takes seconds, redo it per run
    print("[quantize] DQ needs no calibration; the model is re-quantized in every run.")
  else:
    print(f"[quantize] checkpoint -> {path}")


def build_quantized(a):
  """The quantized model (from the checkpoint, or data-free for ``--dq``) with the chosen runtime."""

  import cache_dit
  from cache_dit import QuantizeConfig

  model = make_model()
  if a.dq:
    model = cache_dit.quantize(
      model,
      QuantizeConfig(quant_type=f"svdq_nvfp4_r{a.rank}_dq",
                     repeated_blocks=["Block"],
                     svdq_kwargs={"runtime_kernel": "tilelang"}))
  else:
    path = ckpt_path(a)
    if not os.path.isdir(path):
      raise SystemExit(f"no checkpoint at {path}; run the 'quantize' step first")
    model = cache_dit.load(model, path)
  if a.runtime == "fused":
    from vit_svdq_fused import apply_fused_runtime
    apply_fused_runtime(model)
  return model


def step_eval(a) -> dict:
  x, y, _, eval_idx = load_data(a.data, a.calib_n)
  if a.limit:
    eval_idx = eval_idx[:a.limit]
  model = build_quantized(a)
  mean, std = norm_stats(model)
  with torch.inference_mode():
    static_in = to_input(x[eval_idx[:1]], mean, std)
    g, static_out = graph_of(model, static_in)
    logits = torch.empty(len(eval_idx), static_out.shape[-1], device="cuda")
    t0 = time.time()
    for s in range(0, len(eval_idx), 500):
      xb = to_input(x[eval_idx[s:s + 500]], mean, std)
      for j in range(xb.shape[0]):  # one image per forward
        static_in.copy_(xb[j:j + 1])
        g.replay()
        logits[s + j].copy_(static_out[0])
    torch.cuda.synchronize()
    secs = time.time() - t0
  logits = logits.cpu()
  yt = torch.from_numpy(y[eval_idx])
  top5 = logits.topk(5, dim=1).indices
  res = {
    "config": f"svdq r{a.rank} {'DQ' if a.dq else 'PTQ'} / {a.runtime}",
    "n_images": len(eval_idx),
    "top1": float((top5[:, 0] == yt).float().mean() * 100),
    "top5": float((top5 == yt[:, None]).any(1).float().mean() * 100),
    "seconds": secs,
  }
  print(f"[eval] {res['config']}: top-1 {res['top1']:.3f}%  top-5 {res['top5']:.3f}%  "
        f"({res['n_images']} images, batch 1, {secs:.0f} s)")
  return res


def step_latency(a) -> dict:
  x, _, _, eval_idx = load_data(a.data, a.calib_n)
  res = {}
  rows = [("bf16", None), ("svdq", a.runtime)]
  for name, runtime in rows:
    if runtime is None:
      model = make_model()
      if a.bf16_pe_gemm:
        from vit_svdq_fused import patch_embed_as_gemm
        patch_embed_as_gemm(model)
    else:
      model = build_quantized(a)
    mean, std = norm_stats(model)
    inp = to_input(x[eval_idx[:1]], mean, std)
    with torch.inference_mode():
      model(inp)
      res[f"{name}_eager_ms"] = time_median_ms(lambda: model(inp), iters=a.iters)
      g, _ = graph_of(model, inp)
      res[f"{name}_graph_ms"] = time_median_ms(g.replay, iters=a.iters)
    del model
    torch.cuda.empty_cache()
  print(f"[latency] batch 1, median over {a.iters} single-image runs")
  print(f"          BF16      eager {res['bf16_eager_ms']:.3f} ms   CUDA graph {res['bf16_graph_ms']:.3f} ms")
  print(f"          SVDQ r{a.rank} eager {res['svdq_eager_ms']:.3f} ms   CUDA graph {res['svdq_graph_ms']:.3f} ms"
        f"   ({res['bf16_graph_ms'] / res['svdq_graph_ms']:.2f}x vs BF16 graph)")
  if not a.bf16_pe_gemm and a.runtime == "fused":
    print("          note: the fused runtime also uses the GEMM patch embedding, the BF16 baseline keeps "
          "timm's convolution; pass --bf16-pe-gemm for an equal-footing baseline")
  return res


def step_predict(a) -> None:
  from PIL import Image
  from timm.data import create_transform, resolve_data_config

  model = build_quantized(a)
  cfg = resolve_data_config({}, model=model)
  tf = create_transform(**cfg)
  names = None
  try:
    from timm.data import ImageNetInfo
    names = ImageNetInfo().label_descriptions()
  except Exception:
    pass
  with torch.inference_mode():
    for p in a.images:
      img = tf(Image.open(p).convert("RGB")).unsqueeze(0).cuda().to(DTYPE)
      prob = model(img).float().softmax(-1)[0]
      v, i = prob.topk(5)
      print(f"[predict] {p}")
      for pv, iv in zip(v.tolist(), i.tolist()):
        print(f"    {pv * 100:6.2f}%  class {iv}{'  ' + names[iv] if names else ''}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("steps", nargs="+", choices=["quantize", "eval", "latency", "predict", "all"])
  ap.add_argument("--rank", type=int, default=32, choices=[16, 32, 48, 64, 96, 128], help="LoRA rank")
  ap.add_argument("--dq", action="store_true", help="data-free quantization (no calibration)")
  ap.add_argument("--runtime", choices=["fused", "plain"], default="fused")
  ap.add_argument("--data", default="/root/data/imagenet_val/val224_timm")
  ap.add_argument("--ckpt-dir", default=os.path.join(_HERE, "..", "..", ".tmp", "vit_svdq_ckpt"))
  ap.add_argument("--calib-n", type=int, default=1000)
  ap.add_argument("--calib-precision", default="high", choices=["low", "medium", "high"])
  ap.add_argument("--limit", type=int, default=0, help="eval: only the first N images")
  ap.add_argument("--iters", type=int, default=300, help="latency: timed runs")
  ap.add_argument("--images", nargs="*", default=[], help="predict: image files")
  ap.add_argument("--json", default="", help="write the eval / latency results here")
  ap.add_argument("--bf16-pe-gemm", action="store_true", help="latency: BF16 baseline with the GEMM patch embedding")
  a = ap.parse_args()
  torch.manual_seed(0)
  steps = ["quantize", "eval", "latency"] if "all" in a.steps else a.steps
  out = {}
  if "quantize" in steps:
    if a.dq:
      print("[quantize] --dq: nothing to save")
    else:
      step_quantize(a)
  if "eval" in steps:
    out["eval"] = step_eval(a)
  if "latency" in steps:
    out["latency"] = step_latency(a)
  if "predict" in steps:
    if not a.images:
      raise SystemExit("predict needs --images")
    step_predict(a)
  if a.json:
    with open(a.json, "w") as f:
      json.dump(out, f, indent=1)


if __name__ == "__main__":
  main()
