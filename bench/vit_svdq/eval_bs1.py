"""timm ViT-B/16 (`vit_base_patch16_224`) on ImageNet-val at batch size 1: FP32 / BF16 / SVDQuant.

One invocation evaluates one config and writes ``<out>/<name>.json`` and ``<out>/<name>_logits.npy``;
``bench/vit_svdq/report_bs1.py`` builds the report from them.

* Data: the 50k val images preprocessed with timm's eval transform (``prep_imagenet_val.py``). A
  fixed random 1000 images (seed 0) is held out for PTQ calibration; every config, the baselines
  included, is scored on the other 49000.
* Batch size 1 everywhere: PTQ calibration feeds the 1000 images one at a time, the accuracy pass
  runs the 49000 images one at a time, latency is per single image.
* ``fp32`` is strict IEEE FP32 (the original precision of the timm weights): the NGC container sets
  ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1``, which forces TF32 for FP32 GEMMs; it is removed below
  before torch initializes cuBLAS, and conv / matmul FP32 precision is set to ``ieee``.
* The accuracy pass replays a CUDA graph of the model (the same kernels as eager execution; the
  first images are checked against eager execution bit for bit).
* The TileLang SVDQ kernels use the M=197 (batch 1) tuning table ``tuning/vitb_bs1.json`` unless
  ``CACHE_DIT_TL_SVDQ_CONFIGS`` is set.
"""
import os

os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
_HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CACHE_DIT_TL_SVDQ_CONFIGS", os.path.join(_HERE, "tuning", "vitb_bs1.json"))

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402

MODEL = "vit_base_patch16_224.augreg2_in21k_ft_in1k"  # timm's default tag of vit_base_patch16_224
LINEAR_SHAPES = [(2304, 768), (768, 768), (3072, 768), (768, 3072)]  # (N, K): qkv, proj, fc1, fc2

# name -> (activation / weight dtype, SVDQ quant_type or None)
CONFIGS = {
  "fp32": (torch.float32, None),
  "fp32_tf32": (torch.float32, None),  # FP32 weights, TF32 tensor-core GEMM / conv (NGC default)
  "bf16": (torch.bfloat16, None),
  "svdq_r32": (torch.bfloat16, "svdq_nvfp4_r32"),
  "svdq_r64": (torch.bfloat16, "svdq_nvfp4_r64"),
  "svdq_r128": (torch.bfloat16, "svdq_nvfp4_r128"),
  "svdq_r32_dq": (torch.bfloat16, "svdq_nvfp4_r32_dq"),
}


def fp32_gemm_err() -> float:
  a = torch.randn(1024, 1024, device="cuda")
  b = torch.randn(1024, 1024, device="cuda")
  r = a.double() @ b.double()
  return (((a @ b).double() - r).norm() / r.norm()).item()


def strict_fp32() -> float:
  """Disable TF32 for FP32 matmul / conv and return the measured FP32 GEMM error vs FP64."""

  torch.backends.cuda.matmul.fp32_precision = "ieee"
  torch.backends.cudnn.conv.fp32_precision = "ieee"
  err = fp32_gemm_err()
  assert err < 1e-5, f"FP32 GEMM is not IEEE FP32 (rel err {err:.2e}); TF32 still active?"
  return err


def tf32() -> float:
  """Enable TF32 for FP32 matmul / conv (what the NGC container does by default)."""

  torch.backends.cuda.matmul.fp32_precision = "tf32"
  torch.backends.cudnn.conv.fp32_precision = "tf32"
  err = fp32_gemm_err()
  assert err > 1e-5, f"TF32 is not active (rel err {err:.2e})"
  return err


def to_input(xb, mean, std, dtype):
  """uint8 [B, 224, 224, 3] -> normalized NCHW (timm ToTensor + Normalize, in FP32) in ``dtype``."""

  t = torch.from_numpy(np.ascontiguousarray(xb)).cuda()
  t = t.permute(0, 3, 1, 2).float().div_(255)
  return ((t - mean) / std).to(dtype).contiguous()


def capture(fn, static_in):
  side = torch.cuda.Stream()
  side.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(side):
    for _ in range(3):
      fn(static_in)
  torch.cuda.current_stream().wait_stream(side)
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    static_out = fn(static_in)
  torch.cuda.synchronize()
  return g, static_out


def time_fn(run, warmup=50, iters=200, rounds=5):
  """Single-image latency: every iteration starts on an idle GPU and is synchronized."""

  for _ in range(warmup):
    run()
  torch.cuda.synchronize()
  gpu, wall = [], []
  for _ in range(rounds):
    for _ in range(iters):
      s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
      t0 = time.perf_counter()
      s.record()
      run()
      e.record()
      e.synchronize()
      wall.append((time.perf_counter() - t0) * 1e3)
      gpu.append(s.elapsed_time(e))
  gpu, wall = np.array(gpu), np.array(wall)
  return {
    "median_ms": float(np.median(gpu)),
    "mean_ms": float(gpu.mean()),
    "p5_ms": float(np.percentile(gpu, 5)),
    "p95_ms": float(np.percentile(gpu, 95)),
    "min_ms": float(gpu.min()),
    "wall_median_ms": float(np.median(wall)),
    "round_medians_ms": [float(np.median(gpu[i * iters:(i + 1) * iters])) for i in range(rounds)],
    "n": int(len(gpu)),
  }


def tensor_bytes(ts):
  return sum(t.numel() * t.element_size() for t in ts if t is not None)


def deployed_weight_bytes(model):
  """Bytes of the weights one forward reads: TileLang packs for SVDQ layers, float params elsewhere.

  ``SVDQW4A4Linear`` also keeps its native (checkpoint-layout) tensors as parameters / buffers; the
  TileLang forward never reads them, so they count as resident memory only.
  """

  total = 0
  for mod in model.modules():
    if type(mod).__name__ == "SVDQW4A4Linear":
      p = mod._get_tilelang_pack()
      total += tensor_bytes(
        [p.qweight, p.wscales, p.lora_up, p.scale, p.bias, p.lora_down_t, p.rsmooth])
    else:
      total += tensor_bytes(list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False)))
  return total


def env_info():
  def read(p):
    try:
      return open(p).read().strip()
    except OSError:
      return None

  def git(*args):
    try:
      return subprocess.check_output(["git", *args], cwd=_HERE, text=True).strip()
    except Exception:
      return None

  import tilelang

  return {
    "gpu": torch.cuda.get_device_name(),
    "sms": torch.cuda.get_device_properties(0).multi_processor_count,
    "gpu_clock_hz": read("/sys/class/devfreq/gpu-gpc-0/cur_freq"),
    "emc_clock_hz": read("/sys/class/devfreq/bwmgr/cur_freq"),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "timm": timm.__version__,
    "tilelang": tilelang.__version__,
    "git_commit": git("rev-parse", "--short", "HEAD"),
    "git_dirty": git("status", "--porcelain", "--untracked-files=no"),
    "tl_svdq_configs": os.environ.get("CACHE_DIT_TL_SVDQ_CONFIGS"),
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("name", choices=list(CONFIGS))
  ap.add_argument("--data", default="/root/data/imagenet_val/val224_timm")
  ap.add_argument("--out", default=os.path.join(_HERE, "results_bs1"))
  ap.add_argument("--ckpt-dir", default=".tmp/vit_svdq_ckpt")
  ap.add_argument("--calib-n", type=int, default=1000)
  ap.add_argument("--calib-precision", default="high", choices=["low", "medium", "high"])
  ap.add_argument("--limit", type=int, default=0, help="debug: only score the first N images")
  ap.add_argument("--no-compile", action="store_true")
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  torch.manual_seed(0)

  dtype, qtype = CONFIGS[a.name]
  info = {"name": a.name, "model": MODEL, "dtype": str(dtype), "quant_type": qtype, "batch_size": 1}
  info["fp32_gemm_rel_err_vs_fp64"] = tf32() if a.name == "fp32_tf32" else strict_fp32()
  info["env"] = env_info()

  model = timm.create_model(MODEL, pretrained=True).cuda().to(dtype).eval()
  cfg = model.pretrained_cfg
  mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
  std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
  x = np.load(f"{a.data}_x.npy", mmap_mode="r")
  y = np.load(f"{a.data}_y.npy").astype(np.int64)
  perm = np.random.RandomState(0).permutation(len(y))
  calib_idx, eval_idx = np.sort(perm[:a.calib_n]), np.sort(perm[a.calib_n:])
  if a.limit:
    eval_idx = eval_idx[:a.limit]
  info.update(n_eval=int(len(eval_idx)), n_calib=int(a.calib_n))

  if qtype is not None:
    import cache_dit
    from cache_dit import QuantizeConfig
    from cache_dit.kernels._tilelang._tuning import config_source

    kw = dict(quant_type=qtype,
              repeated_blocks=["Block"],
              svdq_kwargs={
                "runtime_kernel": "tilelang",
                "calibrate_precision": a.calib_precision
              })
    calib_s = [0.0]
    if not qtype.endswith("_dq"):

      def calibrate_fn(**_):
        t0 = time.time()
        with torch.inference_mode():
          for i in calib_idx:  # batch size 1
            model(to_input(x[i:i + 1], mean, std, dtype))
        torch.cuda.synchronize()
        calib_s[0] = time.time() - t0

      kw.update(calibrate_fn=calibrate_fn, serialize_to=os.path.join(a.ckpt_dir, a.name))
    t0 = time.time()
    model = cache_dit.quantize(model, QuantizeConfig(**kw))
    torch.cuda.synchronize()
    info["quantize_seconds"] = time.time() - t0
    info["calibrate_seconds"] = calib_s[0]
    info["calibrate_precision"] = a.calib_precision
    qmods = [m for m in model.modules() if type(m).__name__ == "SVDQW4A4Linear"]
    info["n_quantized_linears"] = len(qmods)
    rank = qmods[0].rank
    info["kernel_configs"] = {
      f"{n}x{k}": {
        "quant": config_source("quant", 197, 0, k, rank),
        "gemm": config_source("gemm", 197, n, k, rank)
      }
      for n, k in LINEAR_SHAPES
    }
  info["deployed_weight_MB"] = deployed_weight_bytes(model) / 2**20
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  info["resident_alloc_MB"] = torch.cuda.memory_allocated() / 2**20

  # ---------------- accuracy pass (batch 1, CUDA graph replay) ----------------
  with torch.inference_mode():
    static_in = to_input(x[eval_idx[:1]], mean, std, dtype)  # also triggers the TileLang JIT
    model(static_in)
    g, static_out = capture(model, static_in)
    logits = torch.empty(len(eval_idx), static_out.shape[-1], device="cuda", dtype=torch.float32)
    t0 = time.time()
    chunk = 500
    for s in range(0, len(eval_idx), chunk):
      xb = to_input(x[eval_idx[s:s + chunk]], mean, std, dtype)
      for j in range(xb.shape[0]):
        static_in.copy_(xb[j:j + 1])
        g.replay()
        logits[s + j].copy_(static_out[0])
    torch.cuda.synchronize()
    info["eval_seconds"] = time.time() - t0
    # graph replay == eager execution, bit for bit, on the first images
    n_chk = min(64, len(eval_idx))
    xb = to_input(x[eval_idx[:n_chk]], mean, std, dtype)
    eager = torch.cat([model(xb[j:j + 1]).float() for j in range(n_chk)])
    info["graph_vs_eager_max_abs"] = float((eager - logits[:n_chk]).abs().max())
  logits = logits.cpu()
  yt = torch.from_numpy(y[eval_idx])
  top5 = logits.topk(5, dim=1).indices
  info["top1"] = float((top5[:, 0] == yt).float().mean() * 100)
  info["top5"] = float((top5 == yt[:, None]).any(1).float().mean() * 100)
  print(f"{a.name}: top1 {info['top1']:.3f} top5 {info['top5']:.3f} ({info['eval_seconds']:.0f} s)",
        flush=True)

  # ---------------- latency (batch 1) ----------------
  with torch.inference_mode():
    inp = to_input(x[eval_idx[:1]], mean, std, dtype)
    lat = {"eager": time_fn(lambda: model(inp))}
    g1, _ = capture(model, inp)
    lat["graph"] = time_fn(g1.replay)
    if not a.no_compile:
      cmodel = torch.compile(model)
      ref = model(inp).float()
      t0 = time.time()
      out_c = cmodel(inp).float()
      info["compile_seconds"] = time.time() - t0
      info["compile_vs_eager_max_abs"] = float((out_c - ref).abs().max())
      gc, _ = capture(cmodel, inp)
      lat["compile_graph"] = time_fn(gc.replay)
  info["latency"] = lat
  info["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
  tag = a.name if not a.limit else a.name + "_dbg"
  np.save(os.path.join(a.out, f"{tag}_logits.npy"), logits.numpy())
  np.save(os.path.join(a.out, "eval_idx.npy"), eval_idx)
  with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
    json.dump(info, f, indent=1)
  print(json.dumps({k: v for k, v in info.items() if k != "env"}, indent=1))


if __name__ == "__main__":
  main()
