"""Profiling and sanity-check helpers for the batch-1 ViT-B/16 SVDQuant report.

Run after eval_bs1.py, with the GPU otherwise idle. Modes:

* ``graph <config>``: build the config like eval_bs1.py, capture the batch-1 forward in a CUDA graph and
  replay it ``--iters`` times (each replay on an idle GPU, synchronized) inside a
  ``cudaProfilerStart/Stop`` range. Run it under nsys and analyze with analyze_nsys.py::

    nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \\
        --capture-range-end=stop -f true -o .tmp/nsys/<config> \\
        python bench/vit_svdq/profile_bs1.py graph <config>

* ``cpu``: host-side cost of one eager call of each linear layer shape (BF16 ``nn.Linear`` vs the
  TileLang ``SVDQW4A4Linear``), i.e. the work the CPU does per layer in eager mode, plus a cProfile of
  the SVDQ call path.
* ``launch``: the per-kernel floor of a CUDA graph on this GPU (a graph of back-to-back tiny kernels).
* ``host <config>``: host time of each linear-layer call inside the full eager model.
* ``one <config>``: one eager forward inside a profiler range, for ncu::

    ncu --profile-from-start off --clock-control none -k regex:"quantize_w4a4|gemm_w4a4" -c 8 \\
        --section SpeedOfLight --section LaunchStats -f -o .tmp/ncu/<config> \\
        python bench/vit_svdq/profile_bs1.py one <config>

* ``fullval``: strict-FP32 accuracy on all 50000 val images (sanity check against timm's table).

PTQ configs calibrate on 32 images here: the kernels (and their timing) do not depend on the
calibration data.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_bs1 as E  # noqa: E402  (sets the TF32 / tuning-table environment first)

import argparse  # noqa: E402
import cProfile  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pstats  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402


def build(name, calib_n=32):
  dtype, qtype = E.CONFIGS[name]
  E.strict_fp32()
  model = timm.create_model(E.MODEL, pretrained=True).cuda().to(dtype).eval()
  cfg = model.pretrained_cfg
  mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
  std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
  x = np.load("/root/data/imagenet_val/val224_timm_x.npy", mmap_mode="r")
  if qtype is not None:
    import cache_dit
    from cache_dit import QuantizeConfig

    kw = dict(quant_type=qtype,
              repeated_blocks=["Block"],
              svdq_kwargs={
                "runtime_kernel": "tilelang",
                "calibrate_precision": "medium"
              })
    if not qtype.endswith("_dq"):

      def calibrate_fn(**_):
        with torch.inference_mode():
          for i in range(calib_n):
            model(E.to_input(x[i:i + 1], mean, std, dtype))

      kw.update(calibrate_fn=calibrate_fn, serialize_to=f".tmp/vit_svdq_ckpt/prof_{name}")
    model = cache_dit.quantize(model, QuantizeConfig(**kw))
  return model, E.to_input(x[:1], mean, std, dtype)


def layer_bytes(model):
  """Weight bytes one call of each linear type reads (block 0; all blocks have the same shapes)."""

  out = {}
  blk = model.blocks[0]
  for t, mod in (("qkv", blk.attn.qkv), ("proj", blk.attn.proj), ("fc1", blk.mlp.fc1),
                 ("fc2", blk.mlp.fc2), ("head", model.head)):
    if type(mod).__name__ == "SVDQW4A4Linear":
      p = mod._get_tilelang_pack()
      parts = {
        "codes": p.qweight,
        "block_scales": p.wscales,
        "lora_up": p.lora_up,
        "lora_down": p.lora_down_t,
        "channel_scale": p.scale,
        "bias": p.bias,
        "rsmooth": p.rsmooth
      }
      out[t] = {k: E.tensor_bytes([v]) for k, v in parts.items()}
    else:
      out[t] = {"weight": E.tensor_bytes([mod.weight]), "bias": E.tensor_bytes([mod.bias])}
    out[t]["total"] = sum(out[t].values())
  return out


def mode_graph(a):
  model, inp = build(a.config)
  os.makedirs(".tmp/prof", exist_ok=True)
  with open(f".tmp/prof/{a.config}_bytes.json", "w") as f:
    json.dump(layer_bytes(model), f, indent=1)
  with torch.inference_mode():
    model(inp)
    g, _ = E.capture(model, inp)
    for _ in range(50):
      g.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(a.iters):
      g.replay()
      torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
  print(f"profiled {a.iters} replays of {a.config}")


def mode_cpu(a):
  """Host time per eager call (no synchronization inside the timed loop: the CPU is the bottleneck)."""

  from cache_dit.quantization.svdquant import SVDQW4A4Linear, _quantize_svdq_w4a4_layer

  rows = []
  prof_text = None
  for n, k in E.LINEAR_SHAPES:
    lin = torch.nn.Linear(k, n, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 197, k, device="cuda", dtype=torch.bfloat16)
    sd = _quantize_svdq_w4a4_layer(lin,
                                   x[0],
                                   rank=32,
                                   precision="nvfp4",
                                   torch_dtype=torch.bfloat16,
                                   device="cuda",
                                   return_state_dict=True)
    mod = SVDQW4A4Linear(k,
                         n,
                         rank=32,
                         bias=True,
                         precision="nvfp4",
                         runtime_kernel="tilelang",
                         torch_dtype=torch.bfloat16,
                         device="cuda")
    mod.load_state_dict(sd)
    res = {}
    with torch.inference_mode():
      for label, fn in (("bf16 nn.Linear", lin), ("SVDQW4A4Linear (tilelang)", mod)):
        for _ in range(200):
          fn(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
          t0 = time.perf_counter()
          for _ in range(500):
            fn(x)
          ts.append((time.perf_counter() - t0) / 500 * 1e6)
          torch.cuda.synchronize()
        res[label] = float(np.median(ts))
      if prof_text is None:
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(500):
          mod(x)
        pr.disable()
        torch.cuda.synchronize()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
        prof_text = s.getvalue()
    rows.append({"shape": f"197x{n}x{k}", **res})
    print(rows[-1], flush=True)
  out = {"per_call_host_us": rows, "cprofile_svdq_768x2304": prof_text}
  os.makedirs(".tmp/prof", exist_ok=True)
  with open(".tmp/prof/cpu_per_layer.json", "w") as f:
    json.dump(out, f, indent=1)
  print(prof_text)


def mode_launch(a):
  """Per-kernel time of a CUDA graph of n back-to-back 1-element kernels."""

  t = torch.zeros(1, device="cuda")
  res = {}
  for n in (1, 50, 200):

    def body():
      for _ in range(n):
        t.add_(1)

    g, _ = E.capture(lambda _x: body(), None)
    lat = E.time_fn(g.replay, warmup=20, iters=200, rounds=3)
    res[n] = lat["median_ms"] * 1e3
  per_kernel = (res[200] - res[50]) / 150
  out = {"graph_us": res, "per_kernel_us": per_kernel}
  print(out)
  os.makedirs(".tmp/prof", exist_ok=True)
  with open(".tmp/prof/launch_floor.json", "w") as f:
    json.dump(out, f, indent=1)


def mode_host(a):
  """Host (CPU) time of every linear-layer call inside one eager forward of the full model.

  Eager batch-1 inference is CPU-bound on Thor (the GPU finishes each kernel before the next is
  issued), so the host time of a layer is what it costs in eager mode. Hooks add ~1 us per call
  to both module types alike.
  """

  model, inp = build(a.config)
  per = {}

  def pre(mod, args):
    mod._t0 = time.perf_counter()

  def post(mod, args, out):
    per.setdefault(type(mod).__name__, []).append((time.perf_counter() - mod._t0) * 1e6)

  hs = []
  for mod in model.modules():
    if isinstance(mod, torch.nn.Linear) or type(mod).__name__ == "SVDQW4A4Linear":
      hs += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
  with torch.inference_mode():
    for _ in range(30):
      model(inp)
    torch.cuda.synchronize()
    per.clear()
    n = 200
    for _ in range(n):
      model(inp)
    torch.cuda.synchronize()
    for h in hs:
      h.remove()
    for _ in range(30):
      model(inp)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
      model(inp)
    torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) / n * 1e3
  out = {
    "config": a.config,
    "eager_forward_ms": fwd_ms,
    "per_type": {
      k: {
        "calls_per_forward": len(v) // n,
        "median_us_per_call": float(np.median(v)),
        "sum_ms_per_forward": float(np.sum(v) / n / 1e3)
      }
      for k, v in per.items()
    }
  }
  print(json.dumps(out, indent=1))
  os.makedirs(".tmp/prof", exist_ok=True)
  with open(f".tmp/prof/host_{a.config}.json", "w") as f:
    json.dump(out, f, indent=1)


def mode_one(a):
  """One eager forward inside cudaProfilerStart/Stop (for ncu --profile-from-start off)."""

  model, inp = build(a.config)
  with torch.inference_mode():
    for _ in range(5):
      model(inp)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    model(inp)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def mode_fullval(a):
  """Strict-FP32 top-1 / top-5 on all 50000 val images (49000 from results_bs1 + the 1000 held out)."""

  model, _ = build("fp32")
  cfg = model.pretrained_cfg
  mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
  std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
  x = np.load("/root/data/imagenet_val/val224_timm_x.npy", mmap_mode="r")
  y = np.load("/root/data/imagenet_val/val224_timm_y.npy").astype(np.int64)
  calib_idx = np.sort(np.random.RandomState(0).permutation(len(y))[:1000])
  R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_bs1")
  eval_idx = np.load(f"{R}/eval_idx.npy")
  with torch.inference_mode():
    lc = torch.cat([model(E.to_input(x[i:i + 1], mean, std, torch.float32)).float().cpu()
                    for i in calib_idx])
  le = torch.from_numpy(np.load(f"{R}/fp32_logits.npy")).float()
  logits = torch.cat([le, lc])
  yt = torch.from_numpy(np.concatenate([y[eval_idx], y[calib_idx]]))
  top5 = logits.topk(5, 1).indices
  out = {
    "n": int(len(yt)),
    "top1": float((top5[:, 0] == yt).float().mean() * 100),
    "top5": float((top5 == yt[:, None]).any(1).float().mean() * 100),
    "calib_subset_top1": float((lc.argmax(1) == torch.from_numpy(y[calib_idx])).float().mean() * 100),
  }
  print(json.dumps(out, indent=1))
  os.makedirs(".tmp/prof", exist_ok=True)
  with open(".tmp/prof/fullval_fp32.json", "w") as f:
    json.dump(out, f, indent=1)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("mode", choices=["graph", "cpu", "launch", "host", "one", "fullval"])
  ap.add_argument("config", nargs="?", default="svdq_r32")
  ap.add_argument("--iters", type=int, default=100)
  a = ap.parse_args()
  torch.manual_seed(0)
  {
    "graph": mode_graph,
    "cpu": mode_cpu,
    "launch": mode_launch,
    "host": mode_host,
    "one": mode_one,
    "fullval": mode_fullval
  }[a.mode](a)
