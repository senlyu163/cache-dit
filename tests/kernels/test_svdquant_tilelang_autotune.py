"""Tests of the TileLang SVDQ config tables and the autotuner (cache_dit.kernels._tilelang.autotune).

CPU tests cover shape parsing, table lookup (nearest tuned M, factor-2 window), source priority
and device checks; GPU tests (SM100-family + TileLang) record the shapes of a quantized layer and
run a small tuning end to end. Every test uses a private user-table directory.
"""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from cache_dit.kernels._tilelang import _tuning as T
from cache_dit.kernels._tilelang import is_tilelang_available

_SIG = {"name": "Test GPU", "capability": [11, 0], "sms": 20}


@pytest.fixture(autouse=True)
def _isolated_tables(tmp_path, monkeypatch):
  monkeypatch.setenv(T.ENV_CACHE_DIR, str(tmp_path / "user"))
  monkeypatch.delenv(T.ENV_CONFIG_FILES, raising=False)
  T.clear_registered_configs()
  yield
  T.clear_registered_configs()
  monkeypatch.undo()
  T.reload_configs()


@pytest.fixture
def fake_device(monkeypatch):
  monkeypatch.setattr(T, "device_signature", lambda device=None: dict(_SIG))
  T.reload_configs()


def _table(configs: dict, device=None) -> dict:
  return {"version": 2, "device": dict(_SIG) if device is None else device, "configs": configs}


def _gemm(swizzle: int, raster: str = "n") -> dict:
  return {"block_N": 256, "num_stages": 4, "cta2": True, "raster": raster, "swizzle": swizzle}


# ----------------------------------------------------------------------------------------------
# CPU
# ----------------------------------------------------------------------------------------------
def test_parse_and_load_shapes(tmp_path) -> None:
  from cache_dit.kernels._tilelang.autotune import load_shapes, parse_shape

  assert parse_shape("4096x3072x3072:64") == T.SVDQShape(4096, 3072, 3072, 64)
  assert parse_shape("16x256x512", rank=32) == T.SVDQShape(16, 256, 512, 32)
  with pytest.raises(ValueError):
    parse_shape("16x256x512")  # no rank
  rec = T.ShapeRecorder()
  for _ in range(3):
    rec.add(T.SVDQShape(128, 256, 512, 32, True, False))
  rec.add(T.SVDQShape(64, 256, 512, 16))
  path = tmp_path / "shapes.json"
  rec.save(path)
  assert load_shapes(path) == rec.counts
  (tmp_path / "list.json").write_text(json.dumps(["128x256x512:32", "128x256x512:32"]))
  assert load_shapes(tmp_path / "list.json") == {T.SVDQShape(128, 256, 512, 32): 2}


def test_check_shape_rejects_unsupported() -> None:
  from cache_dit.kernels._tilelang.autotune import check_shape

  check_shape(T.SVDQShape(77, 640, 704, 48))
  for bad in [
      T.SVDQShape(64, 100, 512, 32),
      T.SVDQShape(64, 256, 500, 32),
      T.SVDQShape(64, 256, 512, 40)
  ]:
    with pytest.raises(ValueError):
      check_shape(bad)


def test_nearest_tuned_m_within_factor_two(fake_device) -> None:
  n, k = 2560, 1280  # not in the shipped Thor table
  key = lambda m: T.config_key("gemm", n, k, 32, m)  # noqa: E731
  T.register_configs({key(1024): _gemm(1), key(4096): _gemm(7)})
  assert T.gemm_config(1024, n, k, 32)["swizzle"] == 1
  assert T.gemm_config(1500, n, k, 32)["swizzle"] == 1  # nearer to 1024 (log scale)
  assert T.gemm_config(3000, n, k, 32)["swizzle"] == 7
  assert T.gemm_config(2048, n, k, 32)["swizzle"] == 7  # tie: the larger tuned M
  assert T.gemm_config(8192, n, k, 32)["swizzle"] == 7  # exactly 2x away still applies
  heuristic = T.default_gemm_config(300, n, k, 32)
  assert T.gemm_config(300, n, k, 32) == heuristic  # > 2x from any tuned M
  assert T.config_source("gemm", 300, n, k, 32) == "heuristic"
  assert T.config_source("gemm", 3000, n, k, 32) == "tuned at M=4096"
  # other N / K / rank do not match
  assert T.gemm_config(1024, n, k, 64) == T.default_gemm_config(1024, n, k, 64)


def test_source_priority_and_device_check(tmp_path, monkeypatch, fake_device) -> None:
  key = T.config_key("gemm", 512, 512, 32, 256)
  T.user_config_path().parent.mkdir(parents=True)
  T.user_config_path().write_text(json.dumps(_table({key: _gemm(3)})))
  T.reload_configs()
  assert T.gemm_config(256, 512, 512, 32)["swizzle"] == 3  # the user table is found by default
  env_file = tmp_path / "project.json"
  env_file.write_text(json.dumps(_table({key: _gemm(5)})))
  monkeypatch.setenv(T.ENV_CONFIG_FILES, str(env_file))
  T.reload_configs()
  assert T.gemm_config(256, 512, 512, 32)["swizzle"] == 5  # env files beat the user table
  T.register_configs({key: _gemm(6)})
  assert T.gemm_config(256, 512, 512, 32)["swizzle"] == 6  # registered tables beat everything
  T.clear_registered_configs()
  other = tmp_path / "other_gpu.json"
  other.write_text(
    json.dumps(_table({key: _gemm(8)}, {
      "name": "B200",
      "capability": [10, 0],
      "sms": 148
    })))
  assert T.read_config_file(other) == {}  # tuned on another GPU: ignored
  assert T.register_configs(other) == 0
  assert T.register_configs(other, check_device=False) == 1
  assert T.gemm_config(256, 512, 512, 32)["swizzle"] == 8


def test_shipped_table_loads_on_thor_signature(monkeypatch) -> None:
  monkeypatch.setattr(T,
                      "device_signature",
                      lambda device=None: {
                        "name": "NVIDIA Thor",
                        "capability": [11, 0],
                        "sms": 20
                      })
  T.reload_configs()
  entries = T.tuned_entries()
  assert T.config_key("gemm", 3072, 3072, 32, 4096) in entries
  assert T.config_source("gemm", 4096, 3072, 3072, 32) == "tuned at M=4096"
  monkeypatch.setattr(T,
                      "device_signature",
                      lambda device=None: {
                        "name": "B200",
                        "capability": [10, 0],
                        "sms": 148
                      })
  T.reload_configs()
  assert T.tuned_entries() == {}


def test_write_table_merges_and_refuses_other_gpu(tmp_path, fake_device) -> None:
  from cache_dit.kernels._tilelang.autotune import write_table

  path = tmp_path / "t.json"
  k1, k2 = T.config_key("gemm", 512, 512, 32, 256), T.config_key("quant", 0, 512, 32, 256)
  write_table(path, {k1: _gemm(1)}, {k1: {"us": 1.0}}, dict(_SIG))
  write_table(path, {k2: {"num_stages": 3}}, {}, dict(_SIG))
  data = json.loads(path.read_text())
  assert set(data["configs"]) == {k1, k2} and data["version"] == T.FORMAT_VERSION
  assert data["results"][k1]["us"] == 1.0 and "tuned_at" in data["results"][k2]
  with pytest.raises(RuntimeError):
    write_table(path, {k1: _gemm(2)}, {}, {"name": "B200", "capability": [10, 0], "sms": 148})


def test_candidates_start_with_the_heuristic() -> None:
  from cache_dit.kernels._tilelang.autotune import gemm_candidates

  for s in [T.SVDQShape(77, 640, 704, 48), T.SVDQShape(4096, 13824, 5120, 32)]:
    for quick in (False, True):
      cands = gemm_candidates(s, quick)
      assert cands[0] == T.default_gemm_config(s.m, s.n, s.k, s.rank)
      assert len({json.dumps(c, sort_keys=True) for c in cands}) == len(cands)
      assert all(not c["cta2"] or c["block_N"] == 256 for c in cands)


# ----------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------
def _require_gpu():
  if not is_tilelang_available():
    pytest.skip("TileLang SVDQ kernels need tilelang and an SM100-family (tcgen05) GPU.")


def _quantized_linear(k, n, rank, seed=6):
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, _quantize_svdq_w4a4_layer

  torch.manual_seed(seed)
  lin = nn.Linear(k, n, bias=True).cuda().to(torch.bfloat16)
  sd = _quantize_svdq_w4a4_layer(lin,
                                 torch.randn(128, k, device="cuda", dtype=torch.bfloat16),
                                 rank=rank,
                                 precision="nvfp4",
                                 torch_dtype=torch.bfloat16,
                                 device="cuda",
                                 return_state_dict=True)
  mod = SVDQW4A4Linear(k,
                       n,
                       rank=rank,
                       bias=True,
                       precision="nvfp4",
                       runtime_kernel="tilelang",
                       torch_dtype=torch.bfloat16,
                       device="cuda")
  mod.load_state_dict(sd)
  return mod


def test_record_shapes_from_a_quantized_layer() -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.autotune import record_shapes

  mod = _quantized_linear(512, 384, 32)
  with torch.no_grad(), record_shapes() as rec:
    for _ in range(3):
      mod(torch.randn(2, 100, 512, device="cuda", dtype=torch.bfloat16))
    mod(torch.randn(64, 512, device="cuda", dtype=torch.bfloat16))
  mod(torch.randn(8, 512, device="cuda", dtype=torch.bfloat16))  # outside: not recorded
  assert rec.counts == {T.SVDQShape(200, 384, 512, 32): 3, T.SVDQShape(64, 384, 512, 32): 1}


def test_tune_small_shape_end_to_end(tmp_path) -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.autotune import record_shapes, tune

  mod = _quantized_linear(512, 384, 32)
  x = torch.randn(200, 512, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad(), record_shapes() as rec:
    y0 = mod(x)
  out = tmp_path / "tuned.json"
  report = tune(rec, out=out, quick=True, jobs=1, trials=2, limit=3, log=None)
  (res, ) = report.results
  assert res.shape == T.SVDQShape(200, 384, 512, 32) and res.tuned_us > 0
  assert res.tuned_us <= res.default_us * 1.05
  data = json.loads(out.read_text())
  gkey = T.config_key("gemm", 384, 512, 32, 200)
  assert data["configs"][gkey] == res.gemm
  assert T.gemm_config(200, 384, 512, 32) == {
    **T.default_gemm_config(200, 384, 512, 32),
    **res.gemm
  }
  assert T.config_source("quant", 200, 0, 512, 32) == "tuned at M=200"
  with torch.no_grad():
    y1 = mod(x)  # now launched with the tuned configs
  rel = ((y1.float() - y0.float()).norm() / y0.float().norm()).item()
  assert rel < 1e-3
