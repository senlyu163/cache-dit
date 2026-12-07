"""Decode ImageNet-1k val webdataset shards into a uint8 [N,224,224,3] memmap.

Preprocessing is timm's own eval transform for vit_base_patch16_224 (augreg2_in21k_ft_in1k):
`timm.data.create_transform(**resolve_data_config(model))`, i.e. bicubic Resize(248) of the short
side (floor(224 / 0.9)) and CenterCrop(224). Only the PIL stages are applied here; ToTensor and
Normalize (mean = std = 0.5) are done later on the GPU, so the cache stays uint8.
"""
import argparse
import glob
import io
import os
import tarfile
from multiprocessing import Pool

import numpy as np
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config
from torchvision import transforms

MODEL = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
_PIL_TF = None


def pil_transform():
  global _PIL_TF
  if _PIL_TF is None:
    cfg = resolve_data_config({}, model=timm.create_model(MODEL, pretrained=False))
    tf = create_transform(**cfg)
    # drop MaybeToTensor + Normalize, keep Resize + CenterCrop
    stages = [t for t in tf.transforms if isinstance(t, (transforms.Resize, transforms.CenterCrop))]
    assert len(stages) == 2, tf
    _PIL_TF = transforms.Compose(stages)
  return _PIL_TF


def load(buf: bytes) -> np.ndarray:
  img = Image.open(io.BytesIO(buf)).convert("RGB")
  out = np.asarray(pil_transform()(img), dtype=np.uint8)
  assert out.shape == (224, 224, 3), out.shape
  return out


def do_shard(path: str):
  imgs, labels, keys = [], [], []
  cur = {}
  with tarfile.open(path) as tf:
    for m in tf:
      if not m.isfile():
        continue
      key, ext = m.name.rsplit(".", 1)
      cur.setdefault(key, {})[ext] = tf.extractfile(m).read()
      d = cur[key]
      if "cls" in d and ("jpg" in d or "webp" in d or "png" in d):
        labels.append(int(d["cls"]))
        imgs.append(load(d.get("jpg") or d.get("webp") or d.get("png")))
        keys.append(key)
        del cur[key]
  return os.path.basename(path), keys, np.stack(imgs), np.array(labels, dtype=np.int16)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", default="/root/data/imagenet_val/test")
  ap.add_argument("--dst", default="/root/data/imagenet_val/val224_timm")
  ap.add_argument("--workers", type=int, default=8)
  a = ap.parse_args()
  print(pil_transform())
  shards = sorted(glob.glob(f"{a.src}/*.tar"), key=lambda p: int(os.path.basename(p)[:-4]))
  with Pool(a.workers) as p:
    res = p.map(do_shard, shards)
  x = np.concatenate([r[2] for r in res])
  y = np.concatenate([r[3] for r in res])
  np.save(f"{a.dst}_x.npy", x)
  np.save(f"{a.dst}_y.npy", y)
  print("saved", x.shape, y.shape, "classes", len(set(y.tolist())))
