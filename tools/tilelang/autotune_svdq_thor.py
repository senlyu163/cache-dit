"""Refresh the Jetson Thor table shipped with cache-dit (maintainer tool).

A thin wrapper of ``cache_dit.kernels._tilelang.autotune`` (CLI ``cache-dit-svdq-autotune``) whose
``--out`` defaults to ``src/cache_dit/kernels/_tilelang/configs/thor_sm110.json`` instead of the
per-user table. Projects tuning their own shapes should use ``cache-dit-svdq-autotune`` directly.

Usage::

  PYTHONPATH=src python tools/tilelang/autotune_svdq_thor.py --shape 4096x3072x3072 \\
      --shape 4096x12288x3072 --rank 32
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> None:
  from cache_dit.kernels._tilelang import autotune
  from cache_dit.kernels._tilelang._tuning import SHIPPED_CONFIG_FILE

  if "--out" not in argv:
    argv = [*argv, "--out", str(SHIPPED_CONFIG_FILE)]
  autotune.main(argv)


if __name__ == "__main__":
  main(sys.argv[1:])
