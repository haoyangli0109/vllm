"""Experiment hook for every Python process of a run, spawned vLLM engine cores included (put this
directory first on PYTHONPATH). Not part of the code under test.
  MBS_A16=off   mbs_row_linear never takes the one-kernel path (two-kernel path for every M).
  MBS_A16=all   the linear op takes the one-kernel path on the side stream too (the v4 behavior).
  MBS_PG=<mb>   linear layers of `mxfp4_mbs_row` take macro blocks of mb k (pg_linear.py)."""
import importlib.abc
import importlib.util
import os
import sys

UTILS = "vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils"
ONLINE = "vllm.model_executor.layers.quantization.online.mxfp4_mbs"
_PATCHES = {
    "off": (UTILS, "_mbs_row_a16_config", lambda m: setattr(m, "_mbs_row_a16_config", lambda *a, **k: None)),
    "all": (ONLINE, "aux_stream", lambda m: setattr(m, "aux_stream", lambda: None)),
}


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self, target, what, patch):
        self.target, self.what, self.patch = target, what, patch

    def find_spec(self, name, path, target=None):
        if name != self.target:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            self.patch(module)
            print(f"[hook] {self.target}.{self.what} patched (pid {os.getpid()})", flush=True)

        spec.loader.exec_module = patched
        return spec


if os.environ.get("MBS_A16") in _PATCHES:
    sys.meta_path.insert(0, _PatchFinder(*_PATCHES[os.environ["MBS_A16"]]))
if os.environ.get("MBS_PG"):
    sys.meta_path.insert(0, _PatchFinder(
        ONLINE, f"Mxfp4MbsRowOnlineLinearMethod (macro blocks of {os.environ['MBS_PG']})",
        lambda m: __import__("pg_linear").install(m)))
