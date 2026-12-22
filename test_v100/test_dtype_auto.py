"""Regression tests for the BF16 -> FP16 fallback in vllm.config.model.

``_get_and_verify_dtype`` used to import ``current_platform`` locally inside the
BF16 branch. That made the name a local variable for the whole function, so the
``dtype="auto"`` path (which uses the module-level ``current_platform`` first)
raised ``UnboundLocalError`` on every platform once upstream added that use.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.config import model as model_cfg
from vllm.platforms.cuda import CudaPlatform


def _bf16_config(model_type: str = "qwen3"):
    cfg = SimpleNamespace(dtype=torch.bfloat16, model_type=model_type)
    cfg.torch_dtype = torch.bfloat16
    cfg.get_text_config = lambda: cfg
    return cfg


def _resolve(dtype):
    return model_cfg._get_and_verify_dtype(
        "stub-model", _bf16_config(), dtype, is_pooling_model=False
    )


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "float16"])
def test_dtype_resolves_without_error(device, dtype):
    # On a CC < 8.0 CUDA device a BF16 model must end up as FP16, and the
    # default dtype="auto" must not raise UnboundLocalError.
    assert _resolve(dtype) == torch.float16


def test_bf16_is_kept_on_non_cuda_platforms(monkeypatch):
    # The fallback is scoped to CUDA devices with CC < 8.0 (the fork's target);
    # platforms without capability queries (e.g. CPU) keep upstream behaviour.
    fake = SimpleNamespace(
        is_cuda=lambda: False,
        is_cpu=lambda: False,
        has_device_capability=lambda *_a, **_k: False,
        supported_dtypes=[torch.bfloat16, torch.float16, torch.float32],
        get_device_name=lambda: "fake",
        get_device_capability=lambda *_a, **_k: None,
    )
    monkeypatch.setattr(model_cfg, "current_platform", fake)
    assert _resolve("bfloat16") == torch.bfloat16
    assert _resolve("auto") == torch.bfloat16


def test_cuda_platform_rejects_bf16_like_upstream(device):
    # The fallback lives in the config layer; the platform check keeps
    # upstream's ValueError instead of logging a misleading second warning.
    with pytest.raises(ValueError, match="Bfloat16 is only supported"):
        CudaPlatform.check_if_supports_dtype(torch.bfloat16)
