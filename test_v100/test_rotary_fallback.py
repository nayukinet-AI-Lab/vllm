"""Regression tests for the ApplyRotaryEmb V100 fallback.

Guards against two problems found in review of the fork's rotary fallback:
the ``@CustomOp.register`` decorator must stay attached to the class (a helper
inserted between them made every ``get_rope`` call raise AttributeError), and
``forward_cuda`` must fall back to ``forward_native`` on sm_70 builds where
``vllm_flash_attn.layers.rotary`` is not built.
"""

from __future__ import annotations

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.custom_op import op_registry
from vllm.model_executor.layers.rotary_embedding import common, get_rope


def test_apply_rotary_emb_registered_as_class():
    cls = common.ApplyRotaryEmb
    assert op_registry["apply_rotary_emb"] is cls
    assert cls.name == "apply_rotary_emb"


def test_get_rope_instantiates():
    with set_current_vllm_config(VllmConfig()):
        rope = get_rope(64, max_position=2048, is_neox_style=True, dtype=torch.float16)
    assert isinstance(rope.apply_rotary_emb, common.ApplyRotaryEmb)


def test_fa_rotary_lookup_is_resolved_once():
    common._get_fa_apply_rotary_emb.cache_clear()
    first = common._get_fa_apply_rotary_emb()
    for _ in range(100):
        assert common._get_fa_apply_rotary_emb() is first
    info = common._get_fa_apply_rotary_emb.cache_info()
    assert info.misses == 1 and info.hits == 100


@pytest.mark.parametrize("is_neox_style", [True, False])
def test_forward_cuda_falls_back_to_native(device, is_neox_style):
    if common._get_fa_apply_rotary_emb() is not None:
        pytest.skip("vllm_flash_attn rotary is built; no fallback to exercise")
    with set_current_vllm_config(VllmConfig()):
        op = common.ApplyRotaryEmb(is_neox_style=is_neox_style)
    seq, heads, head_dim = 16, 4, 64
    x = torch.randn(1, seq, heads, head_dim, dtype=torch.float16, device=device)
    cos = torch.randn(seq, head_dim // 2, dtype=torch.float16, device=device)
    sin = torch.randn(seq, head_dim // 2, dtype=torch.float16, device=device)
    out = op.forward_cuda(x, cos, sin)
    ref = op.forward_native(x, cos, sin)
    torch.testing.assert_close(out, ref)
