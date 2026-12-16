#!/usr/bin/env python3
"""
Zoe x PROMETHEUS: Gated Geometric Coupling Adapter
==================================================
Non-invasive bridge from the PROMETHEUS v0.4 idea (learnable geometric
coupling + voltage-gated ion channels) into Zoe's V37 Wilsonian RG-braid blocks.

Each token's `d_model` channels are split into `n_groups` "ionic cells" that
exchange information across a learned symmetric graph with voltage-style gates,
added as a zero-initialised residual to each V37 block. Supports clean runtime
toggling via `set_coupling_enabled(model, enabled)`.
"""
import os
import types

import torch
import torch.nn as nn


class GatedCouplingAdapter(nn.Module):
    """Learnable graph diffusion + gated channels over d_model channel groups."""

    def __init__(self, d_model, n_groups=16, n_substeps=2, dt=0.1):
        super().__init__()
        assert d_model % n_groups == 0, "d_model must be divisible by n_groups"
        self.d_model = d_model
        self.n_groups = n_groups
        self.dg = d_model // n_groups
        self.n_substeps = n_substeps
        self.dt = dt

        self.adj_logits = nn.Parameter(torch.randn(n_groups, n_groups) * 0.1)
        self.kernel = nn.Parameter(torch.eye(n_groups) * 0.5)

        self.log_D = nn.Parameter(torch.zeros(n_groups))
        self.gate_w = nn.Parameter(torch.randn(n_groups, 3) * 0.1)
        self.gate_b = nn.Parameter(torch.zeros(n_groups))

        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def adjacency(self):
        """Return symmetric row-stochastic coupling matrix over channel groups."""
        A = torch.softmax(self.adj_logits, dim=-1)
        A = 0.5 * (A + A.T)
        return A / A.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, x):
        B, L, D = x.shape
        orig_dtype = x.dtype
        p_dtype = self.out_proj.weight.dtype
        h = self.norm(x.to(p_dtype)).reshape(B, L, self.n_groups, self.dg)
        stat = h.mean(dim=-1)

        A = self.adjacency().to(p_dtype)
        neigh = torch.einsum("ij,bljd->blid", A, h)
        lap = neigh - h

        phi = torch.tanh(torch.einsum("ij,blj->bli", self.kernel.to(p_dtype), stat))
        feat = torch.stack([stat, phi, stat * phi], dim=-1)
        gate = torch.sigmoid(
            torch.einsum("blgk,gk->blg", feat, self.gate_w.to(p_dtype))
            + self.gate_b.to(p_dtype)
        )

        Dv = torch.exp(self.log_D).to(p_dtype).view(1, 1, self.n_groups, 1)
        delta = Dv * gate.unsqueeze(-1) * lap
        return self.out_proj(delta.reshape(B, L, D)).to(orig_dtype)


def attach_coupling_adapters(model, n_groups=16, n_substeps=2):
    """Attach a zero-init GatedCouplingAdapter to every V37 block in place."""
    ref = next(model.parameters())
    for block in model.layers:
        if getattr(block, "_coupling_patched", False):
            continue
        block.coupling = GatedCouplingAdapter(
            model.d_model, n_groups=n_groups, n_substeps=n_substeps
        ).to(ref.device, ref.dtype)
        block._coupling_enabled = True
        orig_forward = block.forward

        def new_forward(self, x, _orig=orig_forward):
            x = _orig(x)
            if getattr(self, "_coupling_enabled", True):
                return x + self.coupling(x)
            return x

        block.forward = types.MethodType(new_forward, block)
        if hasattr(block, "forward_cached"):
            orig_fc = block.forward_cached

            def new_forward_cached(self, x, layer_idx, kv_cache, start_pos, _orig=orig_fc):
                x = _orig(x, layer_idx, kv_cache, start_pos)
                if getattr(self, "_coupling_enabled", True):
                    return x + self.coupling(x)
                return x

            block.forward_cached = types.MethodType(new_forward_cached, block)
        block._coupling_patched = True
    return model


def set_coupling_enabled(model, enabled: bool) -> int:
    """Enable or disable attached coupling adapters at runtime and return block count."""
    count = 0
    for block in getattr(model, "layers", []):
        if getattr(block, "_coupling_patched", False):
            block._coupling_enabled = bool(enabled)
            count += 1
    return count


def load_coupling_adapter(model, adapter_path: str, enabled: bool = True) -> dict:
    """Attach GatedCouplingAdapter layers, load weights from disk, and verify keys."""
    ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    d_model = int(cfg.get("d_model", model.d_model))
    n_layers = int(cfg.get("n_layers", len(model.layers)))
    n_groups = int(cfg.get("n_groups", 16))
    if d_model != model.d_model or n_layers != len(model.layers):
        raise ValueError(
            f"Adapter shape mismatch: checkpoint=(d={d_model}, L={n_layers}) "
            f"vs model=(d={model.d_model}, L={len(model.layers)})"
        )

    attach_coupling_adapters(model, n_groups=n_groups)
    ref = next(model.parameters())
    sd = {
        k: v.to(device=ref.device, dtype=ref.dtype)
        for k, v in (ck.get("gated_coupling_state_dict") or {}).items()
    }
    if not sd:
        raise ValueError(f"Empty gated_coupling_state_dict in {adapter_path}")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing_c = [k for k in missing if ".coupling." in k]
    unexpected_c = [k for k in unexpected if ".coupling." in k]
    if missing_c or unexpected_c:
        raise RuntimeError(
            f"Coupling key mismatch: missing={missing_c[:6]}, unexpected={unexpected_c[:6]}"
        )

    set_coupling_enabled(model, enabled)
    return {
        "path": os.path.abspath(adapter_path),
        "step": ck.get("step"),
        "n_groups": n_groups,
        "params": sum(v.numel() for v in sd.values()),
        "enabled": bool(enabled),
    }
