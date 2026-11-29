"""Packed (multi-sequence) padding-free training for Qwen3.5.

Qwen3.5 mixes full-attention layers with Gated DeltaNet (GDN) linear-attention layers. In verl's padding-free path every sequence of a
micro-batch is concatenated into ONE row (input_ids (1, total_nnz)), so each layer must know where the sequences start:
  * full attention (flash_attention_2): honours `cu_seq_lens_q/k` + `max_length_q/k` kwargs (varlen kernel);
  * GDN delta rule: transformers 5.16's Qwen3_5GatedDeltaNet.forward pops `cu_seq_lens_q` and passes it as `cu_seqlens` to
    fla.ops.gated_delta_rule.chunk_gated_delta_rule, which resets the recurrent state per sequence;
  * GDN short causal convolution: transformers resolves `causal_conv1d_fn` to causal_conv1d.causal_conv1d_fn, whose boundary argument is
    `seq_idx`; transformers' kwarg filter drops `cu_seq_lens_q` for it, so the 4-tap window would read the previous sequence's last 3
    tokens. `install_packed_conv()` replaces the module-level `causal_conv1d_fn` with a wrapper that, when `cu_seq_lens_q` is present,
    builds `seq_idx` from it and calls causal_conv1d with a channel-last input (its seq_idx path requires that layout); without
    `cu_seq_lens_q` it calls the original function unchanged.
dp_actor passes the boundaries (from flash_attn's unpad_input) whenever Qwen3.5 padding removal is packed, the default (see
monkey_patch.check_qwen35_training_mode). Per-sequence log-probs and gradients match one-sequence-per-forward up to the
varlen-vs-dense flash-attention numerical difference.
"""

import torch

_installed = False


def seq_idx_from_cu_seqlens(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """(1, total) int32 sequence index per token from cumulative lengths [0, l1, l1+l2, ..., total]."""
    cu = cu_seqlens.to(torch.long)
    if cu.dim() != 1 or int(cu[0]) != 0 or int(cu[-1]) != total:
        raise ValueError(f"cu_seqlens must be 1-D, start at 0 and end at the packed length {total}; got {cu.tolist()[:4]}...{cu.tolist()[-2:]}")
    lens = cu[1:] - cu[:-1]
    if (lens <= 0).any():
        raise ValueError("cu_seqlens has an empty sequence")
    return torch.repeat_interleave(torch.arange(len(lens), device=cu.device, dtype=torch.int32), lens).unsqueeze(0)


def install_packed_conv():
    """Idempotent: make Qwen3.5's GDN causal convolution sequence-boundary aware for packed rows."""
    global _installed
    if _installed:
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    from causal_conv1d import causal_conv1d_fn as cc_fn

    original = q.causal_conv1d_fn

    def packed_causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        cu = kwargs.get("cu_seq_lens_q")
        if cu is None:
            return original(hidden_states, weight, bias=bias, activation=activation, **kwargs)
        batch, _, total = hidden_states.shape
        if batch != 1:
            raise ValueError(f"packed Qwen3.5 convolution expects the packed batch dimension 1, got {batch}")
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"causal_conv1d supports activation None/silu/swish, got {activation!r}")
        seq_idx = seq_idx_from_cu_seqlens(cu, total)
        x = hidden_states.to(weight.dtype).transpose(1, 2).contiguous().transpose(1, 2)  # channel-last (stride 1 on dim 1)
        return cc_fn(x, weight, bias, seq_idx=seq_idx, activation=activation).to(hidden_states.dtype)

    packed_causal_conv1d_fn.__wrapped_original__ = original
    q.causal_conv1d_fn = packed_causal_conv1d_fn
    _installed = True
    print("[qwen3_5_packing] GDN causal_conv1d_fn is sequence-boundary aware (seq_idx from cu_seq_lens_q).")


def packed_forward_kwargs(cu_seqlens: torch.Tensor, max_seqlen: int) -> dict:
    """Kwargs that make every Qwen3.5 layer respect the sequence boundaries of a packed row."""
    cu = cu_seqlens.to(torch.int32)
    return {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": int(max_seqlen), "max_length_k": int(max_seqlen)}
