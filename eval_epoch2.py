# ==============================================================================
# v14 FRESH-START EVALUATION: Dory 2.0 base vs trained fresh-start v14
#
# Loads the exact fresh-start v14 adapter architecture/dimensions from config.json.
# Evaluates both models on the SAME deterministic benchmark samples:
#   * MMLU, ARC-Challenge, HellaSwag, WinoGrande (letter-scored MCQ)
#   * optional rotated-option voting for each MCQ question
#   * GSM8K greedy chain-of-thought generation
#
# Supports Kaggle GPU T4 x2 (one full model per GPU) and single-GPU fallback.
# Uses CPU-first FP16 shard loading, matching the fresh-start trainer to avoid
# an in-place CUDA model.half() allocation spike.
# Writes a JSON report with per-question flags/predictions and a TXT summary.
# This evaluator does not train or modify the checkpoint.
# The report is rewritten after every benchmark, so a timed-out session keeps
# the finished ones.
# ===============================================================================

# ===================== QUICK CONFIGURATION (EDIT HERE) ========================
SAVE_DIR = "/kaggle/working/stitched_bridge_v14_epoch2"   # found under INPUT_ROOT if absent
BRIDGE_FILE = "bridge_epoch2.pt"   # epoch 2, whether or not it was promoted
INPUT_ROOT = "/kaggle/input"
REPORT_DIR = "/kaggle/working/v14_eval_epoch2"   # inputs are read-only
EVAL_LOOPS = None            # None = training loop count; otherwise 1..training count

QUICK_TEST = False           # True evaluates 12 examples per benchmark
MMLU_N, ARC_N, HELLASWAG_N, WINOGRANDE_N = 1000, 1172, 1000, 1267  # 0 = skip
GSM8K_N = 200                # 0 = skip
MCQ_VOTING = True            # average scores over rotated option orders (~4x MCQ cost)
BRIDGES_ON_MATH = True       # False evaluates GSM8K with base only

BATCH_SIZE, GEN_BATCH_SIZE = 2, 2
GDP_CHUNK = 4
SEED = 42
SAVE_REPORT = True
# ===============================================================================

def locate_save_dir():
    """SAVE_DIR if it holds the checkpoint, else the added input that does."""
    wanted = "config.json" if BRIDGE_FILE == "AUTO" else BRIDGE_FILE
    if os.path.isfile(os.path.join(SAVE_DIR, wanted)):
        return SAVE_DIR
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", wanted), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{wanted} is not in {SAVE_DIR} or under {INPUT_ROOT}. "
                                "Add the epoch-2 notebook output with 'Add Input'.")
    return os.path.dirname(hits[0])


if QUICK_TEST:
    MMLU_N = ARC_N = HELLASWAG_N = WINOGRANDE_N = GSM8K_N = 12

# Set by config.json before model loading.
MODEL_NAME = COMPUTE_DTYPE = NUM_LOOPS = None
MAX_MCQ_LEN = 384
GSM8K_INSTRUCTION = None
GEN_MAX_NEW_TOKENS = None

import datetime
import gc
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import time

# less fragmentation on a nearly full T4 (must be set before torch starts)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, PreTrainedConfig, PreTrainedTokenizerFast

tokenizer = None
PAD_ID = IM_END_ID = None
STOP_IDS = set()
LETTER_IDS = None
LETTERS = "ABCDEFGHIJ"
GSM8K_INSTRUCTION = ("Solve step by step, then write the final answer on the "
                     "last line as: #### <number>")
MCQ_INSTRUCTIONS = {
    "arc": "Answer with the single letter of the correct option.",
    "hellaswag": "Answer with the single letter of the most plausible ending.",
    "winogrande": "Answer with the single letter of the correct option.",
    "mmlu": "Answer with the single letter of the correct option.",
}


# --------------------------------- DATA LOADING -------------------------------
def load_hf_dataset(path, config, split):
    """Robust HuggingFace dataset loader (config name fallbacks included)."""
    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"[DATA][WARN] HuggingFace 'datasets' is unavailable ({e}); "
              f"install it or enable Internet. MCQ domains will be skipped.")
        return None
    candidates = [config]
    if config:
        if "_" in config:
            candidates.append(config.replace("_", "-"))
        if "-" in config:
            candidates.append(config.replace("-", "_"))
    last_err = None
    for cfg in candidates:
        try:
            ds = load_dataset(path, cfg, split=split)
            print(f"[DATA] {path} ({cfg}/{split}): {len(ds)} rows")
            return ds
        except Exception as e:
            last_err = e
    print(f"[DATA][WARN] failed to load {path} ({config}/{split}): {last_err}")
    return None


def _sample_rows(ds, n, seed):
    if ds is None or len(ds) == 0:
        return []
    n = min(int(n), len(ds))
    return list(ds.shuffle(seed=seed).select(range(n)))


def _mcq_user_text(question, choices, instruction):
    lines = [str(question).strip(), ""]
    for i, c in enumerate(choices):
        lines.append(f"{LETTERS[i]}. {str(c).strip()}")
    lines += ["", instruction.strip(), "Answer:"]
    return "\n".join(lines)


# ==============================================================================
# DORY 2.0 (looped GDP-hybrid LM) - compact inference/bridge-training version
# Architecture follows NVIDIA NeMo AutoModel's Dory2 implementation
# (Copyright (c) 2026 NVIDIA CORPORATION, Apache License 2.0). Changed here:
# rewritten compactly, GDP recurrence computed chunk-wise in plain PyTorch (no
# Triton kernels), BF16 weights cast per operation, in-loop bridges added.
# ==============================================================================
def _linear(x, weight, bias=None, scale=1.0):
    """BF16 (or FP32) weights, FP32 in and out; FP16 tensor cores if asked."""
    if COMPUTE_DTYPE == "float16":
        y = F.linear((x / scale).half(), weight.half()).float() * scale
    else:
        y = F.linear(x.float(), weight.float())
    return y if bias is None else y + bias.float()


class Linear(nn.Linear):
    def __init__(self, i, o, bias=False, scale=1.0):
        super().__init__(i, o, bias=bias)
        self.scale = scale

    def forward(self, x):
        return _linear(x, self.weight, self.bias, self.scale)


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = Linear(c["hidden_size"], c["intermediate_size"])
        # relu^2 outputs can exceed the FP16 range: scale them down for the multiply
        self.down_proj = Linear(c["intermediate_size"], c["hidden_size"], scale=64.0)

    def forward(self, x, mask, cache, slot, gain=None):
        h = F.relu(self.up_proj(x)).square()
        if gain is not None:
            h = h * (1.0 + gain)                 # per-neuron bridge
        return self.down_proj(h)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, n, kv, d = (c["hidden_size"], c["num_attention_heads"],
                       c["num_key_value_heads"], c["head_dim"])
        self.d = d
        self.q_proj, self.k_proj, self.v_proj = Linear(h, n * d), Linear(h, kv * d), Linear(h, kv * d)
        self.o_proj = Linear(n * d, h)

    def forward(self, x, mask, cache, slot):
        B, T, _ = x.shape
        q, k, v = (p(x).view(B, T, -1, self.d).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        if COMPUTE_DTYPE == "float16":
            q, k, v = q.half(), k.half(), v.half()
        past = 0
        if cache is not None:
            if slot in cache.kv:
                pk, pv = cache.kv[slot]
                past = pk.shape[2]
                k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
            cache.kv[slot] = (k, v)
        total = past + T
        allowed = torch.ones(T, total, dtype=torch.bool, device=x.device).tril(past)
        allowed = allowed[None, None] & mask[:, None, None, :]            # hide padding
        # a padding query sees itself, so that no row is fully masked (NaN)
        own = torch.zeros(T, total, dtype=torch.bool, device=x.device)
        own[torch.arange(T), torch.arange(T) + past] = True
        allowed = allowed | (own[None, None] & ~mask[:, None, past:, None])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                             scale=self.d ** -0.5, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1).float())


def _l2(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gated_delta(q, k, v, log_decay, beta, state, chunk):
    """Gated delta rule with m writes per token, solved a chunk of tokens at a time.

    q [B,T,H,K]  k [B,T,m,H,K]  v [B,T,m,Hv,V]  log_decay [B,T,Hv]  beta [B,T,m,Hv]
    state [B,Hv,K,V].  H key heads are shared by Hv/H value heads each.
    Every write is S_i = d_i S_(i-1) + k_i u_i^T.  The u_i of a chunk satisfy a
    unit lower-triangular linear system, so no token-by-token loop is needed.
    """
    B, T, m, H, K = k.shape
    Hv = v.shape[3]
    g = Hv // H
    q = _l2(q) * K ** -0.5
    k = _l2(k)
    outputs = []
    for s in range(0, T, chunk):
        C = min(chunk, T - s)
        n = C * m
        kc = k[:, s:s + C].reshape(B, n, H, K).transpose(1, 2)            # [B,H,n,K]
        vc = v[:, s:s + C].reshape(B, n, Hv, -1).transpose(1, 2)          # [B,Hv,n,V]
        bc = beta[:, s:s + C].reshape(B, n, Hv).transpose(1, 2)           # [B,Hv,n]
        steps = torch.zeros(B, C, m, Hv, device=q.device)
        steps[:, :, 0] = log_decay[:, s:s + C]                            # decay on 1st write
        c = steps.reshape(B, n, Hv).cumsum(1).transpose(1, 2)             # [B,Hv,n]
        decay = torch.exp((c[..., :, None] - c[..., None, :]).clamp(max=0))
        d0 = c.exp()
        gram = (kc @ kc.transpose(-1, -2)).repeat_interleave(g, 1)
        low = torch.tril(bc[..., None] * decay * gram, diagonal=-1)
        kv_heads = kc.repeat_interleave(g, 1)                             # [B,Hv,n,K]
        rhs = bc[..., None] * (vc - d0[..., None] * (kv_heads @ state))
        u = torch.linalg.solve_triangular(low, rhs, upper=False, unitriangular=True)

        last = torch.arange(m - 1, n, m, device=q.device)                 # last write of a token
        qh = q[:, s:s + C].transpose(1, 2).repeat_interleave(g, 1)        # [B,Hv,C,K]
        reach = torch.arange(n, device=q.device)[None, :] <= last[:, None]
        weights = (qh @ kv_heads.transpose(-1, -2)) * decay[:, :, last, :] * reach
        outputs.append(d0[:, :, last, None] * (qh @ state) + weights @ u)

        end = c[..., -1:]                                                 # [B,Hv,1]
        state = (state * end.exp()[..., None]
                 + kv_heads.transpose(-1, -2) @ (u * (end - c).exp()[..., None]))
    return torch.cat(outputs, dim=2).transpose(1, 2), state               # [B,T,Hv,V]


class GDP(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        self.m = m = c["linear_num_householder"]
        self.Hv, self.V = c["linear_num_value_heads"], c["linear_value_head_dim"]
        self.H, self.K = c["linear_num_key_heads"], c["linear_key_head_dim"]
        vd, kd = self.Hv * self.V, self.H * self.K
        self.value_dim, self.group, self.eps = vd, vd // self.H, c["rms_norm_eps"]
        self.z_proj, self.v_proj = Linear(h, vd), Linear(h, m * vd)
        self.k_proj, self.q_proj = Linear(h, m * kd), Linear(h, kd)
        self.b_proj, self.a_proj = Linear(h, m * self.Hv), Linear(h, self.Hv)
        dim = m * vd + (m + 1) * kd
        self.width = c["linear_conv_kernel_dim"]
        self.blocks = (m * vd, m * kd, kd)
        self.conv1d = nn.Conv1d(dim, dim, self.width, groups=dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.Hv))
        self.A_log = nn.Parameter(torch.zeros(self.Hv))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(vd))
        self.out_proj = Linear(vd, h)

    def forward(self, x, mask, cache, slot):
        B, T, _ = x.shape
        live = mask[:, -T:, None].float()                                 # padding writes nothing
        gate = self.z_proj(x)
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1) * live
        history = None
        if cache is not None:
            history = cache.conv.get(slot)
        if history is None:
            history = mixed.new_zeros(B, self.width - 1, mixed.shape[-1])
        full = torch.cat([history, mixed], 1)
        if cache is not None:
            cache.conv[slot] = full[:, -(self.width - 1):]
        conv = F.silu(F.conv1d(full.transpose(1, 2), self.conv1d.weight.float(),
                               groups=mixed.shape[-1])).transpose(1, 2)
        value, key, query = conv.split(self.blocks, -1)
        log_decay = (-self.A_log.float().exp()
                     * F.softplus(self.a_proj(x) + self.dt_bias.float())) * live
        beta = torch.sigmoid(self.b_proj(x)) * live
        state = cache.state.get(slot) if cache is not None else None
        if state is None:
            state = x.new_zeros(B, self.Hv, self.K, self.V)
        out, state = gated_delta(
            query.reshape(B, T, self.H, self.K),
            key.reshape(B, T, self.m, self.H, self.K) * live[..., None, None],
            value.reshape(B, T, self.m, self.Hv, self.V),
            log_decay, beta.reshape(B, T, self.m, self.Hv), state, GDP_CHUNK)
        if cache is not None:
            cache.state[slot] = state
        out = out.reshape(B, T, self.value_dim) * F.silu(gate)
        out = out.reshape(B, T, -1, self.group)
        out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + self.eps)
        return self.out_proj(out.reshape(B, T, -1) * self.norm.weight.float())


class Conditioning(nn.Module):
    """Loop-dependent scale/shift, low-rank adapter and output gate of a layer."""

    def __init__(self, c):
        super().__init__()
        h, cd, r = c["hidden_size"], c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
        self.gamma_head, self.beta_head = Linear(cd, h, True), Linear(cd, h, True)
        self.gate_head, self.adapter_gate = Linear(cd, h, True), Linear(cd, r, True)
        self.down_proj, self.up_proj = Linear(h, r), Linear(r, h)

    def modulate(self, x, cond):
        x = (1 + self.gamma_head(cond)) * x + self.beta_head(cond)
        x = x + self.up_proj(self.adapter_gate(cond) * self.down_proj(x))
        return x, 1 + self.gate_head(cond)


class Layer(nn.Module):
    def __init__(self, c, idx):
        super().__init__()
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        kind = c["layer_types"][idx]
        self.mixer = {"linear_attention": GDP, "full_attention": Attention, "mlp": MLP}[kind](c)
        self.loop_conditioning = Conditioning(c) if idx >= c["n_input_layers"] else None

    def forward(self, x, mask, cond, cache, slot, neuron_gain=None, adapter=None):
        h = self.norm(x)
        gate = None
        if self.loop_conditioning is not None:
            h, gate = self.loop_conditioning.modulate(h, cond)
        extra = () if neuron_gain is None else (neuron_gain,)
        seen = h
        h = self.mixer(h, mask, cache, slot, *extra)
        if adapter is not None:                  # low-rank path beside the layer
            down, up = adapter
            h = h + (seen.float() @ down) @ up
        return x + (h if gate is None else h * gate)


class Conditioner(nn.Module):
    def __init__(self, c):
        super().__init__()
        cd = self.cd = c["loop_conditioning_hidden_size"]
        self.mlp = nn.Sequential(Linear(2 * cd, cd, True), nn.SiLU(), Linear(cd, cd, True))

    def forward(self, progress, budget):
        def embed(value):
            half = self.cd // 2
            f = torch.exp(-math.log(100.0) * torch.arange(half, device=value.device) / half)
            a = value[:, None] * f * 100.0
            return torch.cat([a.cos(), a.sin()], -1)
        return self.mlp(torch.cat([embed(progress), embed(budget)], -1))


class LoopSeam(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, cd = c["hidden_size"], c["loop_conditioning_hidden_size"]
        self.entry_norm = RMSNorm(h, c["rms_norm_eps"])
        self.entry_gamma, self.entry_beta = Linear(cd, h, True), Linear(cd, h, True)
        self.exit_gate = Linear(cd, h, True)
        self.input_mix = Linear(cd, h, True) if c.get("loop_input_mixing", True) else None

    def entry(self, loop_input, input_h, cond):
        out = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        return out if self.input_mix is None else out + self.input_mix(cond) * input_h


class StateUpdate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = Linear(c["hidden_size"], c["hidden_size"], True)
        self.base_alpha_raw = nn.Parameter(torch.zeros(c["hidden_size"]))

    def forward(self, state, new, loop_input):
        step = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw.float())
        return state + step * (new - state)


class Cache:
    def __init__(self):
        self.kv, self.conv, self.state = {}, {}, {}
        self.mask = None


class Dory2Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Layer(c, i) for i in range(c["num_hidden_layers"])])
        self.norm_f = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.loop_conditioner = Conditioner(c)
        self.loop_seam = LoopSeam(c)
        self.state_update = StateUpdate(c)


class Dory2(nn.Module):
    """Input block once -> recurrent block `loops` times -> output block once."""

    def __init__(self, c):
        super().__init__()
        self.model = Dory2Backbone(c)
        self.lm_head = Linear(c["hidden_size"], c["vocab_size"])
        self.c = c
        self.bridge = None                       # SelfBridges, or None = base model

    def _layer(self, i, x, mask, cond, cache, loop):
        gain = adapter = None
        if self.bridge is not None:
            x = self.bridge(i, x, loop)          # runs again on every loop
            gain = self.bridge.neuron_gain(i, loop)
            adapter = self.bridge.adapter(i, loop)
        layer, slot = self.model.layers[i], (i, loop)
        if cache is None and torch.is_grad_enabled() and (x.requires_grad or gain is not None
                                                     or adapter is not None):
            return checkpoint(layer, x, mask, cond, None, slot, gain, adapter,
                              use_reentrant=False)
        return layer(x, mask, cond, cache, slot, gain, adapter)

    def forward(self, ids, mask=None, cache=None, loops=None):
        """ids [B,T]; mask [B, past+T] (1 = real token). Returns final hidden [B,T,d]."""
        c, core = self.c, self.model
        loops = loops or c["n_recurrent_loops"]
        B, T = ids.shape
        if mask is None:
            mask = torch.ones(B, T, dtype=torch.long, device=ids.device)
        mask = mask.bool()
        if cache is not None:
            cache.mask = mask if cache.mask is None else torch.cat([cache.mask, mask[:, -T:]], 1)
            mask = cache.mask
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        progress = torch.tensor([(t + 1) / loops for t in range(loops)] + [1.0], device=ids.device)
        budget = torch.full_like(progress, min(loops, c["loop_conditioning_max_loops"])
                                 / c["loop_conditioning_max_loops"])
        conds = core.loop_conditioner(progress, budget)

        h = core.embed_tokens(ids).float()
        for i in range(n_in):
            h = self._layer(i, h, mask, None, cache, 0)
        input_h = state = h
        for t in range(loops):
            loop_input = state + input_h
            x = loop_input if t == 0 else core.loop_seam.entry(loop_input, input_h, conds[t])
            for i in range(n_in, n_in + n_rec):
                x = self._layer(i, x, mask, conds[t], cache, t)
            new = core.state_update(state, x, loop_input)
            gate = (1.0 if t == 0 else 0.0) + core.loop_seam.exit_gate(conds[t])
            state = state + gate * (new - state)
        x = state
        for i in range(n_in + n_rec, c["num_hidden_layers"]):
            x = self._layer(i, x, mask, conds[loops], cache, 0)
        x = core.norm_f(x)
        # Optional zero-initialized adapter; compatible with existing lm_head code.
        if self.bridge is not None:
            x = self.bridge.final(x)
        return x


def load_dory(path, device):
    """CPU-first FP16 shard loading; never converts a resident CUDA model in-place."""
    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    with torch.device("meta"):
        model = Dory2(c)

    shard_files = sorted(
        os.path.join(path, name) for name in os.listdir(path)
        if name.endswith(".safetensors")
    )
    if not shard_files:
        raise FileNotFoundError(f"No safetensors checkpoint shards found in {path}")

    expected = set(model.state_dict().keys())
    loaded = set()
    target_dtype = torch.float16 if COMPUTE_DTYPE == "float16" else torch.float32

    for shard_index, shard_path in enumerate(shard_files, 1):
        shard_state = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=target_dtype)
                shard_state[key] = tensor
                loaded.add(key)
        missing, unexpected = model.load_state_dict(
            shard_state, strict=False, assign=True
        )
        if unexpected:
            raise RuntimeError(
                f"Unexpected model keys in {shard_path}: {unexpected[:8]}"
            )
        del shard_state, missing
        gc.collect()
        print(f"      CPU checkpoint shard {shard_index}/{len(shard_files)} loaded", flush=True)

    missing_keys = sorted(expected - loaded)
    unexpected_keys = sorted(loaded - expected)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Checkpoint key mismatch. Missing={missing_keys[:12]}, "
            f"unexpected={unexpected_keys[:12]}"
        )
    if any(t.is_meta for t in model.state_dict().values()):
        raise RuntimeError("Some model tensors are still uninitialized meta tensors")

    model.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(device)
        print(f"      VRAM before model transfer: {free / 2**30:.2f} GiB free / "
              f"{total / 2**30:.2f} GiB total", flush=True)
        if free < 9.0 * 2**30:
            raise RuntimeError(
                f"Only {free / 2**30:.2f} GiB free before evaluation model load. "
                "Restart the Kaggle session or release other GPU processes first."
            )
    print("      transferring one CPU FP16 model copy to GPU ...", flush=True)
    model = model.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        print(f"      VRAM after model load: {free / 2**30:.2f} GiB free / "
              f"{total / 2**30:.2f} GiB total", flush=True)
    return model.eval()


# ----------------------------------- BRIDGES ----------------------------------
class SelfBridge(nn.Module):
    """Zero-output residual MLP, with an independent scale for each loop."""

    def __init__(self, d, hidden, gate_hidden, max_loops):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.gate = nn.Sequential(nn.Linear(d, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        self.loop_scale = nn.Parameter(torch.ones(max_loops))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, loop):
        x = self.norm(h)
        rel = torch.sigmoid(self.gate(x)) * self.fc2(F.gelu(self.fc1(x)))
        rms = h.float().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        return h + self.loop_scale[loop] * rel * rms


class LoopBridge(SelfBridge):
    """Reads the same layer's previous-loop representation as an extra signal."""

    def __init__(self, d, hidden, gate_hidden, max_loops):
        super().__init__(d, hidden, gate_hidden, max_loops)
        self.norm_prev, self.fc_prev = nn.LayerNorm(d), nn.Linear(d, hidden)

    def forward(self, h, prev, loop):
        x = self.norm(h)
        mixed = F.gelu(self.fc1(x) + self.fc_prev(self.norm_prev(prev)))
        rel = torch.sigmoid(self.gate(x)) * self.fc2(mixed)
        rms = h.float().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        return h + self.loop_scale[loop] * rel * rms


class ExpertAdapter(nn.Module):
    """Per-layer gated SwiGLU residual adapter, called on every recurrent pass."""

    def __init__(self, d, hidden, max_loops):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.value_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=True)
        self.router = nn.Linear(d, 1, bias=True)
        self.loop_scale = nn.Parameter(torch.full((max_loops,), 0.25))
        # The expert is exactly inactive at initialization.
        nn.init.zeros_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)

    def forward(self, h, loop):
        x = self.norm(h)
        z = F.silu(self.gate_proj(x)) * self.value_proj(x)
        delta = self.down_proj(z)
        route = torch.sigmoid(self.router(x))
        rms = h.float().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        return h + self.loop_scale[loop] * route * delta * rms


class HeadAdapter(nn.Module):
    """Low-rank final hidden-state adapter before the original, frozen LM head."""

    def __init__(self, d, rank):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.25))
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        delta = self.up(F.gelu(self.down(self.norm(h))))
        rms = h.float().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        return h + self.scale * delta * rms


class Bridges(nn.Module):
    """Composable v14 modules. Every additive output path starts at exactly zero."""

    def __init__(self, c, variant, positions, hidden, gate_hidden, rank=16,
                 expert_hidden=48, head_rank=32):
        super().__init__()
        parts = variant.split("+")
        allowed = {"self", "loop", "neurons", "output", "lora", "expert", "head"}
        assert set(parts) <= allowed, f"Unknown bridge parts: {set(parts) - allowed}"
        assert not ("self" in parts and "output" in parts), "self and output cannot be combined"
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        loops, d = c["n_recurrent_loops"], c["hidden_size"]
        n_out = c["num_hidden_layers"] - n_in - n_rec

        def at(first, n):
            found = [first + min(int(p * n), n - 1) for p in positions]
            assert len(set(found)) == len(found), found
            return found

        in_loop = at(n_in, n_rec)
        self_at = in_loop if "self" in parts else at(n_in + n_rec, n_out) if "output" in parts else []
        self.blocks = nn.ModuleDict({str(i): SelfBridge(d, hidden, gate_hidden, loops)
                                     for i in self_at})
        self.loop = nn.ModuleDict({str(i): LoopBridge(d, hidden, gate_hidden, loops)
                                   for i in (in_loop if "loop" in parts else [])})
        self.expert = nn.ModuleDict({str(i): ExpertAdapter(d, expert_hidden, loops)
                                     for i in (range(n_in, n_in + n_rec) if "expert" in parts else [])})
        self.gain = nn.ParameterDict({
            str(i): nn.Parameter(torch.zeros(loops, c["intermediate_size"]))
            for i in range(n_in, n_in + n_rec)
            if "neurons" in parts and c["layer_types"][i] == "mlp"})
        adapted = [str(i) for i in range(n_in, n_in + n_rec)] if "lora" in parts else []
        self.lora_down = nn.ParameterDict({k: nn.Parameter(torch.randn(d, rank) / d ** 0.5)
                                            for k in adapted})
        self.lora_up = nn.ParameterDict({k: nn.Parameter(torch.zeros(rank, d)) for k in adapted})
        self.lora_scale = nn.ParameterDict({k: nn.Parameter(torch.ones(loops, rank))
                                             for k in adapted})
        self.head_adapter = HeadAdapter(d, head_rank) if "head" in parts else None
        self.layers_at = sorted({int(k) for k in list(self.blocks) + list(self.loop) + list(self.expert)})
        self.seen, self.calls = {}, 0

    def forward(self, i, h, loop):
        key = str(i)
        if key in self.loop:
            prev = self.seen.get(key) if loop else None
            self.seen[key] = h
            if prev is not None:
                h = self.loop[key](h, prev, loop)
                self.calls += 1
        if key in self.blocks:
            h = self.blocks[key](h, loop)
            self.calls += 1
        if key in self.expert:
            h = self.expert[key](h, loop)
            self.calls += 1
        return h

    def final(self, h):
        return self.head_adapter(h) if self.head_adapter is not None else h

    def adapter(self, i, loop):
        k = str(i)
        if k not in self.lora_down:
            return None
        return self.lora_down[k], self.lora_up[k] * self.lora_scale[k][loop][:, None]

    def neuron_gain(self, i, loop):
        return self.gain[str(i)][loop] if str(i) in self.gain else None


def is_output_weight(name):
    """Weights whose zero value guarantees that their additive path is inactive."""
    return (".fc2." in name
            or name.startswith(("gain.", "lora_up."))
            or (name.startswith("expert.") and ".down_proj." in name)
            or name.startswith("head_adapter.up."))


# --------------------------------- GENERATION ---------------------------------
@torch.no_grad()
def generate(model, prompts, max_new_tokens, device):
    """Greedy, left-padded batch of token-id lists; KV/GDP state kept per loop."""
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        mask[i, width - len(p):] = 1
    cache, outs = Cache(), [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(max_new_tokens):
        hidden = model(ids, mask, cache, loops=NUM_LOOPS)
        nxt = model.lm_head(hidden[:, -1]).argmax(-1)
        for i, t in enumerate(nxt.tolist()):
            done[i] = done[i] or t in STOP_IDS
            if not done[i]:
                outs[i].append(t)
        if all(done):
            break
        ids = nxt[:, None]
        mask = torch.ones_like(ids)
    return outs


# ------------------------------- SHARED HELPERS -------------------------------
def load_tokenizer(path):
    """Load tokenizer without triggering AutoConfig on custom `dory2` configs."""
    global tokenizer, PAD_ID, STOP_IDS, IM_END_ID
    dummy_cfg = PreTrainedConfig()
    tokenizer = None
    for loader in (
        lambda: AutoTokenizer.from_pretrained(path, config=dummy_cfg, trust_remote_code=True),
        lambda: PreTrainedTokenizerFast.from_pretrained(path),
        lambda: PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json")),
    ):
        try:
            tok = loader()
            if tok is not None:
                tokenizer = tok
                break
        except Exception:
            continue

    if tokenizer is None:
        raise RuntimeError(f"Failed to load tokenizer from {path}")

    if getattr(tokenizer, "chat_template", None) is None:
        for tpl_name in ("chat_template.jinja", "tokenizer_config.json"):
            tpl_path = os.path.join(path, tpl_name)
            if os.path.exists(tpl_path):
                if tpl_name.endswith(".jinja"):
                    with open(tpl_path, encoding="utf-8") as f:
                        tokenizer.chat_template = f.read()
                    break
                with open(tpl_path, encoding="utf-8") as f:
                    cfg_data = json.load(f)
                if cfg_data.get("chat_template"):
                    tokenizer.chat_template = cfg_data["chat_template"]
                    break

    vocab = tokenizer.get_vocab()
    IM_END_ID = vocab.get("<|im_end|>", tokenizer.eos_token_id)
    PAD_ID = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else IM_END_ID
    STOP_IDS = {s for s in (2, 11, IM_END_ID, tokenizer.eos_token_id) if s is not None}


def fetch_model():
    if os.path.isdir(MODEL_NAME):
        return MODEL_NAME
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_NAME, allow_patterns=["*.json", "*.safetensors", "*.jinja"])


def prompt_ids(user_text):
    msgs = [{"role": "user", "content": user_text.strip()}]
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False).input_ids


def truncate_ids(ids, max_len, head=32):
    if len(ids) <= max_len:
        return ids
    return ids[:head] + ids[-(max_len - head):]


def build_letter_token_ids():
    ids = {}
    for L in LETTERS:
        variants = []
        for s in (" " + L, L):
            toks = tokenizer(s, add_special_tokens=False).input_ids
            if len(toks) == 1 and toks[0] not in variants:
                variants.append(toks[0])
        ids[L] = variants or [tokenizer(L, add_special_tokens=False).input_ids[0]]
    return ids


def letter_scores(logp, n_choices):
    return torch.stack([torch.logsumexp(logp[torch.tensor(LETTER_IDS[L], device=logp.device)], 0)
                        for L in LETTERS[:n_choices]])


def pad_right(seqs, device):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


def extract_number(text):
    s = str(text)
    after = "####" in s
    found = re.findall(r"-?\d+(?:\.\d+)?", s.split("####")[-1].replace(",", "").replace("$", ""))
    if not found:
        return None
    return float(found[0] if after else found[-1])


def is_correct(text, gold):
    pred = extract_number(text)
    return pred is not None and abs(pred - float(gold)) < 1e-6


def solve(model, questions, device, tag=""):
    """Greedy GSM8K solutions; returns (text, finished) per question."""
    out = []
    for start in range(0, len(questions), GEN_BATCH_SIZE):
        chunk = questions[start:start + GEN_BATCH_SIZE]
        t0 = time.time()
        toks = generate(model, [prompt_ids(q + "\n" + GSM8K_INSTRUCTION) for q in chunk],
                        GEN_MAX_NEW_TOKENS, device)
        out += [(tokenizer.decode(t, skip_special_tokens=True).strip(),
                 len(t) < GEN_MAX_NEW_TOKENS) for t in toks]
        if tag:
            print(f"      {tag} {len(out)}/{len(questions)} | last batch {time.time() - t0:.0f}s", flush=True)
    return out


# ---------------------------------- TWO GPUS ----------------------------------
def rank_world():
    return int(os.environ.get("V14_RANK", 0)), int(os.environ.get("V14_WORLD", 1))


def gather(obj):
    """All ranks exchange a list; returns the pieces in rank order."""
    _, world = rank_world()
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def shard_map(items, fn):
    """Each GPU handles every world-th item; everyone gets all results in order."""
    rank, world = rank_world()
    parts = gather(fn(items[rank::world]))
    out = [None] * len(items)
    for r, part in enumerate(parts):
        out[r::world] = part
    return out


def launch(main_fn):
    """One process per GPU; if pasted in a notebook cell, writes a temp script and spawns both."""
    if "V14_RANK" in os.environ:
        rank, world = rank_world()
        if world > 1:
            dist.init_process_group("gloo", rank=rank, world_size=world,
                                    timeout=datetime.timedelta(hours=6))
        if rank:
            sys.stdout = open(os.devnull, "w")
        main_fn()
        if world > 1:
            dist.destroy_process_group()
        return

    n = torch.cuda.device_count()
    if n < 2:
        main_fn()
        return

    script_path = None
    cleanup = False
    if "__file__" in globals() and os.path.exists(os.path.abspath(__file__)):
        script_path = os.path.abspath(__file__)
    else:
        cell_src = None
        try:
            ip = get_ipython()  # type: ignore[name-defined]
            hist = ip.user_ns.get("In")
            if hist:
                cell_src = hist[-1]
        except Exception:
            cell_src = None

        if cell_src and "def launch(" in cell_src:
            os.makedirs("/kaggle/working", exist_ok=True)
            script_path = "/kaggle/working/_v14_cell_runner.py"
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(cell_src)
            cleanup = True
        else:
            print("[WARN] couldn't read cell source; running on 1 GPU.")
            main_fn()
            return

    fetch_model()  # download once before spawning both ranks
    world = min(n, 2)
    procs = []
    try:
        for r in range(world):
            env = dict(
                os.environ,
                V14_RANK=str(r),
                V14_WORLD=str(world),
                CUDA_VISIBLE_DEVICES=str(r),
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT="29535",
                PYTHONUNBUFFERED="1",
            )
            procs.append(subprocess.Popen([sys.executable, "-u", script_path], env=env))

        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            time.sleep(5)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        codes = [p.wait() for p in procs]
        if cleanup and script_path and os.path.exists(script_path):
            try:
                os.remove(script_path)
            except OSError:
                pass

    if any(codes):
        raise RuntimeError(f"a GPU process failed (exit codes {codes}); see the error above")



# ----------------------------------- DATASETS ---------------------------------
LETTER_INSTR = "Answer with the single letter of the correct option."


def make_items(bench):
    """Build deterministic evaluation items, matching the v13 benchmark setup."""
    out = []
    if bench == "MMLU":
        ds = load_hf_dataset("cais/mmlu", "all", "test")
        for r in _sample_rows(ds, MMLU_N, SEED):
            out.append((r["question"], list(r["choices"]), int(r["answer"]), LETTER_INSTR))
    elif bench == "ARC-Challenge":
        ds = load_hf_dataset("allenai/ai2_arc", "ARC-Challenge", "test")
        for r in _sample_rows(ds, ARC_N, SEED):
            labels = [str(x) for x in r["choices"]["label"]]
            key = str(r["answerKey"]).strip()
            gold = labels.index(key) if key in labels else int(key) - 1
            out.append((r["question"], list(r["choices"]["text"]), gold, LETTER_INSTR))
    elif bench == "HellaSwag":
        ds = load_hf_dataset("Rowan/hellaswag", None, "validation")
        for r in _sample_rows(ds, HELLASWAG_N, SEED):
            q = ("Context:\n" + str(r["ctx"]).strip() +
                 "\n\nWhich ending is the most plausible continuation?")
            out.append((q, list(r["endings"]), int(r["label"]),
                        "Answer with the single letter of the most plausible ending."))
    elif bench == "WinoGrande":
        ds = load_hf_dataset("allenai/winogrande", "winogrande_xl", "validation")
        for r in _sample_rows(ds, WINOGRANDE_N, SEED):
            q = ("Sentence:\n" + str(r["sentence"]).strip() +
                 '\n\nWhich option correctly fills the blank "_" in the sentence?')
            out.append((q, [r["option1"], r["option2"]], int(r["answer"]) - 1, LETTER_INSTR))
    return out


@torch.no_grad()
def run_mcq(model, items, cfg, device, tag=""):
    """Returns per-item plain-order and rotated-voting predictions for analysis."""
    results = []
    t0 = time.time()
    for q_no, (q, choices, gold, ins) in enumerate(items):
        n = len(choices)
        if not (2 <= n <= len(LETTERS) and 0 <= gold < n):
            results.append({"question": str(q), "choices": [str(x) for x in choices],
                            "gold": gold, "pred_plain": None, "pred_voting": None,
                            "plain_correct": False, "voting_correct": False})
            continue
        turns = range(n) if MCQ_VOTING else range(1)
        prompts = [truncate_ids(
            prompt_ids(_mcq_user_text(q, choices[r:] + choices[:r], ins)),
            int(cfg.get("max_mcq_len", MAX_MCQ_LEN))) for r in turns]
        total = torch.zeros(n, device=device)
        pred_plain = None
        for start_i in range(0, len(prompts), BATCH_SIZE):
            part = prompts[start_i:start_i + BATCH_SIZE]
            ids, mask = pad_right(part, device)
            hidden = model(ids, mask, loops=NUM_LOOPS)
            for i, p in enumerate(part):
                rotation = start_i + i  # displayed option j maps to original (j + rotation) % n
                logp = model.lm_head(hidden[i, len(p) - 1]).log_softmax(-1)
                slot_probs = letter_scores(logp, n).softmax(0)
                original_probs = slot_probs.roll(rotation)
                total += original_probs
                if rotation == 0:
                    pred_plain = int(original_probs.argmax())
        pred_voting = int(total.argmax())
        results.append({
            "question": str(q),
            "choices": [str(x) for x in choices],
            "gold": int(gold),
            "pred_plain": pred_plain,
            "pred_voting": pred_voting,
            "plain_correct": bool(pred_plain == gold),
            "voting_correct": bool(pred_voting == gold),
        })
        if tag and (q_no + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (q_no + 1) * (len(items) - q_no - 1)
            print(f"      {tag}: {q_no + 1}/{len(items)} on this GPU | ~{eta / 60:.0f} min left",
                  flush=True)
    return results


def mcnemar_p(fixed, broke):
    """Exact two-sided McNemar/binomial p-value for paired predictions."""
    n = int(fixed) + int(broke)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(fixed, broke) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(base, new):
    base = [bool(x) for x in base]
    new = [bool(x) for x in new]
    if len(base) != len(new):
        raise ValueError(f"Paired result length mismatch: {len(base)} vs {len(new)}")
    n = len(base)
    if n == 0:
        return {"n": 0, "base_accuracy": None, "v14_accuracy": None,
                "delta_pp": None, "fixed": 0, "broke": 0, "mcnemar_p": 1.0}
    fixed = sum(1 for a, b in zip(base, new) if b and not a)
    broke = sum(1 for a, b in zip(base, new) if a and not b)
    ba = sum(base) / n
    na = sum(new) / n
    return {"n": n, "base_accuracy": ba, "v14_accuracy": na,
            "delta_pp": (na - ba) * 100.0, "fixed": fixed, "broke": broke,
            "mcnemar_p": mcnemar_p(fixed, broke)}


def format_stats(label, stats):
    if not stats["n"]:
        return f"[{label}] no examples"
    base_text = f"{stats['base_accuracy'] * 100:.1f}%" if stats.get("base_accuracy") is not None else "n/a"
    if stats.get("v14_accuracy") is None:
        return f"[{label}] n={stats['n']} | base {base_text} | v14 skipped (base-only evaluation)"
    p_value = stats.get("mcnemar_p")
    p_text = f"{p_value:.4f}" if p_value is not None else "n/a"
    return (f"[{label}] n={stats['n']} | base {base_text} | "
            f"v14 {stats['v14_accuracy'] * 100:.1f}% | {stats['delta_pp']:+.1f} pp | "
            f"fixed {stats['fixed']} | broke {stats['broke']} | "
            f"two-sided McNemar p={p_text}")


def mcq_report(label, base_rows, v14_rows):
    plain = paired_stats([x["plain_correct"] for x in base_rows],
                         [x["plain_correct"] for x in v14_rows])
    voting = paired_stats([x["voting_correct"] for x in base_rows],
                          [x["voting_correct"] for x in v14_rows])
    total_gain = paired_stats([x["plain_correct"] for x in base_rows],
                              [x["voting_correct"] for x in v14_rows])
    print(format_stats(label + " | original option order", plain), flush=True)
    if MCQ_VOTING:
        print(format_stats(label + " | both with option voting", voting), flush=True)
        print(format_stats(label + " | base plain -> v14 voting", total_gain), flush=True)
    return {"plain": plain, "voting": voting, "base_plain_to_v14_voting": total_gain}


def save_report(summary, details, cfg):
    if not SAVE_REPORT or rank_world()[0] != 0:
        return
    os.makedirs(REPORT_DIR, exist_ok=True)
    report = {
        "evaluator": "v14_fresh_start_eval",
        "checkpoint": BRIDGE_FILE,
        "save_dir": SAVE_DIR,
        "model_name": MODEL_NAME,
        "variant": cfg.get("variant"),
        "training_loops": cfg.get("loops"),
        "evaluation_loops": NUM_LOOPS,
        "mcq_voting": MCQ_VOTING,
        "bridges_on_math": BRIDGES_ON_MATH,
        "seed": SEED,
        "summary": summary,
        "per_question": details,
    }
    report_stem = os.path.splitext(os.path.basename(BRIDGE_FILE))[0]
    json_path = os.path.join(REPORT_DIR, f"v14_eval_{report_stem}_report.json")
    txt_path = os.path.join(REPORT_DIR, f"v14_eval_{report_stem}_report.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    lines = ["DORY 2.0 BRIDGE v14 EVALUATION", "=" * 72,
             f"Checkpoint: {BRIDGE_FILE}", f"Variant: {cfg.get('variant')}",
             f"Loops: {NUM_LOOPS} (training: {cfg.get('loops')})", ""]
    for bench, values in summary.items():
        if bench == "ALL MULTIPLE CHOICE":
            lines.append("--- POOLED MULTIPLE CHOICE ---")
        lines.append(bench)
        if isinstance(values, dict) and "plain" in values:
            for key, stats in values.items():
                lines.append("  " + format_stats(key, stats))
        else:
            lines.append("  " + format_stats(bench, values))
        lines.append("")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] {json_path}", flush=True)
    print(f"[SAVED] {txt_path}", flush=True)


# ------------------------------------ MAIN ------------------------------------
def main():
    global LETTER_IDS, MODEL_NAME, COMPUTE_DTYPE, NUM_LOOPS, BRIDGE_FILE
    global GSM8K_INSTRUCTION, GEN_MAX_NEW_TOKENS, MAX_MCQ_LEN, SAVE_DIR
    t_start = time.time()
    rank, world = rank_world()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    random.seed(SEED)
    torch.manual_seed(SEED)

    SAVE_DIR = locate_save_dir()
    cfg_path = os.path.join(SAVE_DIR, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing v14 training config: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("version") != "v14":
        raise ValueError(f"Expected a v14 checkpoint, found version={cfg.get('version')!r}. "
                         "Point SAVE_DIR at the v14 training output folder.")

    # Fresh-start trainer deliberately leaves bridge.pt as an exact base-model
    # fallback unless its final paired validation promotes a safe improvement.
    # AUTO selects the promoted bridge when available; otherwise it selects the
    # actual trained weights, rather than accidentally benchmarking the zero file.
    if BRIDGE_FILE == "AUTO":
        candidates = []
        if cfg.get("zero") is False and os.path.isfile(os.path.join(SAVE_DIR, "bridge.pt")):
            candidates.append("bridge.pt")
        candidates.extend(["bridge_last.pt", "bridge_epoch1.pt", "bridge_progress.pt", "bridge.pt"])
        selected = next((name for name in candidates
                         if os.path.isfile(os.path.join(SAVE_DIR, name))), None)
        if selected is None:
            raise FileNotFoundError(
                f"No v14 adapter checkpoint found in {SAVE_DIR}. "
                "Wait for at least one [CHECKPOINT] save in the trainer."
            )
        BRIDGE_FILE = selected
        print(f"[AUTO CHECKPOINT] selected {BRIDGE_FILE} (config zero={cfg.get('zero')})", flush=True)

    MODEL_NAME = cfg["model_name"]
    COMPUTE_DTYPE = cfg.get("compute_dtype", "float16")
    trained_loops = int(cfg["loops"])
    NUM_LOOPS = int(EVAL_LOOPS if EVAL_LOOPS is not None else trained_loops)
    if not 1 <= NUM_LOOPS <= trained_loops:
        raise ValueError(f"EVAL_LOOPS must be between 1 and trained loops ({trained_loops}); got {NUM_LOOPS}.")
    GSM8K_INSTRUCTION = cfg["gsm8k_instruction"]
    GEN_MAX_NEW_TOKENS = int(cfg.get("gen_max_new_tokens", 700))
    MAX_MCQ_LEN = int(cfg.get("max_mcq_len", 384))

    if rank == 0:
        print("=" * 88)
        print(f"DORY 2.0 v14 FRESH-START EVALUATION | {MODEL_NAME}")
        print(f"Checkpoint: {BRIDGE_FILE} | variant: {cfg.get('variant')} | "
              f"loops: {NUM_LOOPS}/{trained_loops} | GPUs: {world}")
        print("=" * 88, flush=True)

    print("[1/4] Loading base model and tokenizer ...", flush=True)
    model_path = fetch_model()
    load_tokenizer(model_path)
    model = load_dory(model_path, device)
    model.eval()
    LETTER_IDS = build_letter_token_ids()

    bridge_path = os.path.join(SAVE_DIR, BRIDGE_FILE)
    if not os.path.isfile(bridge_path):
        raise FileNotFoundError(f"Missing bridge checkpoint: {bridge_path}")
    bridge = Bridges(
        model.c,
        cfg["variant"],
        cfg["positions"],
        int(cfg.get("bridge_hidden", cfg.get("hidden", 128))),
        int(cfg["gate_hidden"]),
        int(cfg.get("lora_rank", 8)),
        int(cfg.get("expert_hidden", 32)),
        int(cfg.get("head_rank", 16)),
    )
    state = torch.load(bridge_path, map_location="cpu", weights_only=True)
    load_info = bridge.load_state_dict(state, strict=True)
    bridge.to(device).float().eval()
    nonzero_outputs = [k for k, v in bridge.state_dict().items()
                       if is_output_weight(k) and bool(torch.count_nonzero(v).item())]
    if rank == 0:
        print(f"[LOADED] {BRIDGE_FILE} | {sum(p.numel() for p in bridge.parameters()):,} adapter params | "
              f"active output tensors: {len(nonzero_outputs)}", flush=True)
        if not nonzero_outputs:
            print("[NOTE] The selected checkpoint has zero additive outputs; v14 should match base exactly. "
                  'Try bridge_last.pt or bridge_epochN.pt to inspect an unselected epoch.', flush=True)

    # Build benchmark data once per process; all ranks use the same fixed seed and rows.
    print("[2/4] Loading evaluation datasets ...", flush=True)
    mcq_items = {}
    for bench, count in (("MMLU", MMLU_N), ("ARC-Challenge", ARC_N),
                         ("HellaSwag", HELLASWAG_N), ("WinoGrande", WINOGRANDE_N)):
        if count <= 0:
            continue
        items = make_items(bench)
        if items:
            mcq_items[bench] = items
            if rank == 0:
                print(f"      {bench}: {len(items)} questions", flush=True)
        elif rank == 0:
            print(f"      [WARN] {bench}: no rows loaded; skipped", flush=True)

    gsm_rows = []
    if GSM8K_N > 0:
        ds = load_hf_dataset("openai/gsm8k", "main", "test")
        gsm_rows = _sample_rows(ds, GSM8K_N, SEED)
        if rank == 0:
            print(f"      GSM8K: {len(gsm_rows)} questions", flush=True)

    summary, details = {}, {}

    def compare_mcq(bench, items):
        results = {}
        for tag, active_bridge in (("base", None), ("v14", bridge)):
            model.bridge = active_bridge
            if rank == 0:
                print(f"[3/4] {bench}: running {tag} ...", flush=True)
            results[tag] = shard_map(items, lambda part: run_mcq(model, part, cfg, device, tag))
        return results

    pooled_base, pooled_v14 = [], []
    for bench, items in mcq_items.items():
        res = compare_mcq(bench, items)
        stats = mcq_report(bench, res["base"], res["v14"])
        summary[bench] = stats
        details[bench] = {"base": res["base"], "v14": res["v14"]}
        pooled_base.extend(res["base"])
        pooled_v14.extend(res["v14"])
        save_report(summary, details, cfg)          # partial report

    if pooled_base:
        stats = mcq_report("ALL MULTIPLE CHOICE", pooled_base, pooled_v14)
        summary["ALL MULTIPLE CHOICE"] = stats

    if gsm_rows:
        def run_gsm(part, tag=""):
            questions = [str(r["question"]).strip() for r in part]
            outputs = solve(model, questions, device, tag)
            out = []
            for (answer, finished), row in zip(outputs, part):
                gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
                out.append({"correct": bool(finished and is_correct(answer, gold)),
                            "finished": bool(finished), "prediction": answer,
                            "gold": gold, "question": str(row["question"]).strip()})
            return out

        if BRIDGES_ON_MATH:
            math_results = {}
            for tag, active_bridge in (("base", None), ("v14", bridge)):
                model.bridge = active_bridge
                if rank == 0:
                    print(f"[4/4] GSM8K: running {tag} ...", flush=True)
                math_results[tag] = shard_map(gsm_rows, lambda part: run_gsm(part, tag))
            base_flags = [x["correct"] for x in math_results["base"]]
            v14_flags = [x["correct"] for x in math_results["v14"]]
            stats = paired_stats(base_flags, v14_flags)
            summary["GSM8K"] = stats
            details["GSM8K"] = math_results
            print(format_stats("GSM8K", stats), flush=True)
        else:
            model.bridge = None
            math_results = shard_map(gsm_rows, lambda part: run_gsm(part, "base"))
            flags = [x["correct"] for x in math_results]
            stats = {"n": len(flags), "base_accuracy": sum(flags) / max(len(flags), 1),
                     "v14_accuracy": None, "delta_pp": None, "fixed": 0, "broke": 0,
                     "mcnemar_p": None}
            summary["GSM8K_BASE_ONLY"] = stats
            details["GSM8K_BASE_ONLY"] = math_results
            print(f"[GSM8K] n={len(flags)} | base {100 * stats['base_accuracy']:.1f}% "
                  "(v14 math bridge disabled)", flush=True)

    save_report(summary, details, cfg)
    if rank == 0:
        print("\n" + "=" * 88)
        print("V14 EVALUATION FINISHED")
        for bench, stats in summary.items():
            if isinstance(stats, dict) and "plain" in stats:
                for key in ("plain", "voting", "base_plain_to_v14_voting"):
                    if key in stats:
                        print("  " + format_stats(bench + " / " + key, stats[key]))
            else:
                print("  " + format_stats(bench, stats))
        print(f"Total evaluation time: {(time.time() - t_start) / 60:.1f} min")
        print("=" * 88, flush=True)


if __name__ == "__main__":
    # The parent process needs the model id before it starts the two GPU workers.
    SAVE_DIR = locate_save_dir()
    cfg_file = os.path.join(SAVE_DIR, "config.json")
    if not os.path.isfile(cfg_file):
        raise FileNotFoundError(f"Cannot find {cfg_file}. Set SAVE_DIR to the v14 training output folder.")
    with open(cfg_file, encoding="utf-8") as f:
        MODEL_NAME = json.load(f)["model_name"]
    launch(main)