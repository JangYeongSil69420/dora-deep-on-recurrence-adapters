# ==============================================================================
# v14 RESUME: paste this WHOLE file into ONE Kaggle cell (GPU T4 x2 + Internet).
# Add your earlier notebook's output under "Add Input" first.
# Loads bridge_progress.pt and runs only the remaining updates.
# The optimizer was never saved, so it restarts (with a short warmup).
# ==============================================================================
# ===================== QUICK CONFIGURATION (EDIT HERE) ========================
MODEL_NAME    = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
QUICK_TEST    = False
NUM_LOOPS     = 4
COMPUTE_DTYPE = "float16"       # all base weights converted on CPU before GPU transfer
SEED          = 42

VARIANT       = "self+loop+neurons+expert+lora+head"
LORA_RANK     = 8
EXPERT_HIDDEN = 32
HEAD_RANK     = 16

BRIDGE_POSITIONS = [0.0, 0.24, 0.49, 0.74, 0.99]
BRIDGE_HIDDEN, GATE_HIDDEN = 128, 48

GSM8K_GOLD_PROBLEMS = 600
GSM8K_SELF_PROBLEMS = 400
GSM8K_VAL_PROBLEMS  = 96
MCQ_DOMAINS = ["arc", "hellaswag", "winogrande", "mmlu"]
MCQ_TRAIN_PER_DOMAIN, MCQ_VAL_PER_DOMAIN = 600, 400
MAX_TRAIN_LEN, MAX_MCQ_LEN = 2048, 320
TRAIN_SEQUENCE_CAP = 384     # hard cap to reduce activation memory

EPOCHS, BATCH_SIZE, ACCUM_STEPS = 1, 1, 4
LOGIT_CHUNK_TOKENS = 16       # exact full-vocabulary KL, a few tokens at a time
SAVE_EVERY_UPDATES = 5        # adapter-only progress saves; no optimizer resume
LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP = 2e-4, 1e-2, 1.0
NEURON_LR, HEAD_LR = 2e-4, 5e-5
KD_WEIGHT, KD_WEIGHT_MCQ = 1.5, 0.5
KD_TEMPERATURE = 2.0
GSM_GOLD_WEIGHT, GSM_SELF_WEIGHT = 3.0, 2.0
REJECT_P = 0.05
LOSS_SCALE = 1024.0

GEN_BATCH_SIZE, GEN_MAX_NEW_TOKENS = 2, 700
GDP_CHUNK = 4
MIN_FREE_VRAM_GIB = 12.5     # fail early if the T4 is not genuinely clean

# Resume from the earlier notebook output added under /kaggle/input.
# find_resume_point() also searches /kaggle/input recursively for bridge_progress.pt.
RESUME_DIR = "/kaggle/input/stitched_bridge_v14_fresh_overnight"
SAVE_DIR = "/kaggle/working/stitched_bridge_v14_resumed"
SOLUTION_CACHE_DIR = RESUME_DIR    # reuse solutions: no 400-problem re-solve
RESUME_WARMUP = 10                 # updates to ramp up the new optimizer
# ==============================================================================

if QUICK_TEST:
    GSM8K_GOLD_PROBLEMS, GSM8K_SELF_PROBLEMS, GSM8K_VAL_PROBLEMS = 8, 8, 8
    MCQ_TRAIN_PER_DOMAIN, MCQ_VAL_PER_DOMAIN, EPOCHS = 8, 8, 1
    SAVE_DIR += "_quick"

import datetime
import gc
import glob
import json
import math
import os
import random
import re
import shutil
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


def cleanup_cuda_memory(reset_peak=False):
    """Release Python references and unused CUDA allocator blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()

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
    """Load every shard on CPU, cast there, then transfer one model copy to GPU.

    This deliberately never calls model.half() on CUDA. It also avoids keeping a
    second full checkpoint state_dict alongside the model while loading shards.
    """
    with open(os.path.join(path, "config.json")) as f:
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
            raise RuntimeError(f"Unexpected model keys in {shard_path}: {unexpected[:8]}")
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
    print("      transferring the single CPU FP16 model copy to GPU ...", flush=True)
    model = model.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        print(f"      VRAM after model load: {free / 2**30:.2f} GiB free / {total / 2**30:.2f} GiB", flush=True)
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


def clean_stale_v14_workers():
    """Stop only orphaned v14 worker scripts from an earlier failed run.

    Does not kill the notebook kernel or unrelated GPU processes. The notebook
    cell preflight below is still needed to release tensors owned by the kernel.
    """
    markers = ("_v14_cell_runner.py", "Dory2_Bridge_v14_Resume_LowVRAM.py",
               "Dory2_Bridge_v14_Resume_CleanLoad.py", "Dory2_Bridge_v14_Resume.py",
               "Dory2_Bridge_v14_FreshStart.py")
    killed = []
    proc_root = "/proc"
    # never signal ourselves or a parent (e.g. the shell behind `!python script.py`)
    protected, pid = set(), os.getpid()
    while pid > 0 and pid not in protected:
        protected.add(pid)
        try:
            with open(os.path.join(proc_root, str(pid), "stat")) as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    try:
        entries = os.listdir(proc_root)
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit() or int(entry) in protected:
            continue
        pid = int(entry)
        try:
            with open(os.path.join(proc_root, entry, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
            if any(mark in cmd for mark in markers):
                os.kill(pid, 15)
                killed.append(pid)
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
            continue
    if killed:
        time.sleep(1.0)
        for pid in killed:
            try:
                os.kill(pid, 9)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        print(f"[VRAM CLEAN] stopped stale v14 worker PIDs: {killed}", flush=True)
    else:
        print("[VRAM CLEAN] no stale v14 worker processes found", flush=True)


def launch(main_fn):
    """One process per GPU; if pasted in a cell, writes a temp script and spawns both."""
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

    clean_stale_v14_workers()
    gc.collect()      # no CUDA calls here: the parent must not occupy GPU memory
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
                MASTER_PORT="29534",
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
def gsm8k_rows():
    """Disjoint validation, ground-truth SFT, and base-self-distillation subsets."""
    ds = load_hf_dataset("openai/gsm8k", "main", "train")
    total = GSM8K_VAL_PROBLEMS + GSM8K_GOLD_PROBLEMS + GSM8K_SELF_PROBLEMS
    raw = _sample_rows(ds, total, SEED + 404)
    rows = []
    for r in raw:
        # "<<48/2=24>>" are dataset calculator notes; do not teach the model to emit them
        full = re.sub(r"<<[^<>]*>>", "", str(r["answer"])).strip()
        numeric = full.split("####")[-1].strip().replace(",", "")
        rows.append({"question": str(r["question"]).strip(),
                     "answer": numeric, "solution": full})
    a = GSM8K_VAL_PROBLEMS
    b = a + GSM8K_GOLD_PROBLEMS
    return rows[:a], rows[a:b], rows[b:]


def base_solutions(model, rows, device):
    """The BASE model's own correct, finished solutions (cached on disk)."""
    path = os.path.join(SAVE_DIR, f"solutions_loops{NUM_LOOPS}.json")
    cached = None
    candidates = [path, os.path.join(SOLUTION_CACHE_DIR, os.path.basename(path))]
    found = next(([p] for p in candidates if os.path.exists(p)), [])
    # Reuse the verified v14 cache from the earlier run, but never a v13 cache.
    if found:
        print(f"      reusing v14 solutions found in {found[0]}")
        with open(found[0], encoding="utf-8") as f:
            cached = json.load(f)
    cached = gather(cached)[0]          # rank 0 decides for everyone
    if cached is not None:
        wanted = {r["question"] for r in rows}
        usable = [x for x in cached if x["question"] in wanted][:len(rows)]
        if usable:
            print(f"      reusing {len(usable)}/{len(cached)} saved solutions")
            return usable
        print("      saved solutions do not match this split; solving again")
    texts = shard_map([r["question"] for r in rows],
                      lambda q: solve(model, q, device, "base solving (this GPU)"))
    good = [{"question": r["question"], "solution": t}
            for r, (t, finished) in zip(rows, texts) if finished and is_correct(t, r["answer"])]
    share = len(good) / max(len(rows), 1)
    print(f"      base model: {len(good)}/{len(rows)} finished and correct ({share * 100:.0f}%)")
    if texts and share < 0.4:
        print("[WARN] very low for this model. Look at a sample below; if it is gibberish, "
              "set COMPUTE_DTYPE='float32'.\n" + repr(texts[0][0][:600]))
    if rank_world()[0] == 0:
        with open(path, "w") as f:
            json.dump(good, f)
    return good


def gsm8k_example(item, source="gold"):
    pids = prompt_ids(item["question"] + "\n" + GSM8K_INSTRUCTION)
    aids = tokenizer(item["solution"], add_special_tokens=False).input_ids + [IM_END_ID]
    if len(pids) + len(aids) > MAX_TRAIN_LEN:
        return None
    return {"kind": f"gsm8k_{source}", "ids": pids + aids, "start": len(pids) - 1,
            "end": len(pids) + len(aids) - 1}


def mcq_example(domain, question, choices, gold):
    if not (2 <= len(choices) <= len(LETTERS)) or not (0 <= gold < len(choices)):
        return None
    ids = truncate_ids(prompt_ids(_mcq_user_text(question, choices, MCQ_INSTRUCTIONS[domain])),
                       MAX_MCQ_LEN)
    return {"kind": "mcq", "domain": domain, "ids": ids, "gold": gold,
            "n_choices": len(choices), "start": len(ids) - 1, "end": len(ids)}


def mcq_from_row(domain, r):
    try:
        if domain == "arc":
            labels = [str(x) for x in r["choices"]["label"]]
            key = str(r["answerKey"]).strip()
            gold = labels.index(key) if key in labels else int(key) - 1
            return mcq_example(domain, r["question"], list(r["choices"]["text"]), gold)
        if domain == "hellaswag":
            q = ("Context:\n" + str(r["ctx"]).strip() +
                 "\n\nWhich ending is the most plausible continuation?")
            return mcq_example(domain, q, list(r["endings"]), int(r["label"]))
        if domain == "winogrande":
            q = ("Sentence:\n" + str(r["sentence"]).strip() +
                 '\n\nWhich option correctly fills the blank "_" in the sentence?')
            return mcq_example(domain, q, [r["option1"], r["option2"]], int(r["answer"]) - 1)
        return mcq_example(domain, r["question"], list(r["choices"]), int(r["answer"]))
    except (TypeError, ValueError, KeyError):
        return None


def mcq_splits(domain):
    path, config, train_split, val_split = {
        "arc": ("allenai/ai2_arc", "ARC-Challenge", "train", "validation"),
        "mmlu": ("cais/mmlu", "all", "auxiliary_train", "validation"),
        "hellaswag": ("Rowan/hellaswag", None, "train", None),
        "winogrande": ("allenai/winogrande", "winogrande_xl", "train", None),
    }[domain]
    ds = load_hf_dataset(path, config, train_split)
    if val_split:
        train_rows = _sample_rows(ds, MCQ_TRAIN_PER_DOMAIN, SEED + 11)
        val_rows = _sample_rows(load_hf_dataset(path, config, val_split),
                                MCQ_VAL_PER_DOMAIN, SEED + 22)
    else:
        # training takes the start of the shuffled split, validation takes its end
        rows = _sample_rows(ds, 10 ** 9, SEED + 11)
        train_rows = rows[:MCQ_TRAIN_PER_DOMAIN]
        val_rows = rows[MCQ_TRAIN_PER_DOMAIN:][-MCQ_VAL_PER_DOMAIN:]
    return ([e for e in (mcq_from_row(domain, r) for r in train_rows) if e],
            [e for e in (mcq_from_row(domain, r) for r in val_rows) if e])


# ----------------------------------- TRAINING ---------------------------------
def compact_training_example(example, max_tokens=TRAIN_SEQUENCE_CAP):
    """Cap a training row without ever splicing tokens together.

    Cutting out the middle would train the model to jump from one part of a
    solution to an unrelated later part. Instead, keep the whole prompt and a
    contiguous prefix of the answer. Returns None if the prompt leaves no useful
    room for an answer. MCQ rows are already below the cap (MAX_MCQ_LEN).
    """
    ids = example["ids"]
    if len(ids) <= max_tokens:
        return example
    if not example["kind"].startswith("gsm8k") or example["start"] + 1 > max_tokens - 64:
        return None
    return dict(example, ids=ids[:max_tokens], end=max_tokens - 1)


@torch.no_grad()
def add_base_targets(model, examples, device):
    """Stores the base model's hidden states at the scored positions, for the KL term."""
    assert model.bridge is None
    for i, e in enumerate(examples):
        ids, mask = pad_right([e["ids"]], device)
        hidden = model(ids, mask, loops=NUM_LOOPS)[0, e["start"]:e["end"]]
        e["base"] = hidden.half().cpu()
        if i and i % 100 == 0:
            print(f"      base targets {i}/{len(examples)}", flush=True)


def _distillation_kl(student_logits, teacher_logits):
    """Temperature-scaled forward KL, preserving the base model's distribution."""
    t = KD_TEMPERATURE
    student_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.float() / t, dim=-1)
    return F.kl_div(student_logp, teacher_logp, log_target=True,
                    reduction="batchmean") * (t * t)


def batch_loss(model, batch, device):
    """Memory-bounded exact CE + full-vocabulary KL.

    The previous implementation materialized student and teacher logits for
    every token in a long sequence at once. On a 16-GB T4 pair, the two full
    [tokens, vocab] FP32 tensors could exhaust the remaining VRAM. Here we
    project only a few token positions at a time and checkpoint each scalar
    chunk loss so its large log-softmax intermediates are recomputed in backward.
    """
    ids, mask = pad_right([e["ids"] for e in batch], device)
    hidden = model(ids, mask, loops=NUM_LOOPS)
    example_losses = []

    for i, e in enumerate(batch):
        start, end = int(e["start"]), int(e["end"])
        span = end - start
        if span <= 0:
            continue
        student_hidden = hidden[i, start:end]
        teacher_hidden_cpu = e["base"]
        if teacher_hidden_cpu.shape[0] != span:
            raise RuntimeError(
                f"Cached teacher span mismatch: {teacher_hidden_cpu.shape[0]} != {span}"
            )

        is_gsm = e["kind"].startswith("gsm8k")
        if is_gsm:
            targets_all = ids[i, start + 1:end + 1]
            example_weight = GSM_GOLD_WEIGHT if e["kind"] == "gsm8k_gold" else GSM_SELF_WEIGHT
        else:
            targets_all = None
            example_weight = 1.0

        chunk_losses = []
        for chunk_start in range(0, span, LOGIT_CHUNK_TOKENS):
            chunk_end = min(span, chunk_start + LOGIT_CHUNK_TOKENS)
            n_chunk = chunk_end - chunk_start
            student_chunk = student_hidden[chunk_start:chunk_end]
            teacher_chunk = teacher_hidden_cpu[chunk_start:chunk_end].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            target_chunk = (targets_all[chunk_start:chunk_end] if is_gsm
                            else torch.tensor([e["gold"]], dtype=torch.long, device=device))

            # A factory gives each checkpoint closure its own immutable targets
            # and task metadata; backward may recompute after the loop advances.
            def make_objective(target_ids, gsm, n_choices, task_weight):
                def objective(student_h, teacher_h):
                    student_logits = model.lm_head(student_h)
                    with torch.no_grad():
                        teacher_logits = model.lm_head(teacher_h)
                    kl = _distillation_kl(student_logits, teacher_logits)
                    if gsm:
                        ce = F.cross_entropy(student_logits.float(), target_ids)
                        return task_weight * (ce + KD_WEIGHT * kl)
                    scores = letter_scores(
                        F.log_softmax(student_logits[0].float(), dim=-1), n_choices
                    )
                    target = target_ids.reshape(1)
                    choice_ce = F.cross_entropy(scores.unsqueeze(0), target)
                    return choice_ce + KD_WEIGHT_MCQ * kl
                return objective

            objective = make_objective(
                target_chunk, is_gsm, e.get("n_choices", 0), example_weight
            )
            # Non-reentrant checkpointing avoids retaining [chunk, vocab]
            # log-probability tensors until the whole sequence backward pass.
            if torch.is_grad_enabled() and student_chunk.requires_grad:
                part_loss = checkpoint(
                    objective, student_chunk, teacher_chunk, use_reentrant=False
                )
            else:
                part_loss = objective(student_chunk, teacher_chunk)
            chunk_losses.append(part_loss * (n_chunk / span))

        if chunk_losses:
            example_losses.append(torch.stack(chunk_losses).sum())

    if not example_losses:
        raise RuntimeError("batch_loss received no non-empty training spans")
    return torch.stack(example_losses).mean()

@torch.no_grad()
def mcq_flags(model, examples, device):
    flags = []
    for start in range(0, len(examples), BATCH_SIZE * 2):
        batch = examples[start:start + BATCH_SIZE * 2]
        ids, mask = pad_right([e["ids"] for e in batch], device)
        hidden = model(ids, mask, loops=NUM_LOOPS)
        for i, e in enumerate(batch):
            logp = model.lm_head(hidden[i, len(e["ids"]) - 1]).log_softmax(-1)
            flags.append(int(letter_scores(logp, e["n_choices"]).argmax()) == e["gold"])
    return flags


def validate(model, val_mcq, val_gsm, device, keep_texts=None):
    """Returns {benchmark: [right/wrong per question]} so runs can be compared pairwise."""
    out = {}
    for domain, data in val_mcq.items():
        out[domain] = shard_map(data, lambda d: mcq_flags(model, d, device))
    texts = shard_map([r["question"] for r in val_gsm], lambda q: solve(model, q, device))
    out["gsm8k"] = [is_correct(t, r["answer"]) for (t, _), r in zip(texts, val_gsm)]
    if keep_texts is not None:
        keep_texts.extend(texts)
    return out


@torch.no_grad()
def math_drift(model, examples, device):
    """% of solution tokens where the model's top choice differs from the base model's."""
    def part(items):
        out = []
        for x in items:
            ids, mask = pad_right([x["ids"]], device)
            hidden = model(ids, mask, loops=NUM_LOOPS)[0, x["start"]:x["end"]]
            new = model.lm_head(hidden.half().float()).argmax(-1)
            ref = model.lm_head(x["base"].to(device).float()).argmax(-1)
            out.append((int((new != ref).sum()), len(ref)))
        return out
    done = shard_map(examples, part)
    return 100 * sum(a for a, _ in done) / max(sum(b for _, b in done), 1)


def accuracy(flags):
    return {k: sum(v) / max(len(v), 1) for k, v in flags.items()}


def p_worse(base, new):
    """One-sided exact McNemar: chance of this many net losses if nothing changed."""
    fixed = sum(1 for a, b in zip(base, new) if b and not a)
    broke = sum(1 for a, b in zip(base, new) if a and not b)
    n = fixed + broke
    if broke <= fixed:
        return fixed, broke, 1.0
    return fixed, broke, sum(math.comb(n, k) for k in range(fixed + 1)) / 2 ** n


def judge(tag, flags, base_flags):
    """Prints the comparison; returns (average accuracy, names of clearly worse benchmarks)."""
    acc, base = accuracy(flags), accuracy(base_flags)
    print(f"      {tag}", flush=True)
    worse = []
    for k in flags:
        fixed, broke, p = p_worse(base_flags[k], flags[k])
        if p < REJECT_P:
            worse.append(k)
        print(f"        {k:<11}{acc[k] * 100:5.1f}% ({(acc[k] - base[k]) * 100:+5.1f}) | "
              f"fixed {fixed:>3} broke {broke:>3} | n={len(flags[k])}"
              f"{'  <- clearly worse' if p < REJECT_P else ''}")
    score = sum(acc.values()) / len(acc)
    print(f"        AVERAGE    {score * 100:5.1f}% ({(score - sum(base.values()) / len(base)) * 100:+5.1f})",
          flush=True)
    return score, worse


# ------------------------------------ MAIN ------------------------------------
def check_startup_vram(device, world):
    """Fail collectively before the 4B model is loaded if either T4 is occupied."""
    free_gib = total_gib = 0.0
    local_fail = 0
    if not torch.cuda.is_available():
        local_fail = 1
        detail = "CUDA is unavailable"
    else:
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        free_gib, total_gib = free / (2**30), total / (2**30)
        detail = f"{free_gib:.2f} GiB free / {total_gib:.2f} GiB total"
        if free_gib < MIN_FREE_VRAM_GIB:
            local_fail = 1
    print(f"[VRAM PREFLIGHT rank {rank_world()[0]}] {detail}", flush=True)

    failed = torch.tensor([local_fail], dtype=torch.int32)
    if world > 1:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if int(failed.item()):
        raise RuntimeError(
            f"At least one GPU is unavailable or has less than {MIN_FREE_VRAM_GIB:.1f} GiB free. "
            "Stop other GPU jobs, run the notebook cleanup cell, or restart the Kaggle session. "
            "The model has not been loaded and no training updates have been applied."
        )


def clear_old_bridge_outputs(rank, world):
    """Move an earlier run's adapter outputs aside; retain solution caches."""
    if rank == 0:
        os.makedirs(SAVE_DIR, exist_ok=True)
        old = [n for n in os.listdir(SAVE_DIR)
               if n in ("config.json", "training_progress.json")
               or (n.startswith("bridge") and n.endswith(".pt"))]
        if old:
            archive = os.path.join(SAVE_DIR, f"previous_{time.strftime('%Y%m%d_%H%M%S')}")
            os.makedirs(archive, exist_ok=True)
            for name in old:
                os.replace(os.path.join(SAVE_DIR, name), os.path.join(archive, name))
            print(f"[FRESH START] moved {len(old)} earlier output files to {archive}", flush=True)
        print("[FRESH START] no resume checkpoint will be read", flush=True)
    if world > 1:
        dist.barrier()


def find_resume_point():
    """Newest usable checkpoint: this session's folder (cell re-run) or the input."""
    folders = [SAVE_DIR, RESUME_DIR] + [os.path.dirname(p) for p in glob.glob(
        "/kaggle/input/**/stitched_bridge_v14*/bridge_progress.pt", recursive=True)]
    found = []
    for folder in folders:
        ckpt = os.path.join(folder, "bridge_progress.pt")
        info = os.path.join(folder, "training_progress.json")
        if os.path.isfile(ckpt) and os.path.isfile(info):
            with open(info, encoding="utf-8") as f:
                meta = json.load(f)
            found.append(((meta.get("epoch", 1), meta["completed_updates"]), folder, meta))
    if not found:
        raise FileNotFoundError(
            f"No bridge_progress.pt + training_progress.json in {RESUME_DIR}. "
            "Add the earlier notebook output with 'Add Input' and check the path.")
    _, folder, meta = max(found, key=lambda x: x[0])    # ties keep the first folder
    state = torch.load(os.path.join(folder, "bridge_progress.pt"),
                       map_location="cpu", weights_only=True)
    return folder, meta, state


def main():
    global LETTER_IDS, SOLUTION_CACHE_DIR
    t_start = time.time()
    rank, world = rank_world()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)

    # The run is intentionally fresh. It never loads resume_state.pt or old bridge weights.
    assert EPOCHS == 1, "This resume cell continues a one-epoch run."
    # fail now, not after hours of setup, if the checkpoint cannot be read
    resume_dir, resume_meta, resume_state = find_resume_point()
    start_update = int(resume_meta["completed_updates"])
    print(f"[RESUME] {resume_dir} | {start_update} updates already done", flush=True)
    cache_name = f"solutions_loops{NUM_LOOPS}.json"
    if os.path.isfile(os.path.join(resume_dir, cache_name)):
        SOLUTION_CACHE_DIR = resume_dir
    check_startup_vram(device, world)
    if rank == 0:
        os.makedirs(SAVE_DIR, exist_ok=True)
        cached = os.path.join(SOLUTION_CACHE_DIR, cache_name)
        target = os.path.join(SAVE_DIR, cache_name)
        if os.path.isfile(cached) and not os.path.exists(target):
            shutil.copyfile(cached, target)     # keep it for any later resume
    if world > 1:
        dist.barrier()
    print("=" * 88)
    print(f"v14 RESUME [{VARIANT}] | {MODEL_NAME} | loops {NUM_LOOPS} | GPUs {world}")
    print(f"epochs={EPOCHS} | seq_cap={TRAIN_SEQUENCE_CAP} | GDP_CHUNK={GDP_CHUNK} | ")
    print("Adapter weights are resumed; the optimizer starts fresh.")
    print("=" * 88)

    print("[1/4] Loading model ...", flush=True)
    path = fetch_model()
    load_tokenizer(path)
    model = load_dory(path, device)
    LETTER_IDS = build_letter_token_ids()

    # Small sanity generation; free all temporary references immediately.
    t0 = time.time()
    sample_ids = generate(model, [prompt_ids("What is the capital of France?")], 32, device)[0]
    sample_text = tokenizer.decode(sample_ids, skip_special_tokens=True)
    print(f"      sample: {sample_text!r} | {(time.time() - t0) / max(len(sample_ids), 1):.2f} s/token", flush=True)
    del sample_ids, sample_text
    cleanup_cuda_memory(reset_peak=True)

    print("[2/4] Data and base-model solutions ...", flush=True)
    val_gsm, gold_gsm, self_gsm = gsm8k_rows()
    gold_examples = [e for e in (gsm8k_example(x, "gold") for x in gold_gsm) if e]
    self_solutions = base_solutions(model, self_gsm, device)
    self_examples = [e for e in (gsm8k_example(x, "self") for x in self_solutions) if e]
    examples = gold_examples + self_examples
    print(f"      GSM8K: {len(gold_examples)} gold-rationale + {len(self_examples)} verified self-distilled", flush=True)

    val_mcq = {}
    for domain in MCQ_DOMAINS:
        tr, va = mcq_splits(domain)
        if tr and va:
            examples += tr
            val_mcq[domain] = va

    random.Random(SEED).shuffle(examples)
    n_long = sum(len(e["ids"]) > TRAIN_SEQUENCE_CAP for e in examples)
    before_cap = sum(len(e["ids"]) for e in examples)
    examples = [c for c in (compact_training_example(e, TRAIN_SEQUENCE_CAP) for e in examples) if c]
    examples = examples[:len(examples) // world * world]
    print(f"      {n_long} rows exceeded the cap (answer cut to a prefix, or row dropped)", flush=True)
    after_cap = sum(len(e["ids"]) for e in examples)
    print(f"      train {len(examples)} examples | sequence cap {TRAIN_SEQUENCE_CAP} | "
          f"tokens {before_cap:,} -> {after_cap:,} | caching base targets", flush=True)

    mine = examples[rank::world]
    if not mine:
        raise RuntimeError("No training examples on this GPU; check dataset loading and world size.")
    add_base_targets(model, mine, device)
    cleanup_cuda_memory(reset_peak=True)

    print("[3/4] Training bridges ...", flush=True)
    # Every GPU must hold the SAME weights: gradients are averaged, weights are not.
    torch.manual_seed(SEED)
    bridge = Bridges(model.c, VARIANT, BRIDGE_POSITIONS, BRIDGE_HIDDEN, GATE_HIDDEN,
                     LORA_RANK, EXPERT_HIDDEN, HEAD_RANK).float()
    if world > 1:
        for tensor in bridge.state_dict().values():
            dist.broadcast(tensor, src=0)        # CPU tensors, gloo backend
    bridge.to(device)
    model.bridge = bridge
    params = list(bridge.parameters())
    n_params = sum(p.numel() for p in params)
    print(f"      bridges before layers {bridge.layers_at} | neuron gains in {len(bridge.gain)} MLPs | "
          f"adapters on {len(bridge.lora_down)} looped layers | {n_params / 1e6:.1f}M trainable params", flush=True)

    print("      measuring the base model on validation ...", flush=True)
    model.bridge = None
    base_texts = []
    base = validate(model, val_mcq, val_gsm, device, keep_texts=base_texts)
    judge("Base model", base, base)
    drift_set = [gsm8k_example({"question": r["question"], "solution": s})
                 for r, (s, ok) in zip(val_gsm, base_texts)
                 if ok and is_correct(s, r["answer"])]
    drift_set = [x for x in drift_set if x]
    add_base_targets(model, drift_set[rank::world], device)
    cleanup_cuda_memory(reset_peak=True)

    model.bridge = bridge
    bridge.calls = 0
    with torch.no_grad():
        _ = model(pad_right([mine[0]["ids"]], device)[0], loops=NUM_LOOPS)
    bridge.seen.clear()
    cleanup_cuda_memory(reset_peak=True)
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(f"      VRAM before training: {free_b / 2**30:.2f} GiB free / {total_b / 2**30:.2f} GiB total", flush=True)
    print(f"      bridge calls in one forward: {bridge.calls}", flush=True)

    def weights(name):
        if rank == 0:
            state_cpu = {k: v.detach().cpu() for k, v in bridge.state_dict().items()}
            target = os.path.join(SAVE_DIR, name)
            temp = target + ".tmp"
            torch.save(state_cpu, temp)
            os.replace(temp, target)
            del state_cpu

    def write_config(flags, epoch, zero=False):
        if rank != 0:
            return
        payload = {
            "version": "v14", "fresh_start": False, "resumed_from_update": start_update, "variant": VARIANT,
            "model_name": MODEL_NAME, "loops": NUM_LOOPS,
            "compute_dtype": COMPUTE_DTYPE, "positions": BRIDGE_POSITIONS,
            "bridge_hidden": BRIDGE_HIDDEN, "gate_hidden": GATE_HIDDEN,
            "lora_rank": LORA_RANK, "expert_hidden": EXPERT_HIDDEN,
            "head_rank": HEAD_RANK, "max_mcq_len": MAX_MCQ_LEN,
            "max_train_len": MAX_TRAIN_LEN, "train_sequence_cap": TRAIN_SEQUENCE_CAP,
            "gsm8k_instruction": GSM8K_INSTRUCTION,
            "gen_max_new_tokens": GEN_MAX_NEW_TOKENS,
            "best_epoch": epoch, "epochs": EPOCHS,
            "kd_temperature": KD_TEMPERATURE, "kd_weight": KD_WEIGHT,
            "kd_weight_mcq": KD_WEIGHT_MCQ,
            "gsm8k_gold_problems": GSM8K_GOLD_PROBLEMS,
            "gsm8k_self_problems": GSM8K_SELF_PROBLEMS,
            "gsm_gold_weight": GSM_GOLD_WEIGHT, "gsm_self_weight": GSM_SELF_WEIGHT,
            "learning_rate": LEARNING_RATE, "neuron_lr": NEURON_LR,
            "head_lr": HEAD_LR, "logit_chunk_tokens": LOGIT_CHUNK_TOKENS,
            "gdp_chunk": GDP_CHUNK, "save_every_updates": SAVE_EVERY_UPDATES,
            "zero": zero, "val": accuracy(flags), "base_val": accuracy(base),
            "save_dir": SAVE_DIR,
        }
        temp = os.path.join(SAVE_DIR, "config.json.tmp")
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(temp, os.path.join(SAVE_DIR, "config.json"))

    # Save the exact base-equivalent adapter before training, then restore trainable init.
    initial_state = {k: v.detach().clone() for k, v in bridge.state_dict().items()}
    for name, value in bridge.state_dict().items():
        if is_output_weight(name):
            value.zero_()
    weights("bridge.pt")
    write_config(base, 0, zero=True)
    bridge.load_state_dict(initial_state)
    del initial_state
    bridge.load_state_dict(resume_state, strict=True)      # same file on both GPUs
    weights("bridge_progress.pt")
    if rank == 0:
        with open(os.path.join(SAVE_DIR, "training_progress.json"), "w", encoding="utf-8") as f:
            json.dump(resume_meta, f, indent=2)

    gains = list(bridge.gain.parameters())
    head_params = list(bridge.head_adapter.parameters()) if bridge.head_adapter is not None else []
    special_ids = {id(p) for p in gains + head_params}
    other = [p for p in bridge.parameters() if id(p) not in special_ids]
    # Norms, biases and loop scales should not be pulled toward zero.
    no_decay = {id(p) for n, p in bridge.named_parameters()
                if p.ndim < 2 or n.endswith("loop_scale") or n.startswith("lora_scale.")}
    groups = []
    for g, lr in ((other, LEARNING_RATE), (gains, NEURON_LR), (head_params, HEAD_LR)):
        for wd, part in ((WEIGHT_DECAY, [p for p in g if id(p) not in no_decay]),
                         (0.0, [p for p in g if id(p) in no_decay])):
            if part:
                groups.append({"params": part, "lr": lr, "weight_decay": wd})
    opt = torch.optim.AdamW(groups)
    n_local = len(mine)
    accumulation_group = BATCH_SIZE * ACCUM_STEPS
    n_updates = max(1, math.ceil(n_local / accumulation_group))     # per epoch
    total_updates = n_updates * EPOCHS
    start_update = min(start_update, n_updates)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / RESUME_WARMUP) *
        (0.10 + 0.90 * 0.5 * (1.0 + math.cos(
            math.pi * min(s + start_update, total_updates) / total_updates)))
    )
    rng = random.Random(SEED + rank)
    best_score, promoted = sum(accuracy(base).values()) / len(base), False
    for epoch in range(1, EPOCHS + 1):
        order = list(range(n_local))
        rng.shuffle(order)
        epoch_mine = [mine[j] for j in order]
        t_epoch = time.time()
        loss_sum = 0.0

        print(f"      resuming at update {start_update + 1}/{n_updates} "
              f"({n_updates - start_update} left)", flush=True)
        for u in range(start_update, n_updates):
            update_batch = epoch_mine[u * accumulation_group:(u + 1) * accumulation_group]
            opt.zero_grad(set_to_none=True)
            oom_error = None
            try:
                for batch_start in range(0, len(update_batch), BATCH_SIZE):
                    batch = update_batch[batch_start:batch_start + BATCH_SIZE]
                    loss = batch_loss(model, batch, device) * (len(batch) / len(update_batch))
                    (loss * LOSS_SCALE).backward()
                    loss_sum += float(loss.detach())
                    del loss, batch
                    bridge.seen.clear()
            except torch.cuda.OutOfMemoryError as exc:
                oom_error = exc
                opt.zero_grad(set_to_none=True)
                bridge.seen.clear()
                cleanup_cuda_memory(reset_peak=False)

            # All ranks agree whether an OOM happened before anyone reaches gradient sync.
            failed = torch.tensor([1 if oom_error is not None else 0], dtype=torch.int32)
            if world > 1:
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if int(failed.item()):
                raise RuntimeError(
                    f"CUDA OOM during epoch {epoch} update {u + 1}. The last adapter-only "
                    f"checkpoint is {os.path.join(SAVE_DIR, 'bridge_progress.pt')} (saved "
                    f"every {SAVE_EVERY_UPDATES} updates). This fresh-start script does not resume. "
                    "No partial optimizer update was applied."
                ) from oom_error

            grad_parts = []
            for p in params:
                if p.grad is None:
                    grad_parts.append(torch.zeros(p.numel(), dtype=torch.float32))
                else:
                    grad_parts.append(p.grad.detach().reshape(-1).float().cpu())
            grads = torch.cat(grad_parts) / LOSS_SCALE
            del grad_parts
            if world > 1:
                dist.all_reduce(grads)
                grads /= world
            if torch.isfinite(grads).all():
                offset = 0
                for p in params:
                    p.grad = grads[offset:offset + p.numel()].view_as(p).to(device)
                    offset += p.numel()
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                opt.step()
            else:
                print("      [skip] non-finite gradient", flush=True)
            del grads
            sched.step()
            opt.zero_grad(set_to_none=True)
            bridge.seen.clear()

            if u == start_update and torch.cuda.is_available():
                print(f"      peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            completed = u + 1
            done_now = completed - start_update
            if completed % 10 == 0 or done_now == 1:
                remaining = n_updates - completed
                elapsed = time.time() - t_epoch
                eta_min = (elapsed / done_now * remaining) / 60 if remaining else 0.0
                print(f"      epoch {epoch} update {completed}/{n_updates} | loss {loss_sum / done_now:.4f} "
                      f"| ~{eta_min:.0f} min left", flush=True)

            if (u + 1) % SAVE_EVERY_UPDATES == 0 or (u + 1) == n_updates:
                weights("bridge_progress.pt")
                if rank == 0:
                    progress = {
                        "epoch": epoch, "completed_updates": u + 1, "total_updates": n_updates,
                        "mean_loss": loss_sum / done_now, "fresh_start": False,
                        "checkpoint": "bridge_progress.pt", "resumable": False,
                    }
                    temp = os.path.join(SAVE_DIR, "training_progress.json.tmp")
                    with open(temp, "w", encoding="utf-8") as f:
                        json.dump(progress, f, indent=2)
                    os.replace(temp, os.path.join(SAVE_DIR, "training_progress.json"))
                print(f"      [CHECKPOINT] adapter weights saved after update {u + 1}/{n_updates}", flush=True)

        weights(f"bridge_epoch{epoch}.pt")
        weights("bridge_last.pt")
        bridge.seen.clear()
        cleanup_cuda_memory(reset_peak=True)

        print(f"[4/4] Evaluating epoch {epoch} ...", flush=True)
        flags = validate(model, val_mcq, val_gsm, device)
        bridge.seen.clear()
        cleanup_cuda_memory(reset_peak=True)
        score, worse = judge(f"Epoch {epoch}", flags, base)
        drift = math_drift(model, drift_set, device)
        print(f"        math drift {drift:.2f}% of tokens (n={len(drift_set)} solutions)", flush=True)

        if not worse and score > best_score:
            best_score, promoted = score, True
            weights("bridge.pt")
            write_config(flags, epoch, zero=False)
            print(f"      BEST - epoch {epoch} saved as bridge.pt", flush=True)
        else:
            # bridge.pt keeps the previous best (the zero adapter if none qualified).
            print(f"      Epoch {epoch} not promoted: no safe overall improvement. "
                  f"Weights are in bridge_epoch{epoch}.pt.", flush=True)

    what = "trained bridge" if promoted else "base-equivalent zero adapter"
    print(f"[DONE] {what}. Output folder: {SAVE_DIR}", flush=True)
    print("       For interim testing use bridge_progress.pt with the v14 evaluator.", flush=True)
    print(f"       Elapsed: {(time.time() - t_start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    launch(main)