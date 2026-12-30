# DORA — Deep On-Recurrence Adapters

**Small, zero-initialized bridges that adapt a frozen looped 4B model — starting from exactly the base model and learning only a light edit on top.**

DORA adds **20.6M trainable parameters (~0.5% of a 4B model)** to NVIDIA's frozen **Dory 2.0-4B**. The additions are *bridges*: small residual modules placed in and around the model's recurrent block, all with zero-initialized output paths. At initialization the model is mathematically identical to the base model. After one epoch on two Kaggle T4s, the promoted bridge lifts the average of five held-out validation slices from **83.3% to 85.5% (+2.2 points)**, with the largest gains on HellaSwag (+6.2) and WinoGrande (+4.2).

| Model | Trainable params | Average of 5 validation slices | Pooled (n = 1,595) |
|---|---|---|---|
| Base Dory 2.0-4B (frozen) | 0 | 83.3% | 80.6% |
| Base + DORA (`checkpoints/bridge.pt`) | 20,580,075 (~0.5% of 4B) | **85.5% (+2.2 pp)** | **83.2% (+2.6 pp)** |

> **Read the scope of these numbers first.** They come from a single run, a single seed, and relatively small held-out validation slices that were also used to select the checkpoint. They are **not** the canonical benchmark test splits: the HellaSwag and WinoGrande slices are drawn from the tail of the dataset train splits (disjoint from the training rows), and the GSM8K slice is held out from train too. ARC-Challenge went down slightly (−0.7, not statistically significant). See [Results](#results) and [Limitations and caveats](#limitations-and-caveats).
>
> "DORA" is this project's name for its bridge stack; the internal tag in files and configs is `v14`. It is unrelated to DoRA (weight-decomposed LoRA) or other projects named DORA.

---

## The idea

Take a model that is already good at what it does, freeze every base weight, and learn a small set of bridges whose outputs start at zero:

- **Frozen base.** Base weights never change and are never passed to the optimizer.
- **Trained bridges.** 20.6M parameters placed before selected recurrent layers, inside the recurrent layers, and before the frozen LM head.
- **Identity at initialization.** Every bridge adds a residual whose final projection is initialized to zero, so an untrained bridge reproduces the base model exactly.
- **Mostly the same model.** A temperature-scaled KL term keeps the adapted model's full-vocabulary predictions close to the base model's, while task losses nudge the parts that matter. On the GSM8K validation solutions the base model gets right, only **0.91% of solution tokens** change their top-1 prediction.
- **Promotion gate.** A trained epoch is saved as `bridge.pt` only if its average validation score improves and no benchmark is significantly worse (one-sided exact McNemar p < 0.05). If nothing qualifies, `bridge.pt` remains the zero adapter and inference is the untouched base model.

DORA is not a new model or tokenizer. It is a checkpoint (`checkpoints/bridge.pt`, 82.4 MB, 433 tensors) plus the compact PyTorch harness that trains it and runs paired base-vs-bridge evaluations.

---

## How it works

### The frozen base: Dory 2.0-4B

Dory 2.0 is a looped hybrid model: 52 layers divided into an input block, a recurrent block that is applied several times, and an output block.

```
input tokens → embed_tokens
             → input block      (layers  0–13, run once)
             → recurrent block  (layers 14–37, run 4 times)
             → output block     (layers 38–51, run once)
             → norm_f → HeadAdapter → frozen LM head
```

The 24 recurrent layers contain 11 GDP linear-attention layers, 10 MLP layers, and 3 full-attention layers. Between loops the base model uses learned loop conditioning, a loop seam, and a state-update path (all frozen base weights). The base model's hidden size is 3,072, MLP width 12,288, vocabulary 131,072 tokens, context up to 262,144, with 4 recurrent loops used for this training and evaluation.

The compact loader and forward pass in this repo follow NVIDIA NeMo Automodel's Dory2 implementation, rewritten in plain PyTorch (no Triton kernels) so training and evaluation fit on two 16 GB T4s.

### The bridge stack

All bridges are additive residual paths computed in FP32 on top of the frozen FP16 base. One forward pass with 4 loops makes **131 calls** to the bridge modules in the table below (plus the LoRA and neuron-gain operations applied inside the layers, and one call to the head adapter).

| Module (`state_dict` prefix) | Where it acts | What it adds | Zero at init | Params |
|---|---|---|---|---:|
| **Self bridges** (`blocks.*`) | before recurrent layers **14, 19, 25, 31, 37**, on all 4 loops (20 calls) | gated residual MLP, width 128; gate width 48; per-loop scale | `fc2` weight & bias | 4,716,665 |
| **Loop bridges** (`loop.*`) | same 5 positions, only on loops 1–3 when the previous-loop state exists (15 calls) | self bridge whose MLP input also receives the same position's hidden state from the previous loop (width 128) | `fc2` weight & bias | 6,714,105 |
| **Expert adapters** (`expert.*`) | before **every** recurrent layer, on all 4 loops (96 calls) | gated SwiGLU residual, width 32; sigmoid router; per-loop scale | `down_proj` weight & bias | 7,372,920 |
| **Neuron gains** (`gain.*`) | inside the 10 recurrent MLP layers (layers 15, 17, 20, 22, 24, 27, 29, 31, 34, 36), per loop | per-neuron multiplier `1 + gain[loop]` on the squared-ReLU activations | `gain` | 491,520 |
| **Layer LoRA** (`lora_down.*`, `lora_up.*`, `lora_scale.*`) | parallel path beside the mixer in all 24 recurrent layers, per loop | rank-8 adapter on the layer's modulated normalized input, added before the layer's loop gate | `lora_up` | 1,180,416 |
| **Head adapter** (`head_adapter.*`) | once, after `norm_f` and before the frozen LM head | rank-16 GELU residual with scale 0.25 | `up` | 104,449 |
| **Total** | | | | **20,580,075** |

The bridge positions are five evenly spaced fractional positions over the 24 recurrent layers: `[0.0, 0.24, 0.49, 0.74, 0.99]` → layers `[14, 19, 25, 31, 37]`.

With `rms(h) = sqrt(mean(h²) + 1e-4)`, `LN = LayerNorm`, and a per-loop learnable scale `sℓ`:

```
SelfBridge(h, ℓ) = h + sℓ · σ(gate(LN(h))) · fc2(GELU(fc1(LN(h)))) · rms(h)
LoopBridge(h, ℓ) = h + sℓ · σ(gate(LN(h))) · fc2(GELU(fc1(LN(h)) + fc_prev(LN(prev)))) · rms(h)
Expert(h, ℓ)     = h + 0.25 · route(LN(h)) · down_proj(SiLU(gate_proj(LN(h))) ⊙ value_proj(LN(h))) · rms(h)
HeadAdapter(h)   = h + 0.25 · up(GELU(down(LN(h)))) · rms(h)
```

- `prev` in `LoopBridge` is the same position's hidden state from the previous loop. Self and loop bridges use a per-loop scale initialized to 1; experts use a per-loop scale initialized to 0.25; the head adapter has a learnable scalar scale initialized to 0.25.
- LoRA adds `(x @ lora_down) @ (lora_up · lora_scale[ℓ])` to each recurrent layer's mixer output, where `x` is the layer's modulated normalized input. `lora_down` is initialized randomly, `lora_up` to zero.
- Neuron gains multiply the MLP activation: `relu(up_proj(x))² · (1 + gain[ℓ])`, with `gain` initialized to zero.

### Why initializing at zero matters

The following tensors are initialized to zero:

```
blocks.*.fc2.{weight,bias}    loop.*.fc2.{weight,bias}
expert.*.down_proj.{weight,bias}
head_adapter.up.weight        lora_up.*        gain.*
```

Every bridge output is therefore multiplied by an exactly zero tensor at step 0, so the forward pass is the base model. The trainer first writes this base-equivalent zero adapter (`zero: true` in `config.json`), trains the bridge parameters, and overwrites `bridge.pt` with trained weights only if the validation gate passes. The released checkpoint is the promoted trained bridge: `config.json` has `"zero": false`, `"best_epoch": 1`, and all 103 zero-initialized output tensors are non-zero.

---

## Results

The table below compares the base model and the promoted DORA bridge on the same paired validation slices. These are the numbers printed by the trainer's final validation (saved in `results/epoch1_validation.txt`).

| Benchmark | n | Base | + DORA | Δ (pp) | Fixed | Broke | Two-sided McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 299 | 91.3% | 90.6% | −0.7 | 1 | 3 | 0.625 |
| HellaSwag | 400 | 78.8% | 85.0% | +6.2 | 35 | 10 | 0.00025 |
| WinoGrande | 400 | 83.8% | 88.0% | +4.2 | 20 | 3 | 0.00049 |
| MMLU | 400 | 67.8% | 68.0% | +0.3 | 11 | 10 | 1.00 |
| GSM8K | 96 | 94.8% | 95.8% | +1.0 | 2 | 1 | 1.00 |
| **Average (macro)** | — | **83.3%** | **85.5%** | **+2.2** | — | — | — |
| **Pooled** | **1,595** | **80.6%** | **83.2%** | **+2.6** | **69** | **27** | **2.1 × 10⁻⁵** |

- **Fixed** = base wrong, DORA right. **Broke** = base right, DORA wrong. The p-values are two-sided exact McNemar tests on the discordant pairs (computed from the fixed/broke counts; the trainer's promotion gate used the one-sided version). The pooled row treats all 1,595 questions as one set.
- The **average** row is the unweighted mean of the five benchmark accuracies (83.27% → 85.49%), which is the quantity the trainer gates on.
- **Where the gain is:** HellaSwag (+6.2, p ≈ 0.00025) and WinoGrande (+4.2, p ≈ 0.00049) account for almost all of the improvement. MMLU (+0.3 on 400 questions) and GSM8K (+1.0 on 96 questions) are within noise. ARC-Challenge slipped by 0.7 points (1 fixed, 3 broke); that was not statistically significant, so the promotion gate did not reject the checkpoint.
- **Math drift:** on the 91 GSM8K validation problems the base model solved correctly, **0.91% of solution tokens** changed their top-1 next-token choice when the bridge was enabled.

### What exactly was measured

All five slices are held out from gradient updates, but they were also used to decide which checkpoint is promoted, and they are not the canonical test sets:

| Benchmark | Validation slice | n |
|---|---|---:|
| ARC-Challenge | `allenai/ai2_arc` ARC-Challenge **validation** split (the whole split; 400 were requested) | 299 |
| HellaSwag | **tail of the shuffled train split**, after the 600 rows used for training (seeded shuffle, seed 42 + 11) | 400 |
| WinoGrande | **tail of the shuffled train split**, after the 600 rows used for training (seeded shuffle, seed 42 + 11) | 400 |
| MMLU | `cais/mmlu` all **validation** split, seeded sample of 400 | 400 |
| GSM8K | 96 problems held out from the seeded draw of 1,096 `main/train` rows (the other 1,000 are the gold and self-distillation pools) | 96 |

- MCQ benchmarks are scored with plain letter choice at the answer position in one forward pass (no option-rotation voting). GSM8K uses greedy generation up to 700 new tokens with the chain-of-thought instruction; the answer is the number after `####` (or the last number if that marker is missing), compared with the gold answer.
- HellaSwag and WinoGrande validation slices come from the original train splits. They are disjoint from the rows used for training, but they are not canonical validation/test sets; size and sampling make these estimates noisier and not directly comparable to published leaderboard numbers.
- The paired per-question correctness flags from the training-time validation were not saved, so this repo ships the trainer's validation summary (`results/epoch1_validation.txt`) and the cleaned resumed-leg transcript (`results/epoch1_resume_log.txt`), not per-question flags.
- The separate evaluator `eval_base_vs_bridge.py` is written for the canonical splits (ARC-Challenge test, MMLU test, HellaSwag validation, WinoGrande validation, GSM8K test), with optional rotated-option voting and JSON/TXT reports. **That full evaluation was not run for this release, and no full-suite results are claimed here.**

---

## Training

### Data mix

| Source | Training rows | Validation slice |
|---|---|---|
| GSM8K (`openai/gsm8k`, `main/train`) | 600 ground-truth rationales + 379 verified base-model self-solutions | 96 held-out problems |
| ARC-Challenge (`allenai/ai2_arc`) | 600 from `ARC-Challenge/train` | 299 (`validation`) |
| HellaSwag (`Rowan/hellaswag`) | 600 from `train` | 400 from `train` tail |
| WinoGrande (`allenai/winogrande`, `winogrande_xl`) | 600 from `train` | 400 from `train` tail |
| MMLU (`cais/mmlu`, `all`) | 600 from `auxiliary_train` | 400 (`validation`) |

- The 400 GSM8K self-distillation problems are a further slice of the same seeded 1,096-row draw. The base model generated greedy solutions for them with no gradients; **379 finished and had the correct final answer**, and those became `gsm8k_self` rows. They are cached in `data/solutions_loops4.json` and were reused in the resumed training session instead of being generated again.
- **3,378 training rows** after applying the 384-token cap and trimming to an even count for the two GPU shards. 54 rows exceeded the cap and were shortened to an answer prefix or dropped; total tokens went from 624,306 to 620,471. In the resumed leg, calculator annotations (`<<...>>`) were stripped from gold GSM8K rationales before tokenizing.
- Training rows are shuffled with seed 42 and split alternately between the two GPU workers.

### Objective

Let `s` be the bridge model's logits and `t` the frozen base model's logits at the scored positions, and define the temperature-scaled distillation term

```
KL_T(s, t) = T² · KL( softmax(t / T) ‖ softmax(s / T) ),   T = 2
```

- **GSM8K** (all answer tokens): `w · ( CE(s, y) + 1.5 · KL_T(s, t) )`, with `w = 3` for gold rationales and `w = 2` for self-distilled solutions.
- **MCQ** (answer position): `CE(letter_scores(s), y_letter) + 0.5 · KL_T(s, t)`. `letter_scores` sums the log-probability mass of all tokenizations of each option letter (A, B, …) before the cross-entropy over choices.
- Base hidden states at scored positions are computed once with the frozen base model and cached on CPU; the teacher logits `t` are projected from those cached states through the frozen LM head. Logits are projected in chunks of 16 tokens, with gradient checkpointing, so full-vocabulary KL never materializes a full `[sequence, 131k]` matrix at once.

### Optimization and hardware

| Setting | Value |
|---|---|
| Hardware | Kaggle notebook, 2 × NVIDIA T4 (16 GB each), Internet on |
| Base precision | FP16 weights, loaded shard-by-shard on CPU first, then transferred |
| Bridge precision | FP32 |
| Loops | 4 |
| Sequence cap | 384 tokens (max MCQ length 320, GSM max length 2,048 before capping) |
| Batch | 1 example per microbatch, 4 gradient-accumulation steps, 2 GPU workers → 8 examples per update |
| Updates | 423 per epoch (1,689 examples per GPU → `ceil(1689 / 4) = 423`); 1 epoch |
| Optimizer | AdamW; weight decay 0.01 (no decay on norms, biases, or loop/LoRA scales in the resumed leg) |
| Learning rates | 2e-4 for most bridge parameters, 2e-4 for neuron gains, 5e-5 for the head adapter |
| Schedule | cosine decay to 10% of peak with 20 warmup updates (fresh schedule); gradient norm clip 1.0 |
| Loss scale | 1024 backward scale, FP32 unscaled gradient all-reduce |
| Parallelism | one worker process per GPU, each holding a full FP16 model copy; flattened FP32 gradients are all-reduced on CPU with the `gloo` backend and averaged; weights stay synchronized |
| Memory | 10.68 GiB peak GPU memory; startup preflight requires ≥ 12.5 GiB free per T4 |
| Seed | 42 |

- The frozen base has `requires_grad = False`; the only optimizer parameters are the 20,580,075 bridge parameters.
- Adapter-only checkpoints are saved every 5 updates (`bridge_progress.pt` + `training_progress.json`). No optimizer state is saved during epoch 1.
- **Promotion gate:** after the epoch, base and bridge are scored on the same five validation slices. A benchmark counts as clearly worse if the one-sided exact McNemar test on fixes vs. breaks gives p < 0.05 in the harmful direction (more breaks than fixes). The epoch is promoted to `bridge.pt` only when no benchmark is clearly worse and the five-benchmark average strictly exceeds the base average. In this run the average improved 83.3% → 85.5% and no benchmark tripped the harm test, so epoch 1 was promoted.

### How the reported epoch was actually run

The reported epoch-1 result was completed in two Kaggle sessions, not one uninterrupted run:

1. **Fresh leg** — `train_epoch1.py`: started from zero-initialized bridges and ran updates **1–335**, saving the adapter-only `bridge_progress.pt`, `training_progress.json`, `config.json`, and `solutions_loops4.json` every 5 updates. Wall time of this leg was not recorded in the retained outputs.
2. **Resume leg** — `train_epoch1_resume.py`: loaded the update-335 bridge weights from the added input, rebuilt the data (reusing the 379 cached base solutions), restarted AdamW with a 10-update learning-rate ramp while keeping the global cosine step, and completed updates **336–423**. This leg took **328.4 minutes** and peaked at **10.68 GiB**.

The two legs differ slightly in preprocessing: the resumed script strips `<<...>>` calculator notes from gold rationales, caps over-length GSM rows with prefix truncation (or drops them), and uses `LOGIT_CHUNK_TOKENS = 16`; the fresh script uses head+tail trimming and `LOGIT_CHUNK_TOKENS = 1`. The shipped `checkpoints/config.json` reflects the resumed leg (`fresh_start: false`, `resumed_from_update: 335`, `logit_chunk_tokens: 16`). The `mean_loss` in `training_progress.json` (0.7965) is the mean over the **88 resumed updates only**, not the full 423-update epoch.

The two epoch-1 training scripts in this repo are the ones that ran, with account-specific Kaggle paths removed from the resume script's default `RESUME_DIR`. Other defaults (such as `SAVE_DIR`) are left as they were used in the Kaggle sessions; edit them for your own run. The evaluator and epoch-2 scripts are included for completeness but were not part of the reported run.

---

## Repository layout

```
.
├── README.md
├── LICENSE                       Apache-2.0 (code and documentation)
├── LICENSE.OpenMDW-1.1           base-model license text
├── NOTICE                        attribution and third-party notices
├── requirements.txt
├── train_epoch1.py               fresh-start epoch-1 trainer (updates 1–335 of the reported run)
├── train_epoch1_resume.py        weights-only resume trainer (updates 336–423)
├── train_epoch2.py               experimental epoch-2 trainer (included, not run)
├── eval_base_vs_bridge.py        paired base-vs-bridge evaluator on canonical splits (not run for this release)
├── eval_epoch2.py                experimental evaluator for epoch-2 checkpoints (not run)
├── checkpoints/
│   ├── bridge.pt                 promoted epoch-1 bridge: 20,580,075 params, 433 tensors (82.4 MB)
│   ├── config.json               bridge architecture, hyperparameters, validation scores
│   ├── training_progress.json    completion record (423/423 updates)
│   └── SHA256SUMS                checksums for the three files above
├── data/
│   ├── solutions_loops4.json     379 verified base-model GSM8K solutions used for self-distillation
│   └── hf_sources.json           Hugging Face repos and commit hashes resolved by the run
└── results/
    ├── epoch1_validation.txt     base vs. bridge validation summary (trainer output)
    └── epoch1_resume_log.txt     cleaned transcript of the resumed leg (not the raw log)
```

Checksums of the checkpoint files:

```
79124f8ceca7838633bc21e4fa9d8ced0f3040eeaab989fdcb0a5054e82e817a  checkpoints/bridge.pt
aa6cc8458147b880e8819344ebe76176a371f68eebc99ffe3e69b085da74aa4b  checkpoints/config.json
3e5a0e9a9c25a121ef94b94dc4092af0422be39b959cfcd629a4cf1c0cc1f4c8  checkpoints/training_progress.json
```

---

## Usage

### Requirements

- Two 16 GB GPUs (Kaggle **GPU T4 ×2**) and Internet access, as used for the reported run. The launcher falls back to one process on a single GPU, but that path was not benchmarked.
- Packages in `requirements.txt`: `torch>=2.5`, `transformers>=4.48`, `safetensors>=0.4`, `datasets>=2.19`, `huggingface_hub>=0.24`. The reported run used Kaggle's Python 3.13 image.
- Hugging Face access to `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (downloaded on first run; accept its license on Hugging Face if prompted) and the five benchmark datasets. Enough disk for the base model shards and outputs.

Every script is self-contained and configured by the block at the top. They were written to be pasted whole into **one Kaggle notebook cell**; the `launch()` helper writes the cell to a runner file and spawns one worker per GPU with `CUDA_VISIBLE_DEVICES`. They also work as ordinary Python scripts where `__file__` exists. All paths default to `/kaggle/...`; change them if you run elsewhere.

### Train epoch 1 from scratch

1. On Kaggle, create a notebook with **GPU T4 ×2** and **Internet** enabled.
2. Optionally copy `data/solutions_loops4.json` into your training output folder to reuse the 379 cached base-model GSM8K solutions instead of generating them again (about 400 solves). The fresh script looks for it in `SAVE_DIR` or `SOLUTION_CACHE_DIR`.
3. Edit the top of `train_epoch1.py`: set `SAVE_DIR` to a writable folder you want to use (for example `/kaggle/working/dora_epoch1`).
4. Paste the whole file into one cell and run it. The script clears old adapter outputs in `SAVE_DIR`, checks free VRAM, loads the base model, builds the data, caches base hidden states, trains, validates, and writes `bridge.pt` (promoted trained bridge, or the zero adapter if the gate fails), `bridge_epoch1.pt`, `bridge_last.pt`, `bridge_progress.pt`, `config.json`, and `training_progress.json` into `SAVE_DIR`.

The fresh script is an all-in-one trainer; at Kaggle session limits it may not finish 423 updates in one session. The next subsection shows the resume path used for the reported run.

### Resume / finish epoch 1

`train_epoch1_resume.py` is the weights-only resume path:

1. Add the previous notebook's output as notebook input (it appears under `/kaggle/input/...`).
2. Edit `RESUME_DIR` to the folder that contains the previous `bridge_progress.pt` and `training_progress.json` (the script also searches `/kaggle/input/**/bridge_progress.pt`), and set `SAVE_DIR` to your new writable output folder (the shipped default is `/kaggle/working/stitched_bridge_v14_resumed`). If that previous folder also contains `solutions_loops4.json`, the script copies it into `SAVE_DIR` and reuses it rather than re-solving the 400 GSM8K problems.
3. Run the whole file in one cell. It loads the adapter weights from `RESUME_DIR`, reuses `solutions_loops4.json`, restarts the optimizer with a 10-update learning-rate ramp, and runs only the remaining updates. It writes the final `bridge.pt` (promoted or zero), `bridge_epoch1.pt`, `bridge_last.pt`, `config.json`, and `training_progress.json` to `SAVE_DIR`.

This is the script that completed the reported epoch (updates 336–423). Optimizer state is not carried across legs; the resumed AdamW starts fresh.

### Evaluate base vs. bridge

`eval_base_vs_bridge.py` evaluates the frozen base model and the bridge on the same deterministic samples from the canonical splits and writes reports:

1. Make a **writable** folder (for example `/kaggle/working/dora_ckpt`) and copy `checkpoints/bridge.pt` and `checkpoints/config.json` into it. The evaluator reads `config.json` and the checkpoint from its `SAVE_DIR`, and writes its reports there too (the `save_dir` string inside `config.json` is only a record and is not used).
2. In `eval_base_vs_bridge.py`, set `SAVE_DIR = "/kaggle/working/dora_ckpt"`. Leave `BRIDGE_FILE = "AUTO"`: because `config.json` has `"zero": false`, `AUTO` selects `bridge.pt`. You can also set `BRIDGE_FILE = "bridge.pt"` explicitly.
3. Paste the file into one cell on a T4 ×2 notebook and run it. It prints base, bridge, and paired statistics and writes `v14_eval_bridge_report.json` (per-question results and summary) and `v14_eval_bridge_report.txt` to `SAVE_DIR`.

Default evaluation sizes are large: MMLU 1,000, ARC-Challenge 1,172 (full test split), HellaSwag 1,000, WinoGrande 1,267 (full validation split), GSM8K 200, with `MCQ_VOTING = True` (averages scores over rotated option orders, roughly 4× the MCQ cost). For a quick smoke test set `QUICK_TEST = True` (12 examples per benchmark), reduce the `*_N` values, or set `MCQ_VOTING = False`. `EVAL_LOOPS` can evaluate fewer loops than the trained 4; `BRIDGES_ON_MATH = False` runs GSM8K with the base model only. **The full default evaluation was not run for this release.**

### Epoch 2 (experimental, not run)

`train_epoch2.py` and `eval_epoch2.py` are included for completeness but were never executed for these results, and no epoch-2 numbers are reported:

- `train_epoch2.py` expects the epoch-1 output (`bridge_epoch1.pt`, `config.json`, `solutions_loops4.json`) under `/kaggle/input`, uses `BASE_COUNTS` from the epoch-1 log instead of re-evaluating the base model, halves the learning rate with a fresh warmup, saves `bridge_progress.pt` and `train_state_epoch2.pt` while training, stops after 9.5 hours if needed, and writes `bridge_epoch2.pt` / `bridge_last.pt` (plus `bridge.pt` if promoted).
- `eval_epoch2.py` locates `bridge_epoch2.pt` under `/kaggle/input` or `SAVE_DIR`, keeps inputs read-only, and writes its reports to `REPORT_DIR` (`/kaggle/working/v14_eval_epoch2`).

Treat both as experimental starting points.

### Loading the checkpoint in your own script

The evaluator is the supported entry point; this is the minimal loading sketch it uses (needs a GPU and the downloaded base model):

```python
import importlib.util, json, torch

spec = importlib.util.spec_from_file_location("dora", "eval_base_vs_bridge.py")
dora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dora)

dora.COMPUTE_DTYPE = "float16"     # read by load_dory
dora.NUM_LOOPS = 4
device = torch.device("cuda:0")

model_path = dora.fetch_model()
dora.load_tokenizer(model_path)
model = dora.load_dory(model_path, device)      # frozen base, eval mode

cfg = json.load(open("checkpoints/config.json"))
bridge = dora.Bridges(model.c, cfg["variant"], cfg["positions"], cfg["bridge_hidden"],
                      cfg["gate_hidden"], cfg["lora_rank"], cfg["expert_hidden"],
                      cfg["head_rank"]).to(device).float().eval()
state = torch.load("checkpoints/bridge.pt", map_location="cpu", weights_only=True)
bridge.load_state_dict(state, strict=True)      # all 433 tensors loaded strictly
model.bridge = bridge
```

Setting `model.bridge = None` gives the untouched base model for comparison. `eval_base_vs_bridge.py` contains the full scoring, generation, and reporting code.

---

## Limitations and caveats

- **Single run, single seed.** One epoch (423 updates) with seed 42, no seed sweep and no error bars across runs. The result may not reproduce exactly on other hardware or library versions.
- **Validation slices, not test sets.** The five slices total 1,595 questions. HellaSwag and WinoGrande use tail subsets of train splits, and GSM8K uses a held-out slice of train; all five were used for checkpoint promotion, so they are not clean test estimates. The full canonical evaluator run is left to the user.
- **Modest statistical evidence outside two benchmarks.** Only HellaSwag and WinoGrande show clear gains. MMLU and GSM8K changes are small and noisy; ARC-Challenge moved in the wrong direction (−0.7, 1 fixed vs. 3 broke, not significant). Do not read the +2.2 average as a guarantee of improvement on every task.
- **Tiny GSM8K validation set.** 96 problems, 91 base-correct → 92 bridge-correct (2 fixed, 1 broke). Math drift is reported on those 91 base-correct solutions only.
- **Two-leg training.** The reported epoch was completed by a fresh leg plus a weights-only resumed leg (optimizer restarted, 10-update LR ramp, small preprocessing differences between legs). A single uninterrupted 423-update run has not been verified end to end, and the fresh leg's duration is not recorded.
- **No epoch-2 results.** `train_epoch2.py` and `eval_epoch2.py` are untested extras.
- **Not a production inference stack.** The compact plain-PyTorch Dory 2 implementation (chunked GDP recurrence, no Triton kernels) is built for research on two T4s. It is not optimized for latency, throughput, batching, or long contexts; no inference-speed or long-context claims are made. Only 4-loop evaluation was run.
- **Checkpoint scope.** `checkpoints/bridge.pt` only works with the exact base model, bridge configuration (`config.json`), and 4-loop setup described here. It is not a standalone model.
- **Resume script defaults and Kaggle paths.** Scripts contain `/kaggle/...` defaults from the runs; point `SAVE_DIR` at a writable folder containing the checkpoint files and adjust `RESUME_DIR` if you train. The evaluator's default `SAVE_DIR` is the original training output path, not a local `checkpoints/` folder.

---

## Credits, licenses, and data

- **Code and documentation:** Apache License 2.0 (`LICENSE`), Copyright 2026 DORA contributors. The compact Dory 2.0 model, bridge, training, and evaluation code is adapted from NVIDIA NeMo Automodel's Dory2 implementation, Copyright (c) 2026 NVIDIA CORPORATION, licensed under Apache-2.0. See `NOTICE` for details of changes.
- **Base model:** [NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), developed by NVIDIA and governed by the **OpenMDW License Agreement, version 1.1** (a copy is included as `LICENSE.OpenMDW-1.1`; see also <https://openmdw.ai/license/1-1/>). Base model weights are **not** redistributed in this repository; they are downloaded from Hugging Face at run time. The trained adapter checkpoint `checkpoints/bridge.pt` is provided for use with the base model consistently with the base model's license. This is an independent project and is not an official NVIDIA release.
- **Datasets:** GSM8K (openai/gsm8k, MIT), AI2 ARC (allenai/ai2_arc), HellaSwag (Rowan/hellaswag), WinoGrande (allenai/winogrande), and MMLU (cais/mmlu) remain subject to their own licenses and terms; see the dataset cards and `data/hf_sources.json` for the exact repositories and commit hashes resolved during the run. `data/solutions_loops4.json` contains model-generated solutions for GSM8K problems and is included only to make the training run reproducible.
- **Notebook execution:** the reported training ran on Kaggle Notebooks (GPU T4 ×2). `results/epoch1_resume_log.txt` is a curated transcript: progress bars, duplicate worker output, warnings, and account-identifying paths were removed. The raw notebook export is not included.
