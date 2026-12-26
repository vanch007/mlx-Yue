# mlx-Yue

Native Apple Silicon (MLX) port for [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) music generation and audio transcription.

[![GitHub](https://img.shields.io/badge/GitHub-vanch007%2Fmlx--Yue-blue?logo=github)](https://github.com/vanch007/mlx-Yue)
[![Demo](https://img.shields.io/badge/%F0%9F%8E%A7%20Demo-Audio%20Showcase-orange)](https://vanch007.github.io/mlx-Yue/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-vanch007%2Fmlx--Yue2--3B-yellow)](https://huggingface.co/vanch007/mlx-Yue2-3B)
[![Platform](https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon-lightgrey?logo=apple)](https://github.com/vanch007/mlx-Yue)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**mlx-Yue** brings the state-of-the-art YuE2-3B music foundation model natively to Apple Silicon via Apple's [MLX](https://github.com/ml-explore/mlx) framework. It features an end-to-end Torch-free inference pipeline, optimized Metal SDPA kernels, 8-bit AR quantization for faster generation, and the full suite of creation, transcription, and cover workflows.

Pre-converted model weights (BF16 & 8-bit quantized) are available on Hugging Face:
👉 **[vanch007/mlx-Yue2-3B](https://huggingface.co/vanch007/mlx-Yue2-3B)**

Interactive Audio Showcase (Official Demos vs 32-Step Standard vs 8-Step Fast Mode):
👉 **[https://vanch007.github.io/mlx-Yue/](https://vanch007.github.io/mlx-Yue/)**

Featuring 15 complete songs evaluated across 6 languages and 5 generation modes. Includes side-by-side listening comparison between official demo references, 32-step standard mode, and 8-step ultra-fast mode (<1.0 RTF, faster-than-realtime generation on Apple Silicon). See the full [Benchmark Report](reports/official-fullsong/REPORT.zh-CN.md).

---

## 25-Second Audio Demo (Hear It First)

[![mlx-Yue 25.6s Mozart K.331 4-Act Genre-Flip Demo — Classical Piano to Heavy Metal (0.39 RTF), Drift Phonk (0.50 RTF), and 1950s Motown Soul (0.39 RTF)](docs/assets/mlx_yue_demo_poster.jpg)](docs/assets/mlx_yue_mozart_demo_25s.mp4)

- **Click the poster above** to play the 25.6s 1280×720 H.264/AAC demo (`docs/assets/mlx_yue_mozart_demo_25s.mp4`, **100% Public Domain** Mozart *Rondo Alla Turca* K. 331, live M3 Max 128 GB output with `--precision 8bit --steps 8 --compiled-decode --instrumental`, loudness-matched `-14 LUFS`, 48 kHz stereo, `0 PyTorch`):
  - **0:00.0–0:03.8** — **BEFORE**: Dry solo piano source melody (`149` notes + `29` chords, `K:Am`, locked across all three flips)
  - **0:03.8–0:11.2** — **FLIP 1 (155 BPM Symphonic Heavy Metal)**: **25.4 s track in 9.96 s** (`0.39 RTF` / `2.55×` real-time, `122.2 tok/s`, `8.95 GiB` footprint)
  - **0:11.2–0:17.6** — **FLIP 2 (145 BPM Drift Phonk Drop)**: **27.1 s track in 13.66 s** (`0.50 RTF` / `1.98×` real-time, `85.3 tok/s`, `9.38 GiB` footprint, cuts right into the 808 drop)
  - **0:17.6–0:25.6** — **FLIP 3 (1950s Motown Brass Soul)**: **31.7 s track in 12.43 s** (`0.39 RTF` / `2.55×` real-time, `123.0 tok/s`, `9.04 GiB` footprint)
- Prefer interactive 3-way A/B listening (Official vs 32-step vs 8-step)? Open the **[Live Audio Showcase →](https://vanch007.github.io/mlx-Yue/)**

---

## Key Highlights

- 🍎 **Native Apple Silicon Architecture**: Autoregressive (AR) planning, acoustic flow matching (NAR), and high-fidelity FP32 Oobleck VAE decoder all execute directly in MLX without PyTorch runtime dependencies.
- ⚡ **8-Bit AR Quantization**: Supports 8-bit quantization on AR linear layers, reducing memory footprint by ~40% (4.33 GB → 2.66 GB) and boosting AR token generation from ~59 tokens/s to ~83 tokens/s on M3 Max.
- 🎼 **All Five Generation Modes Supported**:
  1. **Full + Generated Score**: Fully automated song writing, score planning, and 48kHz audio generation from text prompt & lyrics.
  2. **Full + Supplied ABC Score**: Compose songs conditioned on user-supplied ABC notation.
  3. **Melody + Generated Score**: Automatic lead-sheet generation and vocal/melody arrangement.
  4. **Melody + Supplied ABC Score**: Condition acoustic synthesis on an exact melody line.
  5. **Off (Direct Generation)**: Generate music from style and lyrics without a symbolic score. This mode can include vocals; it is not an instrumental-only switch.
- 🎙️ **Full Audio Transcription & Cover Chain**:
  - Native SheetSage2 + MERT2 music transcription in MLX (Audio → ABC notation / MIDI / LAB).
  - Multi-window stitching supporting arbitrarily long source tracks.
  - End-to-end **Cover** pipeline: Transcribe source audio → extract melody/structure → re-synthesize with new styles.
- 🎛️ **RealAudio Tokenizer v4 & NAR LoRA Reconstruction**:
  - Native MLX MERT2 Layer-20 feature extraction + 8-layer Transformer Tokenizer Head (24kHz audio → 25Hz semantic codes).
  - Memory-safe NAR LoRA injection & exact reversible restoration for real-audio re-synthesis without modifying base model weights.
  - End-to-end command-line toolkit: `mlx-yue realaudio {tokenize, reconstruct, compare, convert}`.
- 🚀 **Metal Performance Shaders (MPS / Steel) Optimization**:
  - Leverages MLX Steel SDPA with FP32 accumulator on Apple Silicon to maximize memory bandwidth and GPU compute utilization.
  - Same-input full acoustic synthesis accelerated from **363.09 s to 186.94 s** (1.94× speedup) with bit-identical latent representations.
- 🛡️ **Intelligent Resource Guard**: Real-time memory watchdog enforcing a sampled 16 GiB process budget to prevent swap thrashing and out-of-memory crashes on Apple Silicon unified memory.

---

## Requirements

- **Apple Silicon Mac** (M1/M2/M3/M4/M5 series). Tested on M3 Max (128 GB) & M5 Air (32 GB).
- **macOS 14.2+** for M1–M4; **macOS 26.2+** for M5. Use native arm64 Python, not Rosetta. The macOS 15.7.7 / M3 Ultra platform gate has regression coverage; physical tests by this project used M3 Max and M5 Air.
- **Python 3.12** and [uv](https://docs.astral.sh/uv/) package manager.
- `ffmpeg` (required if running audio transcription / cover features).

---

## Quick Start

### 1. Installation

Clone this repository and create the isolated MLX environment:

```bash
git clone https://github.com/vanch007/mlx-Yue.git
cd mlx-Yue

# Install dependencies (frozen lockfile, Torch-free native runtime)
uv sync --frozen --no-dev
source .venv/bin/activate
export MLX_ENABLE_TF32=0
```

For transcription and cover, add the optional audio tools:

```bash
uv sync --frozen --no-dev --extra transcription
```

PyTorch is only used by development/reference tests. Generation and transcription
installations above are Torch-free. Avoid plain `uv sync` for production: it also
installs the development group. After updating the checkout, repeat the same sync
command and run `mlx-yue doctor`.

Dependency pins and platform fixes responding to the M3 Ultra community benchmark
are documented in [the verification report](reports/x-feedback-20260915/REPORT.md).
To repeat the known-vulnerability check (network access required):

```bash
python tools/audit_dependencies.py --profile runtime --output outputs/dependency-audit
# Other profiles: transcription, dev (includes transcription and test dependencies)
```

This checks the selected locked dependency graph on your platform against the
current PyPI advisory database. It is not a malware scan or a guarantee against
unknown vulnerabilities. Historical `oracle/requirements.txt` pins preserve old
numerical experiments and are not the recommended installation environment.

---

### 2. Model Weights

#### Option A: Download Pre-converted Weights from Hugging Face (Recommended)

Pre-converted weights (including both generator and 48kHz FP32 Oobleck VAE) are hosted at **[vanch007/mlx-Yue2-3B](https://huggingface.co/vanch007/mlx-Yue2-3B)**:

```bash
# Download complete model weights to models/mlx-Yue2-3B
python -c '
from huggingface_hub import snapshot_download
snapshot_download(repo_id="vanch007/mlx-Yue2-3B", local_dir="models/mlx-Yue2-3B")
'
```

The pre-converted repository contains everything needed for inference:
- `ar-bf16.safetensors` & `ar-8bit.safetensors` (Autoregressive models)
- `nar-bf16.safetensors` (Acoustic Flow-Matching NAR model)
- `vae/` (`model.safetensors`, `config.json` - 48kHz FP32 Oobleck VAE decoder)
- `qwen.tiktoken` & model configs

The download combines the generator, VAE, and Hub metadata in one directory.
The generator checks its file tree against `conversion.json`, so give it a
dedicated directory. Keep the snapshot intact and prepare two runtime directories
on the same filesystem. The following uses hardlinks to avoid copying weights.
Run it in the repository root with fresh `models/converted` and `models/vae`
destinations.

```bash
python - <<'PY'
import json
from pathlib import Path

snapshot = Path("models/mlx-Yue2-3B").resolve(strict=True)
generator = Path("models/converted")
vae = Path("models/vae")
manifest = json.loads((snapshot / "conversion.json").read_text(encoding="utf-8"))
names = [*manifest["files"], "conversion.json"]
if (snapshot / "README.md").is_file():
    names.append("README.md")

files = []
for name in names:
    relative = Path(name)
    source = (snapshot / relative).resolve(strict=True)
    if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(snapshot):
        raise ValueError(f"Invalid generator file path: {name}")
    files.append((source, generator / relative))

vae_source = snapshot / "vae"
for name in ("config.json", "model.safetensors", "weights_manifest.json"):
    if not (vae_source / name).is_file():
        raise FileNotFoundError(vae_source / name)
for source in sorted(vae_source.rglob("*")):
    if source.is_file():
        files.append((source, vae / source.relative_to(vae_source)))

for directory in (generator, vae):
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
generator.mkdir()
vae.mkdir()
for source, target in files:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.hardlink_to(source)
PY

export LYRA_VAE="$PWD/models/vae"
mlx-yue doctor --model models/converted --vae "$LYRA_VAE" --verify-hashes
```

Continue to the quickstart after Doctor reports a pass for both the generator and
VAE. Hardlinks share file contents with the snapshot, so treat the weights in
both locations as read-only.

#### Option B: Automatic Conversion from Official Upstream

Alternatively, convert weights automatically from the official Hugging Face repository:

```bash
mlx-yue prepare \
  --cache-dir models/hf-cache \
  --output models/converted \
  --precision bf16 > models/paths.json

LYRA_VAE="$(python -c 'import json; print(json.load(open("models/paths.json"))["vae"])')"
export LYRA_VAE
```

To convert an **8-bit quantized AR model**:
```bash
mlx-yue prepare \
  --cache-dir models/hf-cache \
  --output models/converted \
  --precision 8bit
```

---

### 3. Command-Line Usage

#### A. Generate a Short Clip (Quickstart Verification)
```bash
mlx-yue generate examples/quickstart.json \
  --model models/converted \
  --vae "$LYRA_VAE" \
  --precision bf16 \
  --offline \
  --require-ac \
  --output outputs/quickstart
```

#### B. Generate Music Conditioned on a Custom Style/Artist LoRA
```bash
mlx-yue generate examples/full-song.json \
  --output outputs/lora-song \
  --lora path/to/style_lora.safetensors \
  --lora-scale 1.0 \
  --precision bf16 \
  --offline
```

#### C. Generate a Full Song (32-Step Standard vs 8-Step Ultra-Fast)
```bash
# Standard 32-step reference quality
mlx-yue generate examples/full-song.json \
  --model models/converted \
  --vae "$LYRA_VAE" \
  --steps 32 \
  --precision bf16 \
  --offline \
  --require-ac \
  --output outputs/full-song-32

# Ultra-fast 8-step mode (<1.0 RTF, faster-than-realtime generation)
mlx-yue generate examples/full-song.json \
  --model models/converted \
  --vae "$LYRA_VAE" \
  --steps 8 \
  --precision 8bit \
  --compiled-decode \
  --offline \
  --require-ac \
  --output outputs/full-song-8

# Optional Euler ODE solver for ultra-fast drafts (1 velocity eval/step)
mlx-yue generate examples/full-song.json \
  --model models/converted \
  --vae "$LYRA_VAE" \
  --steps 8 \
  --solver euler \
  --precision 8bit \
  --offline \
  --output outputs/full-song-euler
```

#### D. Generate Pure Instrumental Music (No Vocals)
```bash
mlx-yue generate examples/full-song.json \
  --instrumental \
  --output outputs/instrumental-song
```

#### E. Music Transcription & Native Cover
```bash
mlx-yue transcribe input_song.wav \
  --output outputs/transcription \
  --task melody-full

mlx-yue cover --audio input_song.wav \
  --lyrics "[verse]\nNew lyrics line 1\n[chorus]\nNew chorus line" \
  --style "r&b, soulful female vocal, warm rhodes piano, 120 BPM" \
  --steps 8 \
  --output outputs/cover
```

Listen to any generated 48kHz lossless FLAC:
```bash
open outputs/full-song-8/audio.flac
```

---

### 4. Apple Silicon Optimization Guide (Speed, Memory & Quality)

- **Speed (<1.0 RTF)**: `--steps 8` solves the acoustic flow-matching ODE in 8 midpoint steps (**~0.66–0.96 RTF** on M3 Max); add `--precision 8bit` (~83 tok/s AR) and `--compiled-decode` (opt-in static-shape `mx.compile` AR decode, near-identical: same ops, 1,200/1,200 semantic tokens matched on real weights). For rapid drafts, `--solver euler` halves velocity evaluations per step (incompatible with `--approximate-acoustics`).
- **Memory (16 GB / 24 GB Macs)**: 8-bit AR reduces weights from **4.33 GB to 2.66 GB** (`-38.6%`). Combine with `--vae-core-frames 256` (or `512`) and `--memory-budget-gib 16` to prevent swap thrashing.
- **Quality & Covers**: Use `--steps 32 --precision bf16` for final masters. Use `--task melody-full` in `cover` to automatically strip conflicting chord symbols so the model can freely re-harmonize to the new style.

---

### 5. RealAudio Tokenizer v4 (Audio → Semantic Codes & Re-synthesis)

Encode any real audio recording into YuE2 25Hz semantic tokens, or reconstruct it with the paired NAR LoRA:

```bash
# Tokenize source audio into semantic tokens
mlx-yue realaudio tokenize path/to/song.mp3 --output outputs/realaudio_tok

# Tokenize and reconstruct audio via NAR LoRA adapter + VAE
mlx-yue realaudio reconstruct path/to/song.mp3 --output outputs/realaudio_rec --steps 8

# Run 3-way listening comparison (Stock vs Adapted 32-step vs Adapted 8-step)
mlx-yue realaudio compare path/to/song.mp3 --output outputs/realaudio_cmp
```

### E. Faster semantic decode (opt-in)

Add `--compiled-decode` to `generate`, `render-plan`, `batch` or `cover`, or
pass `ar_execution="compiled"` to `YuE2Pipeline`. The semantic stage then runs
each layer as two `mx.compile` graphs, shares nothing between the CFG branches
but reads the sampled ids eight tokens at a time, so the CPU encodes the next
token while the GPU runs the current one. The eager loop builds ~1,300 kernels
per token per branch from Python and blocks on every id; on an M4 Max (8-bit,
two CFG branches) that is 12.4 ms per token against 8.3-9.3 compiled, and
score planning with one branch goes from 8.9 to 7.1 ms. Same ops in the same
order; the timing block reports `execution: compiled`.

Tokens are **not** guaranteed identical to the eager loop: MLX compiles a
reduction and a fused multiply-subtract with other rounding, so hidden states
differ by a few BF16 ulps and a token changes only at a near tie (measured on
real weights: 1,200 of 1,200 semantic tokens identical across 8-bit, BF16 and
4-bit on two seeds; one of 150 score-planning tokens differed on one seed).
EOS is observed up to seven tokens late and the extra tokens are discarded.
The graphs are rebuilt when weights or adapters change.

---

## Local agent skill

[YuE2-music](skills/yue2-music/SKILL.md) covers all five generation modes, transcription,
audio covers, score editing, saved plans, replay and serial batches. It selects settings
from the musical brief and provides 8-step fast, 32-step standard and BF16 reference
profiles, with full-song budgets, verified artifacts and measured timing.

The [skill guide](skills/yue2-music/references/generation-and-covers.md) includes a
request validator/generator and a controlled 8/32-step listening comparison helper.
Invoke it in a skill-enabled local agent with `$yue2-music`, followed by your brief.
Keep the project skill as the canonical source when linking it into your agent's skill directory.

## Python API

### Audition multiple takes of one score

```sh
mlx-yue variations examples/quickstart.json --count 10 --batch-size 5 \
  --offline --model /path/to/converted --vae /path/to/vae --output takes
mlx-yue replay takes/take-831001 --stage decode --offline \
  --model /path/to/converted --vae /path/to/vae --output selected
```

Variations plans the score once (or uses the supplied ABC), processes its
shared prefix once, then samples independent music-token streams for consecutive
seeds starting at the request seed. `--batch-size` controls how many takes share
a GPU forward pass. Smaller groups need less KV memory and can deliver the
first take sooner. Within each semantic group, acoustic synthesis sorts actual
chunk lengths and considers the next four: if the longest is at most 10%
longer than the shortest, it batches up to four; otherwise it batches up to
two. A final singleton renders alone. Padding is masked, waveform decoding
is per take, and output order follows the seeds.
At 32 acoustic steps, variations extrapolates 14 predictor slopes from recent
midpoint velocities and still evaluates all 32 midpoint corrections (50 network
evaluations instead of 64). Other step counts use the reference midpoint solver.
On two ten-take batches of mixed-length excerpts from one score on an M3 Max,
this reduced acoustic synthesis plus waveform decoding time by 19% relative
to the previous variations solver. All 20 full-waveform and final-two-second
correlations exceeded 0.998. This is an approximation, not bit-exact synthesis.
Each `take-SEED` directory contains a normal replayable song, including the
score, semantic tokens, noise, latents and audio.

This is a throughput mode for BF16 full/melody requests with CFG 1. Changing
batch width can change the sampled performance at a given seed (including
relative to serial `generate`). Save the take you like; replay its artifacts
rather than regenerating from the seed. Use `replay --stage decode` to retain
the selected batched latents; single-take acoustic resynthesis may differ
slightly from the batched waveform. For Python, call
`lyra.variations.generate_variations(pipe, request, count=10, batch_size=5)`
and iterate over the `SongResult` objects while the pipeline is open.

You can easily integrate `mlx-Yue` into Python projects:

```python
import json
from pathlib import Path
from lyra import YuE2Pipeline

# Load pre-trained MLX pipeline
pipe = YuE2Pipeline.from_pretrained(
    "models/converted",
    vae="models/vae",
    precision="8bit",        # Choose '8bit' or 'bf16'
    local_files_only=True,
    require_ac=True,
)

# Define song creation request
request = {
    "style": "city pop, 80s japanese groovy bass, bright brass, female vocal",
    "lyrics": """[verse]
Neon lights reflect in the rainy avenue
Whispering shadows dancing through the midnight blue
[chorus]
Stay with me tonight under the city glow
Let the rhythm guide us where the night winds blow
""",
    "seed": 42
}

# Generate song
result = pipe(**request)

# Save high-definition FLAC audio and notation artifacts
result.save_artifacts("outputs/my_song")
print(f"Generated {result.audio_seconds:.1f}s song at outputs/my_song/audio.flac")
```

---

## Performance & Benchmarks

**Experimental fast acoustic previews:** add `--approximate-acoustics` to
`mlx-yue generate`, or pass `approximate_acoustics=True` to
`YuE2Pipeline.from_pretrained`. The normal solver remains the default. With
32 midpoint steps, the preview evaluates the acoustic network at 10
cosine-spaced positions per chunk instead of 64, extrapolating velocities
between them. Semantic token generation is unchanged; the decoded waveform
is **not** identical. Use the default solver for a reference render.

On one M3 Max (30 GPU cores), the BF16 quickstart with supplied ABC, seed
831001, 320 semantic frames and `query_chunk_size=1024` took **20.30 s stock
vs 9.62 s approximate** for 12.8 s of audio (three interleaved warm trials
per mode, median). Waveform SNR against stock was **12.0 dB**. This is an
excerpt timing, not a full-song speed or perceptual quality guarantee.

For a faster preview, use `--fast-acoustic-tail` instead (Python:
`approximate_acoustics=True, acoustic_evaluations=8`). This keeps the first
eight **positions of the ten-refresh schedule**, extrapolates the tail, and
defaults to 512-frame VAE tiles. On the same excerpt at seeds 831001 and
831002, three interleaved warm trials per setting gave medians of **8.73 vs
9.43 s** and **8.99 vs 9.38 s** respectively (tail-pruned vs ten-refresh).
Both retained all 320 semantic tokens. Full stereo waveform correlations
against ten-refresh were 0.999905 and 0.999914; final-two-second correlations
were 0.999933 and 0.999934. These measurements are not a guarantee on other
requests. Saved results identify the schedule and VAE tile size for replay.

Measured on **Apple M3 Max (128 GB Unified Memory)**:

| Stage / Metric | BF16 Baseline | 8-bit Quantized / Optimized | Improvement |
| :--- | :---: | :---: | :---: |
| **AR Model File Size** | 4.33 GB | **2.66 GB** | **-38.6%** memory |
| **AR Sampling Speed** | 59.4 tokens/s | **83.1 tokens/s** | **+39.9%** faster |
| **32-Step Full NAR Latents (170s)** | 363.09 s | **186.94 s** (Steel SDPA) | **1.94×** speedup |
| **Sampled Peak Memory Footprint** | ~11.0 GiB | **~10.2 GiB** | Stable (<16 GiB budget) |
| **Swap I/O** | 0 Bytes | 0 Bytes | Zero memory pressure |

*Both BF16 and 8-bit pipelines generate natural-ending songs with full 32 midpoint solver steps and bit-identical latent reconstruction.*

---

## Repository Structure

```
mlx-Yue/
├── src/lyra/                # Native MLX inference engine
│   ├── ar.py                # Autoregressive transformer with 8bit/BF16 KV-cache
│   ├── nar.py               # Non-autoregressive acoustic flow-matching solver
│   ├── vae.py               # Native FP32 Oobleck VAE decoder
│   ├── pipeline.py          # Unified YuE2Pipeline interface
│   ├── transcription/       # Native MLX SheetSage2/MERT2 transcription engine
│   └── commands.py          # CLI subcommands (generate, plan, cover, transcribe)
├── models/                  # Local model conversions and cache
├── tools/                   # Parity verification, calibration, and benchmarks
├── tests/                   # 100+ comprehensive automated unit & regression tests
└── reports/                 # Numerical parity, acceptance audits, and hardware logs
```

---

## Acknowledgments & Upstream

- [YuE / YuE2](https://github.com/multimodal-art-projection/YuE) by the Multimodal Art Projection (M-A-P) team.
- [MLX](https://github.com/ml-explore/mlx) by Apple Machine Learning Research.
- [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) by Stability AI (Oobleck VAE architecture).
- [SheetSage](https://github.com/chrisdonahue/sheetsage) & [MERT](https://github.com/m-a-p/MERT) for transcription foundation models.

## Reproduce the official full-song listening comparison

Use the installed project environment with the converted models and VAE paths in `models/paths.json`. The benchmark preserves official input text and ABC scores, evaluating both 32-step standard fidelity and 8-step real-time fast mode:

```bash
python tools/prepare_fullsong_benchmark.py
MLX_ENABLE_TF32=0 python tools/run_fullsong_benchmark.py      # 32-step full song generation
MLX_ENABLE_TF32=0 python tools/run_fast_8step_benchmark.py   # 8-step real-time fast mode synthesis
python tools/build_unified_showcase.py                       # Build interactive showcase
```

All 15 cases share one page, `docs/index.html`: six languages, all five generation modes, official cover/edit scores, and a score-recording-to-transcription-to-song workflow, complete with 3-channel side-by-side audio players and detailed timing/speedup analytics.

## Author

- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
