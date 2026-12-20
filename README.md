# Irodori-Rust

<p align="center">
  <b>English</b> |
  <a href="README.zh-CN.md">简体中文</a> |
  <a href="README.zh-TW.md">正體字</a> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL%20v3-blue.svg" alt="License: GPL v3"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="crates/cuda/README.md"><img src="https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="crates/vulkan/README.md"><img src="https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan" alt="Vulkan"></a>
  <a href="#inference-options--precision"><img src="https://img.shields.io/badge/Audio-48%20kHz-8A2BE2" alt="48 kHz Audio"></a>
</p>

A native Rust inference engine and local server for **[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** — built for people who want fast, high-quality 48 kHz Japanese speech synthesis on their own GPU without dragging along Python, PyTorch, or a fragile virtual environment.

Drop in the original Hugging Face weights, double-click a launcher, and you get a single-window TUI dashboard plus a local HTTP/WebSocket API running directly on **CUDA** or **Vulkan**.

<p align="center">
  <img src="docs/images/tui-overview.png" alt="Irodori-Rust TUI Overview" width="900">
</p>

---

## Why Irodori-Rust?

- **Zero Python, zero weight conversion** — Memory-maps the original `model.safetensors` and DACVAE `weights.pth` directly from disk. No export step, no conda environments, no runtime internet access.
- **Native CUDA & Vulkan** — Both the main flow-matching model and the 48 kHz DACVAE codec run end-to-end on GPU through custom CUDA and Vulkan kernels (no CPU fallback for core compute).
- **Fast and easy on VRAM** — On an RTX 5080 Laptop (BF16, 40 steps, 48 kHz), synthesizing a full 60-second clip takes **~1.45 s on CUDA** (**~1.61 s on Vulkan**) with roughly **1.5–2.4 GiB** app pool footprint, less than half of PyTorch's reserved memory.
- **Built-in TUI monitor** — Watch real-time speed multipliers, RTF, stage timings (Prepare / RF / DACVAE), VRAM accounting, and job history right in your terminal.
- **Ready-to-use local API** — Includes a native synthesis endpoint, an OpenAI-compatible `/v1/audio/speech` endpoint, voice presets, phrase-level streaming, and WebSocket realtime input.

---

## Quick Start

### 1. Download a portable build

Grab the archive for your OS and GPU from **GitHub Releases**, or trigger **Actions → Build portable packages → Run workflow** to download fresh artifacts.

| Platform | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | `cuda`, `vulkan`, `both` | `vulkan` |
| Linux | `cuda`, `vulkan`, `both` | `cuda`, `vulkan`, `both` (CUDA uses SBSA) |

> **Notes:**
> - The CUDA builds need an NVIDIA driver recent enough to load CUDA 13.3 PTX; `cublas` / `cublasLt` are bundled inside the archive.
> - On Linux, make the binaries executable after extracting: `chmod +x irodori irodori-monitor start-*.sh`. If invoking the Linux CUDA CLI directly, set `LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices`.

### 2. Place the original model weights

Model weights are not bundled in this repo or the release archives. Download them from Hugging Face and place them next to the executable (or point to the same layout with `--models <path>` or the `IRODORI_MODELS` environment variable):

```text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
```

Expected file versions and SHA-256 hashes are recorded in [models-lock.json](models-lock.json). You can also configure separate paths via `model.path` and `model.codec_path` in `config.yaml`.

### 3. Run it

**One-click server + TUI:**
- **Windows:** Double-click `start-auto.cmd` (or `start-cuda.cmd` / `start-vulkan.cmd`).
- **Linux:** Run `./start-auto.sh` (or `./start-cuda.sh` / `./start-vulkan.sh`).

This starts the local server on `127.0.0.1:9880` and opens the live TUI monitor in the same window. Press **`Q`** or **`Ctrl+C`** to cleanly shut down both.

**Or use the CLI directly:**

```powershell
# List available CUDA / Vulkan devices
.\irodori.exe devices

# Synthesize Japanese speech (auto duration, 48 kHz WAV)
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output hello.wav

# Synthesize on Vulkan with a fixed 2-second duration
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav

# Zero-shot voice cloning from a reference recording
.\irodori.exe synthesize --backend cuda --reference-audio hello.wav --text "元気ですか。" --output clone.wav

# Run the headless HTTP/WebSocket server
.\irodori.exe serve --backend auto
```

*(Please only use reference audio recordings you have the right to use.)*

---

## TUI Monitor

`irodori-monitor` is a lightweight, read-only terminal dashboard that never loads model weights. In launcher mode it talks to the server over an anonymous IPC pipe; when attached to an already-running server it polls `GET /monitor` over localhost HTTP.

```powershell
# Launch server + monitor in one window (add --lang zh for Chinese UI)
.\irodori-monitor.exe --launch -- --backend auto

# Attach to an already-running server
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 1000
```

| History View (`2`) | Device & Memory View (`3`) |
| :---: | :---: |
| ![TUI History](docs/images/tui-history.png) | ![TUI Device](docs/images/tui-device.png) |

**Shortcuts:** `1` Overview · `2` History · `3` Device · `↑`/`↓` Scroll history · `Home` Latest · `P` Pause polling · `R` Refresh · `?` Help · `Q` Quit.

Recommended terminal size is at least `100×28` (minimum `76×22`).

---

## HTTP & Realtime API

The server binds to `127.0.0.1:9880` by default with no authentication — keep it local.

```powershell
$body = @{ text = "おはようございます。"; seed = 42; num_steps = 40 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
  -OutFile api.wav

Invoke-RestMethod http://127.0.0.1:9880/healthz
```

| Endpoint | Description |
| --- | --- |
| `POST /v1/irodori/synthesize` (`GET`/`POST /`) | Native synthesis (`text`, `seed`, `seconds`, `num_steps`, `reference_audio`, `voice_caption`, `style_caption`, `stream`, `response_format`). Returns 48 kHz mono `wav`, `pcm`, `flac`, `ogg`, or `mp3`. |
| `POST /v1/audio/speech` | OpenAI-compatible `input` mode (direct audio) plus legacy `text` mode (24 kHz NDJSON or audio ID via `GET /v1/audio/{id}`). |
| `WS /api-ws/v1/realtime` | Realtime WebSocket (`session.update`, `input_text_buffer.append`, `session.finish`, `response.cancel`). |
| `GET /v1/voices`, `GET`/`POST /change_refer` | List voice presets from `voices/` (`voice.json`) and switch the default reference voice. |
| `GET /healthz`, `/stats`, `/devices`, `/monitor` | Health check, queue & VRAM stats, device list, and incremental TUI snapshot endpoint. |
| `GET`/`POST /control` | Local control (`{"command":"restart"}` or `{"command":"exit"}`). |

Streaming synthesizes phrase by phrase (40 steps per phrase) and flushes each chunk as soon as it is ready.

---

## Inference Options & Precision

- **Defaults:** BF16 main model, FP32 codec storage, `auto` decoder math, 40 RF steps, independent CFG, linear schedule, 48 kHz mono output (25 frames/s, up to 60 s per segment).
- **Automatic mixed-precision decoding (`--decoder-math auto`):**
  - On supported **CUDA** (SM 12.0 passing cuBLASLt HMMA checks) and **Vulkan** (verified reference devices with FP16 cooperative matrix support), BF16 runs default to `fp16_acc32` (FP16 multiplication, FP32 accumulation) inside DACVAE decoding.
  - Otherwise CUDA falls back to `tf32` (when supported) or `fp32`, and Vulkan falls back to `fp32`.
  - Need strict IEEE FP32 decoding? Pass `--decoder-math fp32`. Need full FP32 everywhere? Add `--dtype fp32`.
  - Precedence: CLI flags > `IRO_CUDA_TF32=0/1` > `config.yaml`. Check `codec_math` in startup logs or `/healthz` to see what was selected.
- **Conditioning & audio input:** Supports multiple `--reference-audio` files, `--voice-caption`, `--style-caption`, and continuation (`--continuation-wav` + `--original-text`). Mono WAV or FLAC is recommended; MP3, Ogg Vorbis, and M4A/AAC are also decoded.
- **Memory & tiling:** `--budget-mib 6144` caps the app buffer pool (not driver overhead); `--tile 4096` controls DACVAE decode tiling (`--tile 0` disables tiling for short numerical checks).
- **Determinism note:** The same integer `--seed` does not guarantee bit-identical noise across different GPUs/drivers. For exact layer-by-layer parity tests, pass a raw little-endian FP32 noise matrix via `--noise`.

---

## Performance Snapshot

Measured on **Windows x64, RTX 5080 Laptop (16 GiB), Driver 621.47, CUDA 13.3**, BF16 main model, default `fp16_acc32` decoder, 40 steps, 48 kHz, untrimmed, warmed median (`rf8final` / `2577e08`):

| Scenario | CUDA (RF / Total) | Vulkan (RF / Total) | CUDA RTF |
| --- | ---: | ---: | ---: |
| 1 s (with reference) | 122 ms / **131 ms** | 180 ms / **185 ms** | 0.131 |
| 5 s (with reference) | 267 ms / **315 ms** | 373 ms / **394 ms** | 0.063 |
| 60 s (with reference) | 1521 ms / **1793 ms** | 1885 ms / **2139 ms** | 0.030 |
| 60 s (no reference) | 1172 ms / **1453 ms** | 1360 ms / **1613 ms** | 0.024 |

For reference, the original PyTorch implementation on the same machine takes **1685 ms** for 60 s (no reference, cuDNN TF32 enabled) with ~4.6 GiB reserved VRAM, whereas Irodori-Rust uses ~1.5 GiB active / ~2.0–2.4 GiB pool reserved.

Full benchmarks, memory accounting, optimization notes, and numerical validation logs live in:
- [PERFORMANCE.md](PERFORMANCE.md) · [PROFILING.md](PROFILING.md) · [OPTIMIZATION.md](OPTIMIZATION.md) · [NUMERICAL_VALIDATION.md](NUMERICAL_VALIDATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PROGRESS.md](PROGRESS.md)

---

## Fork Enhancements: Native FP16 + Multi-Character LoRA

This fork adds two things on top of upstream and **does not touch the Vulkan/CUDA kernels or the `.comp` shaders**: a native FP16 performance path (including a RADV `dot2` GEMM) and PEFT LoRA mounting with hot-switching.

Native FP16 is opt-in via `--dtype fp16`. Measured on 60 s / 40 steps / 48 kHz, RX 6800 XT (RADV):

| `--dtype` | sample_ms | total_ms | RTF |
| --- | ---: | ---: | ---: |
| `fp16` (sealed numbers) | ~3.9–4.1 s | ~5.3–5.7 s | ~0.088–0.091 |
| `bf16` (default, portable path) | ~7.4 s | ~8.8 s | ~0.147 |

Pool usage stays around 1.4–1.7 GiB in both cases. The speedup above applies to `--dtype fp16`; do not compare the BF16 default against those numbers.

Single adapter from the CLI (a reference clip is required for a usable voice):

```powershell
irodori --backend vulkan --dtype fp16 --models <models> --lora-adapter <lora-dir> `
  synthesize --text "..." --reference-audio <ref.wav> --output out.wav
```

Multi-character serving: `--lora-root <characters>` exposes `/lora/list`, `/lora/switch`, and `/lora/unload`, and synthesis requests then carry `lora_id`. A character is **LoRA + reference audio**: when a request passes `lora_id` without explicit `reference_audio`/`ref_wavs`, without `voice_caption`, and the selected voice has `no_ref: false`, the server injects that voice's `ref_wavs` automatically. Passing `lora_adapter` on a synthesis request is rejected — switch first.

Full usage, character directory layout, and limits: [docs/FORK_ENHANCEMENTS.md](docs/FORK_ENHANCEMENTS.md).

---

## Building from Source

Requires 64-bit **Rust Stable** and **Cargo**.
- **Vulkan:** requires `glslangValidator` at build time (SPIR-V shaders are embedded into the binary).
- **CUDA:** requires CUDA 13.3 (`nvrtc`, `cublas`, `cublasLt`) for building and running.
- **Windows:** built and tested with the MSYS2 UCRT64 GNU toolchain.

```powershell
# Build both backends (default)
cargo build --locked --release

# Or build a single backend
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda

# Build portable release archives (Windows)
.\scripts\build.ps1 -Backend both -Zip

# Run unit tests + model lock checks / real GPU regression tests
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
```

Use `-ModelSource .\models` with `scripts\build.ps1` if you want to copy local models into the portable folder (they are never written into the ZIP).

---

## License & Credits

- **Irodori-Rust** source code is licensed under **[GNU GPL v3.0](LICENSE)**.
- Model weights are **not** included in this repository or its release packages. Please follow the upstream terms for **[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** and **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**.
- Upstream license notices are kept in [licenses/](licenses/).
