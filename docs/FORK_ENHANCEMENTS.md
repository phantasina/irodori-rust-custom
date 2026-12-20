# Fork Enhancements: Native FP16 + Multi-Character LoRA

This fork builds on upstream Irodori-Rust without replacing anything upstream ships. It adds
two capabilities — a native FP16 performance path and PEFT LoRA mounting with hot-switching —
and it leaves the GPU kernels alone.

Upstream references: [`README.md`](../README.md), [`PERFORMANCE.md`](../PERFORMANCE.md),
[`ARCHITECTURE.md`](../ARCHITECTURE.md).

## 1. Scope

What this fork adds:

- **Native FP16 path** — an FP16 GEMM path including a RADV `dot2` kernel, plus an
  `attention_xe` optimization.
- **PEFT LoRA** — parse `adapter_model.safetensors` into per-module ΔW plus full-tensor
  overrides, mount them on the resident weights, and switch adapters at runtime.

What this fork does **not** touch:

- `crates/vulkan/`, `crates/cuda/`, and every `.comp` shader are sealed. The FP16 work is a
  scheduling/host-side path plus already-shipped kernels, not a rewrite of them.
- No change to codec, tokenizer, WAV I/O, or the HTTP protocol shape upstream defines.

## 2. Performance Path

Native FP16 is **opt-in** with `--dtype fp16`. Defaults stay BF16 so the portable path keeps
working on every device.

Measured on 60 s output / 40 steps / 48 kHz, RX 6800 XT under RADV:

| `--dtype` | sample_ms | total_ms | RTF |
| --- | ---: | ---: | ---: |
| `fp16` (sealed numbers) | ~3.9–4.1 s | ~5.3–5.7 s | ~0.088–0.091 |
| `bf16` (default / portable) | ~7.4 s | ~8.8 s | ~0.147 |

Pool usage lands around **1.4–1.7 GiB** in both cases.

Two caveats that matter when quoting these numbers:

1. The sealed figures correspond to `--dtype fp16`. Quoting them for a BF16 run is wrong.
2. These are a single machine (RX 6800 XT / RADV). Expect different absolute times on CUDA
   and on other GPUs; the BF16 default remains the safe cross-device choice.

## 3. CLI: Single Adapter

`--lora-adapter <dir>` loads one adapter at startup, for every subcommand. The directory must
contain `adapter_config.json` (for `r` and `lora_alpha`, so `scale = lora_alpha / r`) and
`adapter_model.safetensors`.

```powershell
irodori --backend vulkan --dtype fp16 --models <models> `
  --lora-adapter <lora-dir> `
  synthesize --text "こんにちは" `
  --reference-audio <ref.wav> --output out.wav
```

A LoRA adapter alone changes the voice timbre but carries no speaker identity or acoustic
environment of its own, so **pass `--reference-audio`**. Without a reference clip the result
is not a usable character voice.

Startup logs one line summarising what was mounted:

```
lora <dir>: r=32 alpha=64 scale=2.0000 deltas=704 overrides=37 ignored=0
```

## 4. Server: Multi-Character

Point the server at a characters root, then switch adapters over HTTP.

```powershell
irodori --backend vulkan --dtype fp16 --models <models> `
  --lora-root <characters> `
  serve --bind 127.0.0.1:8910
```

### `/lora/list`

```bash
curl -s http://127.0.0.1:8910/lora/list
```

Returns the active id and one entry per valid character directory:

```json
{
  "active_lora_id": "kiriko",
  "loras": [
    {
      "lora_id": "kiriko",
      "adapter_dir": "<characters>/kiriko/lora",
      "voices": ["kiriko", "kiriko_neutral", "kiriko_happy", "kiriko_noref"],
      "r": 32,
      "lora_alpha": 64,
      "scale": 2.0,
      "active": true
    }
  ]
}
```

`r`, `lora_alpha`, and `scale` are `null` when `adapter_config.json` is missing or invalid.
A directory is listed only if both `voices.json` and `lora/adapter_model.safetensors` exist.

### `/lora/switch`

```bash
curl -s -X POST http://127.0.0.1:8910/lora/switch \
  -H 'content-type: application/json' \
  -d '{"lora_id":"kiriko"}'
```

```json
{"active_lora_id":"kiriko","deltas":704,"overrides":37,"switch_ms":3120.4}
```

The switch runs on the inference worker thread, so it is serialised against synthesis
requests rather than racing them. An explicit `lora_adapter` path is still accepted here for
ad-hoc testing; when the path resolves to `<lora-root>/<id>/lora` the id is inferred from it.

`lora_id` must match `[A-Za-z0-9_-]+`; anything else is rejected.

### `/lora/unload`

```bash
curl -s -X POST http://127.0.0.1:8910/lora/unload
```

```json
{"active_lora_id":null}
```

### Synthesis with `lora_id`

```bash
curl -s -X POST http://127.0.0.1:8910/v1/irodori/synthesize \
  -H 'content-type: application/json' \
  -d '{"text":"こんにちは","lora_id":"kiriko","voice":"kiriko_neutral"}' \
  --output out.wav
```

Rules the server enforces:

- `lora_id` must equal the currently active adapter, otherwise the request fails with
  `lora_id <id> is not active; POST /lora/switch first`. There is no implicit switching
  inside a synthesis request.
- `lora_adapter` is **rejected** on synthesis requests
  (`lora_adapter is not accepted on synthesis requests; POST /lora/switch and pass lora_id`).
  Switch first, then synthesise.
- `voice`, when given, must be a key in that character's `voices.json`
  (`invalid lora voice: <v>` otherwise).

### Automatic reference injection

A character is **LoRA + reference audio**, not just a LoRA file. So when a request passes a
valid `lora_id` and:

- the request carries no explicit `reference_audio` / `ref_wavs`, and
- the request carries no `voice_caption`, and
- the selected voice's profile does not have `no_ref: true`,

the server reads that voice's `ref_wavs` from `voices.json`, resolves the paths relative to
the character directory, and attaches the existing files. Missing files are skipped; if none
survive, nothing is injected.

Voice selection order when `voice` is omitted: `<id>_neutral`, then `<id>`, then the first key
in `voices.json`.

## 5. Character Directory Layout

```
<characters>/
  kiriko/
    voices.json                      # variant table (see below)
    refs/                            # reference clips, referenced by voices.json
      neutral.wav
      happy.wav
    lora/
      adapter_config.json            # {"r": 32, "lora_alpha": 64, ...}
      adapter_model.safetensors      # PEFT adapter tensors
```

`voices.json` is a flat object keyed by voice name. Each value carries the conditioning for
that variant:

```json
{
  "kiriko_neutral": {
    "caption": "",
    "no_ref": false,
    "ref_wavs": ["refs/neutral.wav"],
    "lora_adapter": "lora"
  },
  "kiriko_noref": {
    "caption": "",
    "no_ref": true,
    "ref_wavs": [],
    "lora_adapter": "lora"
  }
}
```

`ref_wavs` paths are relative to the **character** directory, not to `lora/`.

## 6. LoRA Data Scale (L'Antica)

Concrete figures for the five-character L'Antica set measured here:

| Quantity | Value |
| --- | ---: |
| ΔW modules | 704 |
| `duration_predictor` overrides | 37 |
| `bracket_codes` dtype | I8 |
| Hot-switch time | ~3.1–3.2 s (12 threads) |
| Resident `ActiveLora` | ~3.8 GiB host RAM |
| Switch peak | ~7.6 GiB |

The switch cost is dominated by the 704 ΔW products (`scale * B × A`, 32 G MAC total),
computed in parallel across `available_parallelism()` worker threads. Disk read is a
secondary cost (SSD vs HDD differed by under 1 s in testing). ΔW results are reassembled in
`base_name` order, so the mounted set is identical to a serial computation.

Overrides replace whole tensors rather than adding to them. `duration_predictor.bracket_codes`
is stored as I8 and is served through the same accessor the base model uses, so the duration
model sees the adapted codes without extra plumbing.

## 7. Text Tags

The tokenizer recognises these inline tags, confirmed on this fork:

`<whisper>` · `<emphasis>` · `<soft>` · `<fast>` · `<slow>` · `<stress>` · `<forceful>`

They are plain tokenizer input; no post-processing stage is involved.

## 8. Known Limits and Not Implemented

Stated plainly so nobody mistakes these for shipped behaviour:

- **No ASMR-style binaural or Foley post-processing.** Those were explored separately and are
  not in this repository.
- **No on-disk ΔW cache.** Every switch recomputes all 704 ΔW; nothing is memoised between
  runs.
- **`compute_delta` is scalar**, not SIMD/AVX. The speedup so far comes from threading only.
- **One adapter resident at a time.** Multiple characters are not kept in memory
  simultaneously; switching replaces the active set.
- **No implicit switching inside a request.** `lora_id` must already be active.
- **No `lora_id` inference from `voice`.** The two fields are independent; `lora_id` is
  explicit.
- **`voices.json` `caption` is not injected.** The shipped character files carry empty
  captions, so the field is read past rather than applied.
- **No CLI flags to list or hot-switch adapters** — hot switching is a server feature; the CLI
  mounts one adapter at startup.

## 9. Red Lines

If you extend this fork, keep these intact:

- **Do not modify `crates/vulkan/`, `crates/cuda/`, or any `.comp` shader.** They are sealed.
  Kernel-level FP16 work belongs in a separate, deliberately-versioned effort.
- **Do not benchmark FP16 against the BF16 default and present the delta as a fair
  comparison.** The sealed numbers are `--dtype fp16` on RX 6800 XT / RADV; state the dtype,
  device, steps, and duration whenever you quote them.
- **Do not pass `lora_adapter` on synthesis requests.** Switch via `/lora/switch` and send
  `lora_id`.
- **Do not treat a LoRA adapter as a complete character.** Without reference audio you get a
  timbre shift, not a voice.
