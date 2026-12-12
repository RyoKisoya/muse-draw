# muse-draw

Local image generation with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
(CUDA build) and SDXL. One small Python script wraps `sd-cli` so an image can
be generated with a single command, while recording generation time and GPU
memory usage.

```bash
python3 muse-draw.py "a black cat overlooking Tokyo at dusk, anime style"
python3 muse-draw.py "prompt" --negative "blurry" --width 1024 --height 1024 \
    --seed 42 --steps 25 --cfg 7.0
```

Options: `--negative`, `--width`, `--height`, `--seed`, `--steps`, `--cfg`,
`--output`, `--title`, `--instruction-ja`.

## Archiving

Generated images are kept permanently under the image directory, organized
by year and month:

```
/data/muse/images/2026/12/20261212-184045_新東京の夕暮れ.png
/data/muse/images/2026/12/20261212-184045_新東京の夕暮れ.json
```

- File name combines generation date/time and work title (`--title`)
- The original PNG is saved; existing files are never overwritten
  (a numeric suffix is added on collision)
- A sidecar JSON with the same base name records title, generation time,
  the original Japanese instruction (`--instruction-ja`), English prompt,
  negative prompt, model, seed, resolution, steps, CFG, and generation time
- Each run also appends a JSON line to `generations.jsonl`
- Past works are never deleted without the owner's instruction

Prompts should be in English; SDXL understands English best.

## Configuration

Paths default to the layout below and can be overridden by environment
variables: `MUSE_DRAW_SD_CLI`, `MUSE_DRAW_MODEL`, `MUSE_DRAW_VAE`,
`MUSE_DRAW_IMAGE_DIR`, `MUSE_DRAW_CUDA_LIB`.

- Program: `~/projects/muse-draw/`
- Models: `/data/muse/models/diffusion/`
- Images: `/data/muse/images/`

## Low-VRAM operation

The script always passes `--offload-to-cpu --clip-on-cpu --vae-tiling
--diffusion-fa`, so SDXL can run on an 8GB GPU alongside another resident
GPU service (in our case a TTS server using ~5.6GB).

## Setup

See [docs/install.md](docs/install.md) for build instructions, model
download sources, and licenses. Neither stable-diffusion.cpp nor model
weights are included in this repository.

## Verified on real hardware

2026-12-12, Debian 13, Core i9-12900, 16GB RAM, RTX 3070 8GB:

- stable-diffusion.cpp commit `f02e588`, CUDA build (nvcc 12.8, sm_86)
- Model: SDXL Base 1.0 + SDXL VAE fp16 fix
- 1024x1024, 25 steps, seed 20261212: **85.4s** including model load
- GPU peak **7711 MiB** total, with a TTS service resident at 5597 MiB;
  the TTS service was unaffected, so coexistence works, with small headroom

## License

The code in this repository is MIT licensed (see [LICENSE](LICENSE)).
stable-diffusion.cpp and the models keep their own licenses; see
[docs/install.md](docs/install.md).
