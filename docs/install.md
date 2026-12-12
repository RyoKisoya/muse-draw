# Install / build

Tested on Debian 13, Core i9-12900, 16GB RAM, RTX 3070 8GB, NVIDIA driver
installed. No sudo was used; everything lives in the user's home directory.

## 1. CUDA toolkit (user-local)

If `nvcc` is not available system-wide, install it user-locally with
micromamba:

```bash
mkdir -p ~/projects/muse-draw && cd ~/projects/muse-draw
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
mv bin/micromamba ./micromamba && rmdir bin
export MAMBA_ROOT_PREFIX=$HOME/projects/muse-draw/mamba-root
./micromamba create -y -p ./cuda-env -c nvidia -c conda-forge \
    cuda-nvcc=12.8 cuda-cudart-dev=12.8 libcublas-dev=12.8 cmake ninja \
    gcc_linux-64=13 gxx_linux-64=13
```

Note: nvcc 12.8 with a GCC 14 host compiler failed on glibc headers in our
environment; GCC 13 as the host compiler worked.

## 2. stable-diffusion.cpp

Source: https://github.com/leejet/stable-diffusion.cpp
Commit used: `f02e588` (master, 2026-12-12). License: MIT.

```bash
cd ~/projects/muse-draw
git clone --recursive https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp
export CUDA_HOME=$HOME/projects/muse-draw/cuda-env
export PATH=$CUDA_HOME/bin:$PATH
HOSTCXX=$(ls $CUDA_HOME/bin/*-g++ | head -1)
HOSTCC=$(ls $CUDA_HOME/bin/*-gcc | head -1)
cmake -B build -G Ninja -DSD_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCUDAToolkit_ROOT=$CUDA_HOME \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=$HOSTCXX \
  -DCMAKE_C_COMPILER=$HOSTCC -DCMAKE_CXX_COMPILER=$HOSTCXX
cmake --build build -j 16
```

`CMAKE_CUDA_ARCHITECTURES=86` matches the RTX 3070 (Ampere); adjust for
other GPUs. The binary is `build/bin/sd-cli`.

## 3. Models

Download into `/data/muse/models/diffusion/` (or adjust the
`MUSE_DRAW_MODEL` / `MUSE_DRAW_VAE` environment variables):

| File | Source | License |
| --- | --- | --- |
| `sd_xl_base_1.0.safetensors` (~6.5GB) | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML OpenRAIL++-M |
| `sdxl_vae_fp16_fix.safetensors` (~320MB) | https://huggingface.co/madebyollin/sdxl-vae-fp16-fix (`sdxl_vae.safetensors`) | MIT |

The fp16-fix VAE is required because the stock SDXL VAE produces NaNs
under FP16 in stable-diffusion.cpp.

```bash
mkdir -p /data/muse/models/diffusion /data/muse/images
cd /data/muse/models/diffusion
curl -L --fail -o sd_xl_base_1.0.safetensors \
  https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors
curl -L --fail -o sdxl_vae_fp16_fix.safetensors \
  https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors
```

Model weights are not included in this repository and remain under their
own licenses. Check the OpenRAIL++-M terms before redistributing outputs
or derivatives.

## 4. Run

```bash
python3 ~/projects/muse-draw/muse-draw.py "a black cat overlooking Tokyo at dusk, anime style"
```
