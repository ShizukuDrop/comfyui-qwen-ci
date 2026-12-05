# comfyui-qwen — CI image build

Source of truth for this Dockerfile: `C:\AI\comfyui-qwen\Dockerfile` (the portable
ComfyUI + Qwen-Image 2.1 bundle). This repo only exists so the ~29 GB image can be
built and pushed from GitHub's network instead of a home uplink.

Deployment runbook: `RUNPOD_COMFYUI_QWEN.md` in the NAS workspace.

## What it produces

`ghcr.io/shizukudrop/comfyui-qwen:cu128-v0.47.0` — ComfyUI 0.47.0, torch 2.11.0+cu128,
ComfyUI-GGUF seeded by the entrypoint. **No models and no LoRAs are baked in**; they live
on the RunPod volume at `/opt/ComfyUI/models`.

The mutable `:cu128` tag is rebuilt on every run; pin the versioned tag (or the digest
from the run summary) in the RunPod template. GHCR keeps a public package free, which
matters: a private 29 GB package costs about $7/month in storage.

## Run it

```bash
gh workflow run build.yml --repo <owner>/comfyui-qwen-ci
gh run watch --repo <owner>/comfyui-qwen-ci
```

or *Actions → build-comfyui-qwen → Run workflow* in the browser. Takes ~20–40 minutes
(most of it `pip install torch` and ComfyUI's requirements).

## Rebuilding after a ComfyUI bump

1. Edit `COMFYUI_REF` (workflow `env:`) to the new tag from
   <https://github.com/Comfy-Org/ComfyUI/releases>.
2. Also update `ARG COMFYUI_REF` in the Dockerfile so local builds match.
3. Run the workflow; deploy the new versioned tag.

## Local parity

```powershell
docker build --build-arg CUDA_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu24.04 `
             --build-arg TORCH_CUDA=128 `
             -t comfyui-qwen:cu128 .
```

The Dockerfile is byte-identical to the local one; the workflow passes the cu128 ARGs
because the defaults target the local CUDA 13 / Blackwell box.
