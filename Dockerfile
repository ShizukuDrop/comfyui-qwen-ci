# ComfyUI + Qwen-Image 2.1 (GGUF) — portable CUDA 13.0 image for Blackwell / sm_120
# Target host: RTX 5080 16GB, driver 617.42 (CUDA UMD 13.4), CUDA 13.0 runtime
#
# CUDA toolchain pins (global ARGs; re-declared inside the stage where used).
#   CUDA_IMAGE   base toolkit; must be <= the driver's CUDA UMD and match the
#                major.minor the torch wheels were built against (cu130 -> 13.0.x)
#   TORCH_CUDA   PyTorch index suffix, e.g. 130 -> https://download.pytorch.org/whl/cu130
# Torch/torchvision/torchaudio are pinned so a CUDA bump changes ONLY the CUDA build,
# not the torch version (cu128 image ran torch 2.11.0 / 0.26.0 / 2.11.0 as well).
# Why cu130: ComfyUI comfy/quant_ops.py disables comfy_kitchen's optimized CUDA backend
# on any torch < cu130, so int8/fp8 quant ops (the int8 convrot text encoder) fall back
# to slower kernels on cu128.
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04
ARG TORCH_CUDA=130
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG TORCHAUDIO_VERSION=2.11.0
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=15 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

# ---------------------------------------------------------------- system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        git \
        git-lfs \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
        build-essential \
        wget \
        aria2 \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install --system --skip-repo || true

# ------------------------------------------------- PyTorch cu130 (Blackwell)
# Pinned versions + retry loop: the cu1xx wheels are ~3 GB and a dropped or corrupted
# transfer must not sink the build (pip's --retries only covers connection errors).
ARG TORCH_CUDA
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
RUN for i in 1 2 3 4 5; do \
        pip3 install --break-system-packages --timeout 300 --retries 15 \
            "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" \
            --index-url "https://download.pytorch.org/whl/cu${TORCH_CUDA}" && break; \
        echo "[torch] attempt $i failed, retrying in 5s..."; sleep 5; \
    done

# Build-time sanity assert.
# cuda.is_available() is expected to be False during build (no GPU in buildkit), so only
# the version strings are asserted. Expected CUDA tag is derived from TORCH_CUDA
# (130 -> "13.0", 128 -> "12.8").
RUN python3 -c "import torch, torchvision, torchaudio, sys; v=torch.__version__; c=torch.version.cuda; k=sys.argv[1]; exp=k[:-1]+'.'+k[-1]; tv=torchvision.__version__; ta=torchaudio.__version__; print('BUILD_CHECK torch', v, 'torchvision', tv, 'torchaudio', ta, 'cuda', c, 'is_available', torch.cuda.is_available()); assert v.split('+')[0] == sys.argv[2], 'torch version unexpected: '+v; assert c == exp, 'torch cuda tag unexpected: '+str(c)+' (expected '+exp+')'; assert tv.split('+')[0] == sys.argv[3] and ta.split('+')[0] == sys.argv[4], 'torchvision/torchaudio version mismatch'" \
        "${TORCH_CUDA}" "${TORCH_VERSION}" "${TORCHVISION_VERSION}" "${TORCHAUDIO_VERSION}"

# ------------------------------------------------------------------- ComfyUI
# Release pin. Bump COMFYUI_REF to a new tag (e.g. v0.48.0) and rebuild:
#   docker compose build && docker compose up -d
# The ARG sits *below* the torch layers on purpose: changing it only
# invalidates the cache from this line onward, so torch is never re-downloaded.
ARG COMFYUI_REF=v0.47.0
# Retry loop: a shallow clone over a flaky link fails with "GnuTLS recv error /
# early EOF"; the pip steps below already retry, so the clone should too.
RUN for i in 1 2 3 4 5; do \
        git clone --depth 1 --branch "${COMFYUI_REF}" https://github.com/Comfy-Org/ComfyUI /opt/ComfyUI && break; \
        rm -rf /opt/ComfyUI; echo "[clone] attempt $i failed, retrying in 5s..."; sleep 5; \
    done && test -d /opt/ComfyUI/.git

RUN git clone --depth 1 https://github.com/leejet/ComfyUI-GGUF \
        /opt/ComfyUI/custom_nodes/ComfyUI-GGUF

# Constraint file so the requirements install can never clobber the pinned torch.
RUN pip3 freeze | grep -Ei '^(torch|torchvision|torchaudio)==' > /tmp/torch.constraints || true

# Retry loop: pip's --retries covers connection errors only. A large wheel that is
# corrupted in transit fails the sha256 check ("THESE PACKAGES DO NOT MATCH THE
# HASHES") and that is fatal, so wrap the whole install and try again.
RUN for i in 1 2 3 4 5; do \
        pip3 install --break-system-packages --timeout 300 --retries 15 \
            -r /opt/ComfyUI/requirements.txt \
            -r /opt/ComfyUI/custom_nodes/ComfyUI-GGUF/requirements.txt \
            -c /tmp/torch.constraints && break; \
        echo "[pip] attempt $i failed, retrying in 5s..."; sleep 5; \
    done

RUN pip3 install --break-system-packages --timeout 300 --retries 15 "huggingface_hub[hf_xet]" gguf sentencepiece

# Re-assert after the requirements install (guards against a silent torch swap).
RUN python3 -c "import torch,sys; v=torch.__version__; c=torch.version.cuda; k=sys.argv[1]; exp=k[:-1]+'.'+k[-1]; print('POST_INSTALL_CHECK torch', v, 'cuda', c); assert v.split('+')[0] == sys.argv[2], v; assert c == exp, str(c)+' != '+exp" \
        "${TORCH_CUDA}" "${TORCH_VERSION}"

# ------------------- bootstrap copies (survive host bind-mounts at runtime)
# The portable folder bind-mounts ./models and ./custom_nodes over the image
# paths, which would hide the built-in model templates and ComfyUI-GGUF.
# Keep pristine copies here; the entrypoint seeds them into the mounts.
RUN cp -a /opt/ComfyUI/models /opt/ComfyUI/models_builtin \
    && mkdir -p /opt/ComfyUI/custom_nodes_builtin \
    && cp -a /opt/ComfyUI/custom_nodes/ComfyUI-GGUF /opt/ComfyUI/custom_nodes_builtin/ComfyUI-GGUF

RUN printf '%s\n' \
      '#!/usr/bin/env bash' \
      'set -uo pipefail' \
      'MIN="${COMFY_MIN_FREE_VRAM_MB:-8500}"' \
      'if ! command -v nvidia-smi >/dev/null 2>&1; then' \
      '  echo "[gpu-guard] REFUSE: nvidia-smi missing - GPU passthrough is not configured." >&2' \
      '  exit 3' \
      'fi' \
      'if ! nvidia-smi -L >/dev/null 2>&1; then' \
      '  echo "[gpu-guard] REFUSE: no NVIDIA GPU visible inside the container." >&2' \
      '  exit 3' \
      'fi' \
      'APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null | grep -vE "^(1|\[N/A\])," || true)"' \
      'if [ -n "${APPS}" ]; then' \
      '  if [ "${COMFY_ALLOW_FOREIGN_APPS:-0}" != "1" ]; then' \
      '    echo "[gpu-guard] REFUSE: another CUDA process already owns VRAM:" >&2' \
      '    echo "${APPS}" >&2' \
      '    echo "[gpu-guard] kill it, or set COMFY_ALLOW_FOREIGN_APPS=1 to start anyway." >&2' \
      '    exit 2' \
      '  fi' \
      '  echo "[gpu-guard] WARN: foreign CUDA processes present, COMFY_ALLOW_FOREIGN_APPS=1 so starting anyway."' \
      'fi' \
      'FREE="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d " ")"' \
      'if [ "${FREE:-0}" -lt "${MIN}" ]; then' \
      '  echo "[gpu-guard] REFUSE: ${FREE} MiB VRAM free, need ${MIN} MiB (COMFY_MIN_FREE_VRAM_MB)." >&2' \
      '  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >&2' \
      '  exit 2' \
      'fi' \
      'echo "[gpu-guard] OK: ${FREE} MiB VRAM free (minimum ${MIN} MiB)."' \
    > /opt/gpu-guard.sh \
    && chmod 0755 /opt/gpu-guard.sh

RUN printf '%s\n' \
      '#!/usr/bin/env bash' \
      'set -euo pipefail' \
      '/opt/gpu-guard.sh' \
      'CN=/opt/ComfyUI/custom_nodes' \
      'mkdir -p "$CN"' \
      'if [ -d /opt/ComfyUI/custom_nodes_builtin ]; then' \
      '  for d in /opt/ComfyUI/custom_nodes_builtin/*; do' \
      '    [ -e "$d" ] || continue' \
      '    name="$(basename "$d")"' \
      '    if [ ! -e "$CN/$name" ]; then' \
      '      cp -a "$d" "$CN/$name"' \
      '      echo "[entrypoint] seeded built-in custom node: $name"' \
      '    fi' \
      '  done' \
      'fi' \
      'exec "$@"' \
    > /opt/entrypoint.sh \
    && chmod 0755 /opt/entrypoint.sh

WORKDIR /opt/ComfyUI

# HF cache lives inside the portable tree so a copy keeps working offline.
ENV HF_HOME=/opt/ComfyUI/user/hf

EXPOSE 8188

ENTRYPOINT ["/bin/bash", "/opt/entrypoint.sh"]
CMD ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
