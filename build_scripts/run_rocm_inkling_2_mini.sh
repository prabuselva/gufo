#!/bin/bash
#
# Inkling-2-Mini-UD-Q4_K_XL (Strix Halo, gfx1151): serve with the DFlash2
# drafter (gufo-org/Inkling-2-Mini-DFlash2-GGUF; verified 2026-12-02:
# speculative decoding gave 157 vs 49 tok/s on tg128).
#
# Override the binary with GUFO_BIN (default build/release/gufo).
# Set SPEC=off in the environment to serve plain (no drafter).
#
# Usage: ./build_scripts/run_rocm_inkling_2_mini.sh
# Server: OpenAI/Anthropic-compatible HTTP; check http://127.0.0.1:8083/v1/models
# Stop the resident serve (same port) before launching.
#   curl -s http://127.0.0.1:8083/v1/chat/completions -H 'content-type: application/json' \
#     -d '{"model":"<id from /v1/models>","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"temperature":0}'
#
# Key serve options (see gufo serve llm --help):
#   -m, --model <PATH>       Inkling 2 Mini target GGUF
#   --mmproj <PATH>          Inkling vision sidecar (mmproj-BF16.gguf beside the model)
#   -c, --context <N>        Maximum context tokens (model supports 1M; keep 131072)
#   -n, --max-tokens <N>     Default new-token limit (keep 32768 = 32k)
#   -p, --port <N>           Port to listen on (8083; stop the resident serve first)
#   --speculative <MODE>     dflash2 uses the separate drafter GGUF below
#   --dflash-model <PATH>    Inkling-2-Mini-DFlash2-Q4_K_M.gguf (serving quant)
#   -v, --verbose            Verbose logging

export HIP_PATH=/opt/rocm
export ROCM_PATH=/opt/rocm
export HIP_PLATFORM=amd
export HIP_CLANG_PATH=/opt/rocm/llvm/bin
export HIP_INCLUDE_PATH=/opt/rocm/include
export HIP_LIB_PATH=/opt/rocm/lib
export HIP_DEVICE_LIB_PATH=/opt/rocm/lib/llvm/amdgcn/bitcode
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:${LIBRARY_PATH:-}
export CPATH=/opt/rocm/include:${CPATH:-}
export PKG_CONFIG_PATH=/opt/rocm/lib/pkgconfig:${PKG_CONFIG_PATH:-}

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DIR="/home/praburaja/projects/llm/models/gguf/inkling-2-mini-gguf"
MODEL="${MODEL:-$DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf}"
MMPROJ="${MMPROJ:-$DIR/mmproj-BF16.gguf}"
DFLASH="${DFLASH:-$DIR/Inkling-2-Mini-DFlash2-Q4_K_M.gguf}"
GUFO_BIN="${GUFO_BIN:-build/release/gufo}"
SPEC="${SPEC:-dflash2}"
PORT="${PORT:-8083}"

args=(serve llm -v -i "0.0.0.0" -p "$PORT" -c 131072 -n 32768
      --model "$MODEL" --mmproj "$MMPROJ")
if [[ "$SPEC" != "off" ]]; then
  args+=(--speculative "$SPEC" --dflash-model "$DFLASH")
fi

exec "${GUFO_BIN}" "${args[@]}"
