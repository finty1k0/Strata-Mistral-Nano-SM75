# Mistral 5 Nano Preview on Strata

This checkout adds an opt-in CUDA text and vision engine for the original
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
consolidated checkpoint. It uses Strata's CPU quantization library, safetensors
reader and multi-GPU transports. Existing targets and their defaults stay unchanged.
The Desktop model picker and `strata launch` do not select this experimental target.

## Build on the tested Linux host

Use an x86-64 host with AVX2, F16C and FMA, CMake 3.24 or newer, Ninja, OpenMP and
the NVIDIA CUDA toolkit with cuBLAS. The tested target is SM75. Run from the checkout root.

```sh
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_TESTS=ON
cmake --build build -j 6 --target strata-nemochonk strata-topo quant_selftest mgpu_transport_test mgpu_probe_test nano_context_test nano_vision_probe
ctest --test-dir build -R '^(nano_self_test|nano_context_test|mgpu_transport_test|mgpu_probe_test|quant_selftest)$' --output-on-failure
build/strata-topo --devices 0,1,2,3 --no-doorbell --json --out topo.json
```

The frontend needs `mistral-common` with Tekken v15 and tiktoken support.
The vision path uses Pillow, NumPy and the OpenCV image processor in mistral-common.
The HTTP option also needs FastAPI and Uvicorn. The tested versions are
mistral-common 1.13.1, FastAPI 0.136.3 and Uvicorn 0.55.0. No PyTorch dependency is
required by the native engine. Set `MODEL` to the directory containing `params.json`,
`tekken.json`, the index and all four safetensors shards.

```sh
export MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
python terminal/serve/nemochonk.py --engine build/strata-nemochonk --model "$MODEL" \
  --devices 4 --threads 10 --hot-per-layer 192 --context 1048576 --vision-device 1 \
  --profile ./nano.profile --prompt 'What is the capital of France?'
```

Replace `--prompt '...'` with `--serve --port 8095` for a persistent server on
loopback. The CLI displays the final answer only. Include enough output tokens
for both reasoning and the answer. The settings are low effort and greedy by
default. Use `temperature=1`, `top_p=1`, `min_p=0.005` for the model card's sampling
settings.

```sh
curl -fsS http://127.0.0.1:8095/health
curl -fsS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"What is 37 + 28?"}],"max_tokens":256}'
```

The OpenAI-style chat endpoint handles system, user and assistant messages, one
generation at a time. It supports SSE streaming, reasoning_effort, temperature,
top_p, min_p, seed and max_tokens. The frontend separates the model's reasoning
into `reasoning_content`. It also exposes `GET /v1/models`. Use SSH port forwarding
for a different client machine. No API key or TLS layer is built in.

## Images

With `--vision-device 1`, GPU 1 holds the Pixtral tower. The flag accepts an
ordinal within the split. Omit it or set it to -1 for a text-only process.
Pass `--image /path/to/photo.jpg` alongside `--prompt` for a local file.
The HTTP endpoint accepts user content arrays with text and image_url parts.
Use base64 data URLs for images. It does not fetch arbitrary remote URLs or
read client-supplied server paths. Each request accepts up to eight still
PNG, JPEG, WebP or BMP files. Inputs are limited to 32 MiB and 32 megapixels
per image, 64 megapixels in total.

Mistral's tokenizer handles resizing, CLIP normalization and image markers.
The native JSON request carries a list named `images`, each with `height`,
`width` and base64 `chw_f16` (normalized RGB, row-major planes, little-endian
FP16). Only image marker ID 10 is replaced by a feature. Row separators 12
and image terminators 13 keep their learned text embeddings. The model checks
each grid, then broadcasts one 3072-element projected feature to all three
residual streams. The tower performs 30 bidirectional attention and SwiGLU
blocks with axial 2D RoPE. Query tiles limit temporary storage. The merger
combines each 2×2 group in channel-first order before the GELU adapter.

The weights stay in BF16 and expand one matrix at a time for FP32 cuBLAS.
The encoder supports at most 1540×1540 processed pixels per image. A 28×28
pixel cell contributes one feature token, with another token per grid row.
The largest single image needs 3025 feature tokens plus 55 delimiters.

## Placement

The four-card split is fixed at decoder blocks 11, 20 and 29. Each card owns seven
MoE layers, two MQA caches and only its local GDP state. The two end cards carry
the input embedding and output projection respectively. Strata probes each link,
uses verified peer copies and falls back to pinned host memory if necessary.
`--host-staged` disables the peer path. Choose device order with
`CUDA_VISIBLE_DEVICES`. The counts 1, 2 and 3 have alternate static splits and
need their own memory budget.

The GPU holds 9.310 GiB of BF16 backbone weights. Each additional hot slot per
MoE layer costs 28 × 3.1875 MiB across the four cards. A setting of 192 slots
keeps 29.154 GiB of weights on GPU including 3.110 GiB for vision, and 27.891 GiB
of routed weights in RAM. An expert lives in one tier. Unused FP8 quantization
metadata and MTP tensors are skipped. Each session allocates 10 KiB per position for all
eight attention layers together, plus fixed state and temporary workspaces.
The engine checks the original checkpoint layout and reads its weights without
creating a second checkpoint.

An optional profile contains aggregate expert counts, no token IDs. Each new
process reads the profile and places the highest-count experts on GPU. Without
one, IDs 0 through the requested hot count minus one go to the GPU. The counts
are saved after each completed request for the next launch. Use one profile per
engine process. Changing the placement requires restarting the engine.

For a separate GPU memory check, `build/src/nemochonk/nano_context_test --full`
fills synthetic sparse attention caches at 4096, 131072 and 1048576 positions.
It checks the selected 2048 positions and compares the attention output to a
CPU reference. This measures one layer and does not evaluate a long document.

## Arithmetic and scope

The [Mistral reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
defines the layer layout, Gated DeltaProduct, shortcut routing and the
three-stream residual. SM75 uses BF16 storage expanded in registers for FP32
matrix-vector products, FP32 recurrent state and residuals, and BF16 K, V and
index keys. The expert matrices keep the checkpoint's E2M1 codes and E8M0
scales. Activations use Q8_0, with AVX2 on CPU and DP4A on GPU. These choices
change rounding and can change token selection compared with the official MXFP8
path. This engine does not implement tools, MTP, concurrent sessions or
prefix reuse. Every request starts from a fresh recurrent state.

For token-level debugging the native process reads newline-delimited JSON
from stdin. Send `{"ids":[1,3,21424,4],"max_tokens":32,"chunk":8,"top":5}`.
An initial ready event precedes token events and a final statistics event. Set
`chunk` to 1, 2, 4 or 8 to compare prefill paths. A generated EOS counts toward
the output length. Standard error contains startup and placement diagnostics.
