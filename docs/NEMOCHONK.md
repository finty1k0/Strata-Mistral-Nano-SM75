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
cmake --build build -j 6 --target strata-nemochonk strata-topo quant_selftest mgpu_transport_test mgpu_probe_test nano_context_test nano_vision_probe nano_parallel_test nano_wide_test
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
export NANO_TENSOR_DECODE=1
python terminal/serve/nemochonk.py --engine build/strata-nemochonk --model "$MODEL" \
  --devices 4 --threads 8 --wide-prefill --hot-per-layer 192 --context 1048576 --vision-device 1 \
  --profile ./nano.profile --prompt 'What is the capital of France?'
```

Replace `--prompt '...'` with `--serve --port 8095` for a persistent server on
loopback by default. Set `NANO_HOST=0.0.0.0` to listen on all IPv4 interfaces on a trusted network. The CLI displays the final answer only. Reasoning and the answer share a 131072-token limit.
If omitted, the output budget is the smaller of that limit and the remaining context. The settings are low effort and greedy by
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

## OpenAI function calling

Use the current Python frontend with the Tensor Core binary. The original
v0.2.0 archive predates this frontend change. Set the client model to
`mistral-5-nano` and use the Chat Completions endpoint.

The frontend merges developer and system instructions and encodes tools
using the native Tekken v15 markers. It accepts `auto`, `none`, `required`
and named function choices. Return the assistant message including its
`tool_calls` and any `reasoning_content`, followed by one tool message per
call with the matching `tool_call_id`. A tool result without a corresponding
call is rejected. The client is responsible for validating permissions,
executing tools and submitting their results.

Streaming responses emit each complete JSON argument object in an indexed
tool delta after generation ends. A length-limited response does not expose
an incomplete tool call. Run `python engine/bench/nemochonk/check_tools.py`
against the local server for a mock weather-tool round trip.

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
MoE layers, two MQA caches and only its local GDP state. The first card carries
the input embedding. Strata probes each link,
uses verified peer copies and falls back to pinned host memory if necessary.
`--host-staged` disables the peer path. Choose device order with
`CUDA_VISIBLE_DEVICES`. The counts 1, 2 and 3 have alternate static splits and
need their own memory budget.

### Decode on four peer-connected cards

`--parallel-dense` partitions the combined GDP Q/K/V/gate projection, the
four dense FFNs and the vocabulary head by output row across all four cards.
Each dot product uses its original FP32 reduction. Only inputs and output rows
move over PCIe. In the basic split the shared expert, routed experts and recurrent state stay
on the card responsible for their block. Without the flag the last GPU
owns the entire output head. A failed peer-data check, a measured directed
link below 4 GB/s, a different device count or `--host-staged` selects the
local path. Check the startup log for the chosen path.

CUDA 12+ builds use grid-constant arguments for the MXFP4 expert kernels.
Greedy generation without top scores reads back the winning token ID. Sampling
and top-score requests still retrieve all logits. With GCC's OpenMP runtime,
`GOMP_SPINCOUNT=0` lets idle CPU workers sleep. Tune with your own workload.

For timing diagnostics set `NANO_DECODE_TRACE=1`. The process samples single-token
steps every 16 epochs and prints aggregate CUDA event intervals in milliseconds.
The hot interval includes any dispatch delay. Cold wait measures the uncovered
part of host work and upload, not total host computation. Wall time excludes
sampling and frontend work. No prompts or generated tokens are logged by this
instrumentation.

With tests enabled, build `nano_parallel_test` and run
`build/src/nemochonk/nano_parallel_test "$MODEL"` to compare serial and
four-device BF16 projections byte for byte. This test requires the weights
and four peer-capable devices. It is separate from the normal test suite.

The GPU holds 9.310 GiB of BF16 backbone weights. Each additional hot slot per
MoE layer costs 28 × 3.1875 MiB across the four cards. A fixed setting of 192 slots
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

### Cold expert dispatch

The CPU kernel reads two packed MXFP4 blocks together. Separate exponent
storage keeps the 32-byte code loads contiguous. W1 produces 64 intermediate
values per task, then quantizes and prepares them for W2 immediately. The
AVX2 path uses the same two accumulation chains and final reduction as the
Strata reference dot. The self-test compares each row of both projections.

Three configurations are available for the four-card system.

| Flags | Expert placement |
| --- | --- |
| `--parallel-dense` | Fixed resident count, same GPU as the current layer |
| `--peer-experts` | Fixed count, experts run on GPU (stage + 2) modulo 4 |
| `--elastic-experts` | Peer scheduling with automatic resident counts |

The last two modes enable dense splitting as well. With verified P2P, the
second GPU runs resident experts while the layer GPU processes attention and
the shared FFN. The CPU works on the remaining experts. Sending latent input
and the individual results leaves the weighted reduction on the layer GPU.
The stream waits only when the results are needed. If peer checks fail the
engine uses local expert banks with the configured base count.

Elastic placement happens at load time after KV, vision, transport and
workspace allocations. It reserves 1152 MiB on each GPU, another 128 MiB on
GPU 0 and another 1408 MiB on the vision device. It rounds the available
slots down to groups of eight per layer, capped at 512. In elastic mode
`--hot-per-layer` is a minimum. Insufficient space triggers a startup error
before the next bank is allocated. Decreasing the minimum only helps on a
card too small to hold the base slots. Use fixed mode to cap consumption.

The example launcher uses `NANO_EXPERT_MODE=elastic`. Set it to `peer` or
`local` to keep the old memory budget. Moving experts between GPU and CPU
can change floating-point rounding and generated sequences, even at zero
temperature. Keep the same profile and slot counts for exact comparisons.

### Long prompt prefill

With four stages and `--pipeline-prefill`, a single prompt of at least 64
tokens can occupy all four stages at once. Each stage processes eight-token
chunks in sequence. Strata transport events protect the GPU buffers and a
bounded handoff orders host-side submissions. The final chunk and generation
run through the ordinary path. GPU workers and cold-expert tasks share an
OpenMP team, bounded by the available CPU count and `threads + 4`. Cold
experts reduce in route order. Cancellation closes the input to the pipeline
and drains the outstanding chunks before the next request resets its state.

The example launcher enables this with `NANO_PIPELINE_PREFILL=1`. Set it to
zero before startup to compare the original sequential path on the same
prompt and the same frozen expert profile. Use `prefix_cache: false` in the JSON request for a cold measurement.

### Turing Tensor Core paths

The optimized example above enables `--wide-prefill` and `NANO_TENSOR_DECODE=1`.
The former implies pipeline, elastic experts and row splitting. On four
peer-connected GPUs, uncached suffixes of at least 512 tokens run in
blocks of 128 (below 4,096 tokens) or 256. Short tails, the final logits
and prompts outside that range use the small kernels. Dense products in
wide blocks convert BF16 weights and FP32 inputs to FP16 with FP32
accumulation. A warp shares each routed expert across up to eight tokens.
Each pair of signed INT8 m8n8k16 operations covers one MXFP4 scale group.
The segmented attention sort masks future positions before selecting keys.
Four MQA heads share each KV read. The batched attention test compares
all outputs against scalar execution, including the 2,048-key boundary.

For wide prefill each stage holds local FP16 copies of the other cards'
rows of its GDP input projections and dense FFNs. The local BF16 shard
is converted for each batch. This removes inter-stage waits for those
projections. Expert and stage-boundary transfers still use PCIe. Decode
uses the original distributed BF16 shards. Reserving replicas leaves
fewer expert slots and can shift individual experts between CPU and GPU.

At positions above 32,768, only attention sorting is tiled to fit the
allocated workspace. The wide matrix batches remain active up to the
configured context. KV rows above 32,768 can also hold temporary expert
copies. Before submission, every overlapping slot, including a partial slot,
is removed from the expert map and served from RAM. After a shorter request
only slots beyond its protected KV range can be repopulated. Pixtral
projections stream from RAM in wide mode.

### Text prefix cache

The engine keeps one token history in process memory. It reuses exact
token prefixes, including model settings, tools and assistant history.
Unchanged KV rows remain on their owning cards. Up to 16 checkpoints of
the FP32 GDP recurrent and convolution state are retained in host RAM
(about 483 MiB after trimming). Each hit restores the last complete cut
before the first difference. At least one token is processed to get logits.
A changed template or an early edit may reduce hits. The cache does not
store or replay a sampled answer.

Use a distinct `prompt_cache_key` per conversation, or set `user` as a
fallback namespace. Requests without either share the default namespace.
Changing the key, including images, disabling caching, or restarting
invalidates the previous history. For shared deployments isolate untrusted
clients and disable reuse with `"prefix_cache": false` when appropriate.
The cache key is not authentication. On cancellation only completed states
survive. A request error invalidates the cache.

Read `usage.prompt_tokens_details.cached_tokens` in the chat response.
For SSE request `"stream_options": {"include_usage": true}`. The native
done event includes `cached_tokens`. The total prompt count still includes
the reused tokens. Run `python engine/bench/nemochonk/check_prefix.py`
against a local service to test cold, repeated, edited and extended inputs.

Decode uses separate INT8 MMA instructions for the two matrices of each
GPU-routed expert. An 8 by 8 tile pairs eight K32 groups. The diagonal
contains the matching dot products. Restoring each to its original lane
keeps the DP4A scale and FP32 reduction order. Set `NANO_TENSOR_DECODE=0` to compare DP4A. The bare executable defaults to DP4A.
Run `nano_wide_test MODEL_DIR` to compare the two decode kernels and the
grouped prefill implementation with actual checkpoint weights.

## Arithmetic and scope

The [Mistral reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
defines the layer layout, Gated DeltaProduct, shortcut routing and the
three-stream residual. SM75 uses BF16 storage expanded in registers for FP32
matrix-vector products, FP32 recurrent state and residuals, and BF16 K, V and
index keys. The expert matrices keep the checkpoint's E2M1 codes and E8M0
scales. Activations use Q8_0, with AVX2 on CPU and IMMA or DP4A on GPU. These choices
change rounding and can change token selection compared with the official MXFP8
path. This engine does not implement server-side tool execution, MTP, concurrent sessions or
persistent disk caching.

For token-level debugging the native process reads newline-delimited JSON
from stdin. Send `{"ids":[1,3,21424,4],"max_tokens":32,"chunk":8,"top":5}`.
An initial ready event precedes token events and a final statistics event. Set
`chunk` to 1, 2, 4 or 8 to compare prefill paths. A generated EOS counts toward
the output length. Standard error contains startup and placement diagnostics.
