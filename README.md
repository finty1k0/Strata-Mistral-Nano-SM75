# Strata-Mistral-Nano-SM75

Run **Mistral 5 Nano Preview** on NVIDIA Turing GPUs with the original MXFP4 checkpoint. This community fork of [Strata](https://github.com/Niko1221/Strata/tree/4f07a6b1821ddb9f367ed113d68341d7761b1ceb) adds a dedicated Linux engine for text and image input. It uses PCIe peer copies between GPUs and computes cold experts on an AVX2 CPU.

[Linux x86-64 Tensor Core release](https://github.com/finty1k0/Strata-Mistral-Nano-SM75/releases/tag/v0.2.0-sm75) · [Build from source](docs/NEMOCHONK.md) · [Original checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Upstream README](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/README.md)

## New in the source branch

Build the [current source](docs/NEMOCHONK.md) and use the matching Python frontend for these three changes. The v0.2.0 Linux archive predates them.

- **Text prefix cache.** An exact repeat reused 36,828 of 36,829 tokens. Time to first nonempty delta fell from 22.52 s to 0.16 s. Editing the final instruction reused 32,768 tokens and took 3.48 s. Image requests bypass the cache.
- **Wide prefill beyond 32K.** The same 36,829-token input reached 1,627 tokens/s with caching disabled. The engine tiles attention sorting and protects KV rows from temporary expert storage. This removes the fast-path cutoff, not the configured context limit.
- **OpenAI-style tool calls.** The frontend accepts developer instructions, tool results, named and required function choices, and streaming tool calls. The client executes tools. A 4,005-token follow-up reused 3,991 tokens and returned the same answer in 0.66 s versus 3.06 s cold.

See the [prefix test](engine/bench/nemochonk/check_prefix.py) and [tool round trip](engine/bench/nemochonk/check_tools.py). For cold benchmarks, pass `"prefix_cache": false` in the request.

## Tensor Core update · source branch

**1,782 prompt tokens/s and 49.92 decode tokens/s** on one 10,240-token retrieval request with 1,679 generated tokens. A separate Chinese retrieval run reached 1,761.34 prompt tokens/s. The median across six short decode runs was **56.32 tokens/s**. Three 384-token runs measured 48.77, 49.69 and 51.69 tokens/s.

These client-side measurements use the four T10 system below, eight CPU threads, a 1M context allocation and a learned routing profile. Effective prefill divides input tokens by time to the first nonempty streamed delta, including reasoning. The long run took 5.746 s to that delta, 11.004 s to the first answer text and 39.34 s overall. Decode timing excludes the opening marker and first piece. This is single-request throughput without prefix reuse.

Download [v0.2.0-sm75](https://github.com/finty1k0/Strata-Mistral-Nano-SM75/releases/tag/v0.2.0-sm75) and use the included `serve.sh`, or build [the current source](docs/NEMOCHONK.md). After building, set MODEL to the checkpoint directory and run from the checkout root.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export NANO_TENSOR_DECODE=1 GOMP_SPINCOUNT=0
python terminal/serve/nemochonk.py --engine build/strata-nemochonk --model "$MODEL" \
  --devices 4 --threads 8 --wide-prefill --hot-per-layer 192 --context 1048576 \
  --vision-device 1 --profile ./nano.profile --serve --port 8095
```

Wide prefill uses FP16 Tensor Core projections with FP32 accumulation and INT8 MMA for grouped MXFP4 experts. GPU expert decode uses INT8 MMA with a DP4A fallback. Dense single-token projections, recurrent state, routing and CPU experts use other kernels. The measured configuration used **about 58.38 GiB** of combined VRAM, including KV space and temporary expert residency. Leave other GPU workloads off these cards. The earlier fixed-placement memory figures below do not describe this configuration.

To benchmark your own profile, run these commands in a second terminal with MODEL set. Generated prompts differ by seed. A fresh profile can change performance substantially.

```bash
python engine/bench/nemochonk/bench_prefill.py --prepare --report
python engine/bench/nemochonk/bench_prefill.py --report
python engine/bench/nemochonk/bench_decode.py
```

## Earlier v0.1.0 measurements

Tested on four Tesla T10 16 GiB cards, PCIe 3.0 x8 per GPU behind a switch with an x4 host uplink, no NVLink. The host used one Xeon E5-2666 v4, 128 GB DDR3 RAM and ten inference threads. Software was Debian 13, NVIDIA driver 595.91.07 and CUDA 13.0. Other SM75 GPUs including GeForce RTX 20 cards have not been benchmarked here.

### Text baseline

The earlier text-only build used a 131,072-token allocation and 208 resident experts per MoE layer. Four cards held 27.44 GiB of model weights and used 29.55 GiB total according to nvidia-smi. Cold experts occupied 26.50 GiB of host RAM. Five short multilingual and coding prompts supplied the initial routing profile.

| Greedy request | Input tokens | Generated tokens | Time to first logits | Decode tokens/s | GPU expert hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Capital of France | 29 | 22 | 0.714 s | 21.99 | 82.87% |
| Addition in Chinese | 31 | 24 | 0.822 s | 21.91 | 87.55% |
| Explain the blue sky in Chinese | 24 | 116 | 0.605 s | 21.47 | 82.13% |
| Repeat the first prompt | 29 | 22 | 0.777 s | 22.08 | 82.87% |

Decode rate counts generated tokens after the first, including reasoning and EOS, divided by decode time. These are individual short runs at batch size one. A separate 2,444-token retrieval prompt crossed the sparse attention threshold and recovered the code at the start in 62.62 s including 40 output tokens. A fresh profile will have different hit rates.

### Vision build

The vision-enabled run allocated 1,048,576 positions with 192 resident experts per MoE layer. It used 29.154 GiB of weights across the GPUs, plus KV cache and workspaces, and 27.891 GiB of CPU experts. Startup took 77.3 s. The following are end-to-end times, including prompt processing and generation.

| Request | Input tokens | Generated tokens | Elapsed |
| --- | ---: | ---: | ---: |
| Single-image OCR | 74 | 34 | 3.53 s |
| Two-image OCR | 124 | 82 | 6.97 s |
| RGBA image description | 689 | 103 | 24.69 s |
| Text arithmetic | 27 | 18 | 1.56 s |

A synthetic one-layer test verified the 2,048 selected positions at 4K, 128K and 1M on all four cards. The 1M figure is a capacity and kernel check. Full-model inference on a million-token prompt has not been measured.

## Quick start with the earlier Linux release

Use Linux x86-64 with AVX2, FMA and F16C, a CUDA 13 compatible driver, the CUDA 13 runtime and cuBLAS, and libgomp. The binary targets SM75. Use the original four consolidated safetensors shards, index, params.json and tekken.json. Download the weights separately under the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).

For this legacy example, download the archive and SHA256SUMS from [v0.1.0](https://github.com/finty1k0/Strata-Mistral-Nano-SM75/releases/tag/v0.1.0-sm75) into the same directory. The example uses four cards and one chat session.

```bash
sha256sum -c SHA256SUMS
tar -xzf strata-nano-v0.1.0-linux-x86_64-sm75.tar.gz
cd strata-nano-v0.1.0-linux-x86_64-sm75
ldd ./strata-nemochonk
./strata-nemochonk --self-test
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
python nemochonk.py --engine ./strata-nemochonk --model "$MODEL" \
  --devices 4 --threads 10 --hot-per-layer 192 --context 131072 \
  --vision-device 1 --profile ./nano.profile --serve --port 8095
```

In a second terminal, wait for the health endpoint to return ok.

```bash
curl -fsS http://127.0.0.1:8095/health
curl -fsS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"What is 37 + 28?"}],"max_tokens":256}'
```

For text only, omit `--vision-device 1`. For a local image, replace `--serve --port 8095` with `--image photo.jpg --prompt "Describe this image."`. The server binds to loopback without authentication. Use SSH forwarding for remote clients.

## v0.1.0 implementation and limits

- The 40 decoder blocks are split at 11, 20 and 29. Each GPU owns seven MoE layers and two sparse attention caches. Strata probes P2P and falls back to host staging.
- The GPU decodes packed E2M1 values in registers and uses DP4A with INT8 activations. CPU experts use Strata MXFP4 × Q8_0 AVX2 kernels. The numerical path differs from the [official Mistral implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview).
- Each layer selects ten of 512 routed experts plus a shared expert. The profile stores aggregate counts and changes placement on the next launch.
- This experimental target handles a single active request. Tool calling, MTP, prefix reuse and integration with the upstream desktop picker are out of scope for this release.

The source retains the [upstream MIT license](LICENSE). The release excludes model weights, deployment credentials, private profiles and machine logs.
