"""Mistral 5 Nano Preview image and text CLI and local chat API for strata-nemochonk.

Use the checkpoint's own Tekken tokenizer, model settings and chat formatting.
One subprocess and one active request. NANO_HOST overrides the loopback default.
"""
import argparse
import asyncio
import base64
from io import BytesIO
import codecs
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import sys
import time
import uuid
from contextlib import asynccontextmanager

from mistral_common.protocol.instruct.messages import AssistantMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

MODEL_ID = "mistral-5-nano"
MAX_OUTPUT = 131072
BEGIN_THINK, END_THINK, EOS = 34, 35, 2
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 32 << 20
MAX_PIXELS = 32_000_000


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def local_image_url(path):
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("Image file exceeds 32 MiB")
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def decode_image(source):
    # Do not delegate file or network URLs from an HTTP user to the tokenizer.
    from PIL import Image, ImageOps
    if isinstance(source, dict):
        source = source.get("url")
    if not isinstance(source, str) or not source.startswith("data:image/"):
        raise ValueError("image_url requires a base64 image data URL")
    header, sep, data = source.partition(",")
    if not sep or not header.lower().endswith(";base64") or len(data) > (MAX_IMAGE_BYTES+2)//3*4:
        raise ValueError("Invalid or oversized image data URL")
    try:
        blob = base64.b64decode(data, validate=True)
        if len(blob) > MAX_IMAGE_BYTES:
            raise ValueError
        with Image.open(BytesIO(blob), formats=("PNG", "JPEG", "WEBP", "BMP")) as image:
            if image.width*image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                raise ValueError
            return ImageOps.exif_transpose(image)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Invalid image. Use a still PNG, JPEG, WebP or BMP up to 32 megapixels") from exc


def multimodal_messages(messages, allow_images):
    result = []
    image_count = pixels = 0
    systems = []
    pending = {}
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] must be an object")
        role, content = m.get("role"), m.get("content")
        if role == "developer":
            role = "system"
        if role not in ("user", "system", "assistant", "tool", "function"):
            raise ValueError(f"Unsupported messages[{i}].role")
        if isinstance(content, list) and role != "user":
            if any(not isinstance(x, dict) or x.get("type") not in ("text", "input_text", "output_text")
                   or not isinstance(x.get("text"), str) for x in content):
                raise ValueError(f"Expected text in messages[{i}]")
            content = "".join(x["text"] for x in content)
        if role == "system":
            if not isinstance(content, str):
                raise ValueError("Expected text instructions")
            systems.append(content)
            continue
        if role in ("tool", "function"):
            key = m.get("tool_call_id")
            if role == "function":
                key = next((k for k, name in pending.items() if name == m.get("name")), None)
            if not isinstance(key, str) or key not in pending:
                raise ValueError(f"messages[{i}] must match a preceding assistant tool_call_id")
            if not isinstance(content, str):
                content = dumps(content)
            pending.pop(key)
            result.append({"role": "tool", "tool_call_id": key, "content": content})
            continue
        if pending:
            raise ValueError("Missing tool result before next message")
        if role == "assistant":
            calls = m.get("tool_calls") or []
            if m.get("function_call") and not calls:
                calls = [{"id": uuid.uuid4().hex[:9], "function": m["function_call"]}]
            if not isinstance(calls, list) or (content is not None and not isinstance(content, str)):
                raise ValueError("Invalid assistant history")
            entry = {"role": role, "content": content}
            if calls:
                entry["tool_calls"] = []
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    raise ValueError("Invalid function call")
                key = call.get("id")
                if not isinstance(key, str) or not key or key in pending:
                    raise ValueError("Missing or duplicate tool call ID")
                pending[key] = fn["name"]
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                if not isinstance(args, dict):
                    raise ValueError("Function arguments must be a JSON object")
                entry["tool_calls"].append({"id": key, "type": "function",
                    "function": {"name": fn["name"], "arguments": dumps(args)}})
            thought = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(thought, str):
                entry["reasoning_content"] = thought
            try:
                result.append(AssistantMessage.from_openai(entry))
            except Exception as exc:
                raise ValueError(f"Invalid assistant message at index {i}") from exc
            continue
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise ValueError("content must be a string or a nonempty list")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Invalid content part")
            if part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str):
                parts.append(TextChunk(text=part["text"]))
            elif part.get("type") == "image_url":
                if not allow_images or role != "user":
                    raise ValueError("Image parts require vision enabled and a user message")
                image_count += 1
                if image_count > MAX_IMAGES:
                    raise ValueError("At most 8 images are supported per request")
                image = decode_image(part.get("image_url"))
                pixels += image.width * image.height
                if pixels > 2 * MAX_PIXELS:
                    raise ValueError("Total image input exceeds 64 megapixels")
                parts.append(ImageChunk(image=image))
            else:
                raise ValueError("Expected a text or image_url content part")
        result.append({"role": role, "content": parts if role == "user" else
                       "".join(part.text for part in parts)})
    if pending:
        raise ValueError("Missing tool result at end of history")
    if systems:
        result.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    return result


def tool_spec(body):
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    functions = {}
    for item in tools:
        fn = item.get("function") if isinstance(item, dict) and item.get("type") == "function" else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not re.fullmatch(
                r"[A-Za-z0-9_.:-]{1,256}", fn["name"]):
            raise ValueError("Expected a named function tool")
        name = fn["name"]
        if name in functions:
            raise ValueError("Duplicate function name")
        functions[name] = {"type": "function", "function": {
            "name": name, "description": fn.get("description") or "",
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}}}}
    choice = body.get("tool_choice")
    if choice is None:
        choice = "auto"
    if choice == "none":
        return [], False
    if isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if choice.get("type") != "function" or not isinstance(name, str) or name not in functions:
            raise ValueError("tool_choice must name an available function")
        return [functions[name]], True
    if choice not in ("required", "auto") or (choice == "required" and not functions):
        raise ValueError("Invalid tool_choice or missing tools")
    return list(functions.values()), choice == "required"


class Calls:
    """Tekken v15 emits [TOOL_CALLS]name[ARGS]{...} once per call."""
    def __init__(self, names, required, parallel):
        self.names, self.parallel = names, parallel
        self.name = names[0] if required and len(names) == 1 else ""
        self.active = required
        self.arguments = "" if self.name else None
        self.items = []

    def consume(self, token, piece):
        if token == 9:
            if not self.names:
                raise RuntimeError("Unexpected tool call without available tools")
            if self.active:
                self.finish()
            self.active, self.name, self.arguments = True, "", None
        elif self.active:
            if token == 32 and self.arguments is None:
                self.arguments = ""
            elif self.arguments is None:
                self.name += piece
            else:
                self.arguments += piece
        return self.active

    def finish(self):
        name = self.name.strip()
        if name not in self.names or self.arguments is None:
            raise RuntimeError("Model produced an unknown or incomplete tool call")
        try:
            obj = json.loads(self.arguments)
            if not isinstance(obj, dict):
                raise ValueError
            args = dumps(obj)
        except ValueError as exc:
            raise RuntimeError("Model produced invalid tool arguments") from exc
        if not self.items or self.parallel:
            self.items.append({"id": "call_" + uuid.uuid4().hex[:20], "type": "function",
                               "function": {"name": name, "arguments": args}})


class Engine:
    def __init__(self, options):
        self.options = options
        self.process = None
        self.lock = asyncio.Lock()
        self.tokenizer = MistralTokenizer.from_file(str(options.model / "tekken.json"))
        self.vocab = self.tokenizer.instruct_tokenizer.tokenizer

    def encode(self, body):
        if body.get("model", MODEL_ID) != MODEL_ID:
            raise ValueError("Select model " + MODEL_ID)
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        messages = multimodal_messages(messages, self.options.vision_device >= 0)
        if body.get("n", 1) != 1 or body.get("logprobs"):
            raise ValueError("Use n=1 and omit logprobs")
        tools, required = tool_spec(body)
        names = [x["function"]["name"] for x in tools]
        parallel = body.get("parallel_tool_calls", True)
        if not isinstance(parallel, bool):
            raise ValueError("parallel_tool_calls must be boolean")
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or any(not isinstance(x, str) or not x for x in stops):
            raise ValueError("Invalid stop sequence")
        effort = body.get("reasoning_effort") or "low"
        effort = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}.get(effort, effort)
        if effort not in ("low", "high", "max"):
            raise ValueError("reasoning_effort must be low, high or max")
        try:
            chat = ChatCompletionRequest(messages=messages, reasoning_effort=effort,
                                         tools=tools or None, parallel_tool_calls=parallel)
            encoded = self.tokenizer.encode_chat_completion(chat)
            ids = list(encoded.tokens)
            if required:
                ids.append(9)
                if len(names) == 1:
                    ids.extend(self.vocab.encode(names[0], bos=False, eos=False))
                    ids.append(32)
        except Exception as exc:
            raise ValueError("Invalid Mistral chat history") from exc
        remaining = min(MAX_OUTPUT, self.options.context - len(ids))
        if remaining <= 0:
            raise ValueError(f"Prompt has {len(ids)} tokens and exceeds the context")
        budget = body.get("max_completion_tokens")
        if budget is None:
            budget = body.get("max_tokens")
        params = dict(ids=ids, max_tokens=remaining if budget is None else budget,
                      temperature=body.get("temperature", 0.0),
                      top_p=body.get("top_p", 1.0), min_p=body.get("min_p", 0.005),
                      seed=body.get("seed", 0))
        for key, lo, hi in (("temperature", 0, 10), ("min_p", 0, 1), ("top_p", 0, 1),
                            ("max_tokens", 1, remaining), ("seed", 0, 2**31 - 1)):
            value = params[key]
            kinds = (int,) if key in ("max_tokens", "seed") else (int, float)
            if type(value) not in kinds or not lo <= value <= hi or (key == "top_p" and not value):
                raise ValueError(f"Invalid {key} for {len(ids)} prompt tokens, limit {hi}")
        if encoded.images:
            import numpy as np
            packed = []
            for frame in encoded.images:
                chw = np.ascontiguousarray(frame, dtype="<f2")
                c, h, w = chw.shape
                if c != 3 or h % 28 or w % 28 or max(h, w) > 1540:
                    raise ValueError("Unexpected normalized image dimensions")
                packed.append({"height": h, "width": w,
                               "chw_f16": base64.b64encode(chw).decode("ascii")})
            params["images"] = packed
        enabled = body.get("prefix_cache", True)
        key = body.get("prompt_cache_key") or body.get("user") or ""
        if not isinstance(enabled, bool) or not isinstance(key, str) or len(key) > 512:
            raise ValueError("Invalid prefix_cache or prompt_cache_key")
        params.update(prefix_cache=enabled, prompt_cache_key=key)
        params["_compat"] = (names, required, parallel, stops)
        return params

    async def start(self):
        o = self.options
        cmd = [str(o.engine.resolve()), "--model", str(o.model.resolve()),
               "--devices", str(o.devices), "--context", str(o.context),
               "--hot-per-layer", str(o.hot_per_layer), "--threads", str(o.threads)]
        if o.profile:
            cmd += ["--profile", str(o.profile.resolve())]
        if o.host_staged:
            cmd += ["--host-staged"]
        if o.parallel_dense:
            cmd += ["--parallel-dense"]
        if o.pipeline_prefill:
            cmd += ["--pipeline-prefill"]
        if o.wide_prefill:
            cmd += ["--wide-prefill"]
        if o.elastic_experts:
            cmd += ["--elastic-experts"]
        elif o.peer_experts:
            cmd += ["--peer-experts"]
        if o.vision_device >= 0:
            cmd += ["--vision-device", str(o.vision_device)]
        env = os.environ.copy()
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.setdefault("OMP_PROC_BIND", "close")
        env.setdefault("OMP_NUM_THREADS", str(o.threads))
        self.process = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=env)
        status = await self._event()
        if (not status.get("ready") or status.get("context") != o.context
                or status.get("vision_device", -1) != o.vision_device):
            raise RuntimeError("Unexpected Strata initialization response")

    async def _event(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Strata exited with code {await self.process.wait()}")
        return json.loads(line)

    async def close(self):
        if self.process and self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 10)
            except asyncio.TimeoutError:
                self.process.terminate()
                await self.process.wait()

    async def _cancel(self):
        try:
            if self.process.returncode is None and hasattr(signal, "SIGUSR1"):
                self.process.send_signal(signal.SIGUSR1)
            while True:
                evt = await self._event()
                if evt.get("done") or "error" in evt:
                    break
        finally:
            self.lock.release()

    async def generate(self, params):
        params = params.copy()
        names, required, parallel, stops = params.pop("_compat", ([], False, True, []))
        calls = Calls(names, required, parallel)
        pending_text = ""
        generated = 0
        await self.lock.acquire()
        sent, complete = False, False
        try:
            if self.process.returncode is not None:
                raise RuntimeError("Engine is no longer running")
            self.process.stdin.write((dumps(params) + "\n").encode())
            sent = True
            await self.process.stdin.drain()
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            field = "content"
            while True:
                event = await self._event()
                if event.get("done") or "error" in event:
                    complete = True
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    last = decoder.decode(b"", final=True)
                    if pending_text:
                        yield "content", pending_text
                    if calls.active and event["finish_reason"] == "stop":
                        calls.finish()
                        event["finish_reason"] = "tool_calls"
                        yield "tool_calls", calls.items
                    elif last and not calls.active:
                        yield field, last
                    yield "done", event
                    break
                token = event["token"]
                generated += 1
                if token in (BEGIN_THINK, END_THINK) and not calls.active:
                    last = decoder.decode(b"", final=True)
                    if last:
                        yield field, last
                    decoder.reset()
                    field = "reasoning_content" if token == BEGIN_THINK else "content"
                elif token != EOS:
                    text = decoder.decode(self.vocab.id_to_byte_piece(token))
                    if field == "content" and calls.consume(token, text):
                        continue
                    if field == "content" and stops:
                        pending_text += text
                        hit = min((pending_text.index(x) for x in stops if x in pending_text), default=-1)
                        if hit >= 0:
                            if hit:
                                yield field, pending_text[:hit]
                            yield "done", dict(finish_reason="stop", prompt_tokens=len(params["ids"]),
                                               completion_tokens=generated)
                            break
                        keep = max((n for x in stops for n in range(1, min(len(x), len(pending_text)+1))
                                    if pending_text.endswith(x[:n])), default=0)
                        cut = len(pending_text)-keep
                        text, pending_text = pending_text[:cut], pending_text[cut:]
                    if text:
                        yield field, text
        finally:
            if sent and not complete and self.process.returncode is None:
                # Drain the in-flight response before letting another chat enter.
                self.drain_task = asyncio.create_task(self._cancel())
            else:
                self.lock.release()


def usage(stats):
    return {"prompt_tokens": stats["prompt_tokens"], "completion_tokens": stats["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": stats.get("cached_tokens", 0)},
            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"]}


def create_app(engine):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse

    @asynccontextmanager
    async def lifespan(_):
        try:
            await engine.start()
            yield
        finally:
            await engine.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        if engine.process.returncode is not None:
            raise HTTPException(503, "Engine stopped")
        return {"status": "ok", "model": MODEL_ID, "context": engine.options.context,
                "vision": engine.options.vision_device >= 0,
                "vision_device": engine.options.vision_device,
                "max_output_tokens": min(MAX_OUTPUT, engine.options.context - 1),
                "busy": engine.lock.locked()}

    @app.get("/v1/models")
    async def models():
        modalities = ["text", "image"] if engine.options.vision_device >= 0 else ["text"]
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                "created": 0, "owned_by": "local", "max_model_len": engine.options.context,
                "max_output_tokens": min(MAX_OUTPUT, engine.options.context - 1),
                "input_modalities": modalities, "output_modalities": ["text"]}]}

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        try:
            if not isinstance(body.get("stream", False), bool):
                raise ValueError("stream must be a boolean")
            if body.get("stream_options") is not None and not isinstance(body["stream_options"], dict):
                raise ValueError("stream_options must be an object")
            params = await asyncio.to_thread(engine.encode, body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        ident = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": MODEL_ID}

        def chunk(delta, reason=None):
            value = dict(ident, object="chat.completion.chunk",
                         choices=[{"index": 0, "delta": delta, "finish_reason": reason}])
            return "data: " + dumps(value) + "\n\n"

        async def stream():
            yield chunk({"role": "assistant"})
            events = engine.generate(params)
            try:
                async for field, value in events:
                    if field == "done":
                        yield chunk({}, value["finish_reason"])
                        if (body.get("stream_options") or {}).get("include_usage"):
                            meta = dict(ident, object="chat.completion.chunk", choices=[], usage=usage(value))
                            yield "data: " + dumps(meta) + "\n\n"
                    elif field == "tool_calls":
                        for index, call in enumerate(value):
                            yield chunk({"tool_calls": [dict(call, index=index)]})
                    else:
                        yield chunk({field: value})
            except RuntimeError as exc:
                yield "data: " + dumps({"error": {"message": str(exc)}}) + "\n\n"
            finally:
                await events.aclose()
            yield "data: [DONE]\n\n"

        if body.get("stream"):
            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        msg = {"role": "assistant", "content": ""}
        stats = {}
        try:
            async for field, value in engine.generate(params):
                if field == "done":
                    stats = value
                elif field == "tool_calls":
                    msg["tool_calls"] = value
                    msg["content"] = msg["content"] or None
                else:
                    msg[field] = msg.get(field, "") + value
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        return dict(ident, object="chat.completion", usage=usage(stats),
                    choices=[{"index": 0, "message": msg, "finish_reason": stats["finish_reason"]}])

    return app


async def cli(engine, args):
    parts = [{"type": "image_url", "image_url": {"url": local_image_url(p)}} for p in args.image]
    parts.append({"type": "text", "text": args.prompt})
    request = engine.encode({"messages": [{"role": "user", "content": parts if args.image else args.prompt}],
                             "max_tokens": args.max_tokens, "temperature": args.temperature,
                             "reasoning_effort": args.reasoning_effort})
    try:
        await engine.start()
        async for field, value in engine.generate(request):
            if field == "content":
                print(value, end="", flush=True)
            elif field == "done":
                print()
                print(dumps(value), file=sys.stderr)
    finally:
        await engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--devices", type=int, default=4)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--hot-per-layer", type=int, default=224)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--host-staged", action="store_true")
    p.add_argument("--parallel-dense", action="store_true",
                   help="Split large BF16 projections over four verified P2P GPUs")
    p.add_argument("--pipeline-prefill", action="store_true",
                   help="Pipeline independent chunks of a single long prompt across four stages")
    p.add_argument("--wide-prefill", action="store_true",
                   help="Use Turing tensor cores and temporary expert cache for large prompts")
    p.add_argument("--peer-experts", action="store_true",
                   help="Run resident experts on a second GPU alongside the mixer")
    p.add_argument("--elastic-experts", action="store_true",
                   help="Size peer expert banks from free VRAM after allocating KV and vision")
    p.add_argument("--vision-device", type=int, default=-1,
                   help="Visible CUDA ordinal for Pixtral weights (-1 disables vision)")
    p.add_argument("--image", action="append", type=Path, default=[],
                   help="Attach a local image to --prompt, repeat to send multiple images")
    p.add_argument("--profile", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--serve", action="store_true")
    group.add_argument("--prompt")
    p.add_argument("--max-tokens", type=int, help="Defaults to available context, up to 131072")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    p.add_argument("--port", type=int, default=8095)
    args = p.parse_args()
    if args.image and (args.serve or args.vision_device < 0):
        p.error("--image needs --prompt and a nonnegative --vision-device")
    if args.vision_device < -1 or args.vision_device >= args.devices:
        p.error("--vision-device must be -1 or a visible GPU in the split")
    engine = Engine(args)
    if args.serve:
        import uvicorn
        uvicorn.run(create_app(engine), host=os.environ.get("NANO_HOST", "127.0.0.1"), port=args.port, access_log=False)
    else:
        asyncio.run(cli(engine, args))


if __name__ == "__main__":
    main()
