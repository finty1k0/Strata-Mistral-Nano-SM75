"""Check cold/warm parity, branching, isolation and long wide prefill."""
import argparse
import json
import time
from urllib import request

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="http://127.0.0.1:8095")
parser.add_argument("--lines", type=int, default=1800)
opt = parser.parse_args()
client = request.build_opener(request.ProxyHandler({}))
prefix = "".join(f"Line {i:05d}: def station_{i}(x): return x + {i%87}  # inspected\n"
                 for i in range(opt.lines))


def run(label, text, key="bench", enabled=True):
    body = {"messages": [{"role": "user", "content": text}], "model": "mistral-5-nano",
            "prompt_cache_key": key, "prefix_cache": enabled, "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": 128, "temperature": 0}
    req = request.Request(opt.base + "/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    answer = ""
    stats = None
    with client.open(req, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            obj = json.loads(line[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                stats = obj["usage"]
            for choice in obj["choices"]:
                delta = choice["delta"]
                if delta.get("reasoning_content") or delta.get("content"):
                    first = first or time.monotonic() - start
                answer += delta.get("content", "")
    assert stats and first
    n = stats["prompt_tokens"]
    cached = stats["prompt_tokens_details"]["cached_tokens"]
    print(label, n, "cached", cached, "new", n-cached, "ttft", round(first,3),
          "new_tps", round((n-cached)/first,2), "answer", answer.strip()[:64], flush=True)
    return answer.strip(), n, cached


def query(data, code):
    return data + f"\nEnd of code. Respond with exactly {code} and nothing else."


a = query(prefix, "OAK759")
b = query(prefix, "PINE826")
x,n,c = run("first", a, "cold", False)
assert not c and "OAK759" in x
y,_,c = run("populate", a)
assert not c and x == y
z,_,c = run("repeat", a)
assert z == x and c >= n-8
z,_,c = run("branch", b)
assert "PINE826" in z and 0 < c < n
z,_,c = run("extend", query(prefix+"# added line\n"*300, "ELM412"))
assert "ELM412" in z and 0 < c <= n
short = query(prefix[:4000], "FIR431")
z,_,c = run("isolate", short, "other")
assert "FIR431" in z and c == 0
z,_,c = run("disabled", short, "other", False)
assert "FIR431" in z and c == 0
print("PASS")
