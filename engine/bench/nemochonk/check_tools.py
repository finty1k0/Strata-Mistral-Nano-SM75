"""Run against a local Nano server. No real tools are invoked."""
import json
import os
from urllib import request, error

api = os.environ.get("NANO_URL", "http://127.0.0.1:8095/v1") + "/chat/completions"
tools = [{"type":"function","function":{"name":"weather","description":"Get live weather by city",
          "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
history = [{"role":"developer","content":"Use weather to answer questions about current weather. Return the exact tool value."},
           {"role":"user","content":"What is the current weather in Tokyo? Use the weather tool."}]


def chat(messages, **options):
    body = dict(model="mistral-5-nano", messages=messages, temperature=0, max_tokens=512, **options)
    req = request.Request(api, json.dumps(body).encode(), {"Content-Type":"application/json"})
    with request.build_opener(request.ProxyHandler({})).open(req, timeout=180) as response:
        if not options.get("stream"):
            return json.load(response)["choices"][0]
        result = {"role":"assistant"}
        reason = None
        for line in response:
            if line.strip()==b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            data=json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            if not data["choices"]:
                continue
            choice=data["choices"][0]
            for k,v in choice["delta"].items():
                if k=="tool_calls":
                    for call in v:
                        assert call.pop("index")==len(result.get(k, []))
                        result.setdefault(k,[]).append(call)
                elif k!="role":
                    result[k]=result.get(k,"")+v
            reason=choice.get("finish_reason")
        assert reason
        return {"message":result,"finish_reason":reason}


if __name__=="__main__":
    for mode in ["auto","required",{"type":"function","function":{"name":"weather"}}]:
        r=chat(history, tools=tools, tool_choice=mode, stream=mode!="required", parallel_tool_calls=False)
        print(mode,r["finish_reason"],flush=True)
        assert r["finish_reason"]=="tool_calls"
        msg=r["message"]
        call,=msg["tool_calls"]
        assert call["function"]["name"]=="weather"
        assert "Tokyo" in json.loads(call["function"]["arguments"])["city"]
        result={"role":"tool","tool_call_id":call["id"],"content":"17 degrees, code SKY731"}
        reply=chat(history+[msg,result],tools=tools,tool_choice="none")
        assert "SKY731" in reply["message"]["content"]
        print("matched result",flush=True)
    try:
        chat(history+[{"role":"tool","tool_call_id":"orphan","content":"ignored"}])
    except error.HTTPError as e:
        assert e.code==400
    else:
        raise AssertionError("orphan result accepted")
    print("PASS")
