"""One fresh, noncached retrieval request. Do not print reasoning text."""
import argparse, json, time
from urllib import request
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("--size",type=int,default=10240)
p.add_argument("--prepare",action="store_true")
p.add_argument("--report",action="store_true",help="request a long answer for sustained decode timing")
p.add_argument("--zh",action="store_true",help="prepare Chinese maintenance notes")
p.add_argument("--base",default="http://127.0.0.1:8095")
p.add_argument("--path",type=Path,default=Path("prompt-10k.json"))
p.add_argument("--seed",type=int,default=71)
p.add_argument("--passcode",default="TOPAZ837")
a=p.parse_args()
if a.prepare:
    import os,random
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    tok=MistralTokenizer.from_file(os.environ["MODEL"]+"/tekken.json")
    rng=random.Random(a.seed)
    start="Read the field notes below. Keep the unique inspection passcode for later.\n"
    end="\nAnswer with just the inspection passcode, preserving uppercase letters and digits."
    if a.report:
        end="\nFirst print the inspection passcode. Then list the numbers 1 through 300 in English words, one per line."
    lines=[]
    for i in range(a.size//12):
        if i==a.size//53:
            lines.append(f"Special entry: the inspection passcode is {a.passcode}.\n")
        else:
            lines.append(f"Station {i}: {rng.choice(['west','south','north','east'])} sector, {rng.randint(9,34)} degrees, pressure {rng.randint(980,1025)} hPa, {rng.choice(['clear','rain','haze','cloudy','sunny'])}.\n")
    if a.zh:
        start="下面是一批现场维护记录，请记下其中唯一的交接验证码。\n"
        end="\n请只回答交接验证码，保留原来的大小写和数字。"
        lines=[]
        for i in range(a.size//20):
            item=rng.choice(["液压泵","立式冷却塔","风机","冷凝器","空调机组","供水管","转运台"])
            log=rng.choice(["运行平稳，等待下一轮检查。","更换滤芯，复位后声音正常。","发现外壳有轻微振动，列入下班复查。","核对仪表，检修记录已归档。","本次由夜班复测，结果与昨天一致。"])
            lines.append(f"第{i+1}项，{rng.choice('东西南北')}{rng.randrange(1,18)}区的{item}，温度{rng.uniform(19,38):.1f}度。{log}\n")
        lines.insert(a.size//73,f"本次交接验证码为 {a.passcode}，已复核。\n")
    def chat(count,pad=0):
        return [{"role":"user","content":start+''.join(lines[:count])+' x'*pad+end}]
    def size(messages):
        return len(tok.encode_chat_completion(ChatCompletionRequest(messages=messages,reasoning_effort='low')).tokens)
    lo,hi=0,len(lines)
    while hi-lo>1:
        mid=(lo+hi)//2
        if size(chat(mid))<=a.size:lo=mid
        else:hi=mid
    for pad in range(120):
        messages=chat(lo,pad)
        if size(messages)==a.size:break
        if size(messages)>a.size:lo-=1
    assert size(messages)==a.size and a.passcode in messages[0]['content']
    a.path.write_text(json.dumps(messages),encoding='utf8')
    print('prepared',size(messages),'tokens',lo,'records',flush=True)
else:
    messages=json.loads(a.path.read_text(encoding='utf8'))
    opener=request.build_opener(request.ProxyHandler({}))
    health=json.load(opener.open(a.base+'/health',timeout=8))
    assert not health['busy'],health
    body=dict(messages=messages,model=health['model'],stream=True,stream_options={'include_usage':True},
              temperature=0,reasoning_effort='low',max_tokens=2048 if a.report else 256)
    req=request.Request(a.base+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    t=time.perf_counter()
    first=answer_time=usage=None
    text=''
    finished=None
    print('started',time.strftime('%H:%M:%S'),health,flush=True)
    with opener.open(req,timeout=1200) as response:
        for raw in response:
            if not raw.startswith(b'data: {'):continue
            data=json.loads(raw[6:])
            if 'error' in data:raise RuntimeError(data["error"])
            if data.get('usage'):usage=data['usage']
            for choice in data["choices"]:
                if choice.get("finish_reason"): finished=time.perf_counter()-t
                d=choice['delta']
                if first is None and (d.get('reasoning_content') or d.get('content')):
                    first=time.perf_counter()-t
                    print('first nonempty delta',round(first,4),'s',flush=True)
                if d.get("content"):
                    if answer_time is None:answer_time=time.perf_counter()-t
                    text+=d['content']
    print(usage,'effective prefill t/s',round(usage['prompt_tokens']/first,2),'answer_s',round(answer_time,3) if answer_time else None,
          'total_s',round(time.perf_counter()-t,3),repr(text[:96]),flush=True)
    assert usage['prompt_tokens']==a.size and a.passcode in text
    if a.report:
        assert usage['completion_tokens']>=256 and finished>first
        print('decode t/s',round((usage['completion_tokens']-2)/(finished-first),2))
    print('PASS')
