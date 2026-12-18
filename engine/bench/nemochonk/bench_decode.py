"""Measure streamed decode after the first generated token, including reasoning."""
import argparse
import hashlib
import json
from statistics import median
import time
from urllib import request

prompts = [
    "用 Python 写一个二分查找函数并且逐行解释。给两个例子。",
    "List the numbers from 1 through 100 in English words. Each on its own line.",
    "用中文解释光合作用，再比较它和呼吸作用的不同。分成四段。"
]
p = argparse.ArgumentParser()
p.add_argument('--base',default='http://127.0.0.1:8095')
p.add_argument('--rounds',type=int,default=2)
p.add_argument('--tokens',type=int,default=128)
p.add_argument('--held-out',action='store_true')
p.add_argument('--temperature',type=float,default=0)
a=p.parse_args()
if a.held_out:
    prompts = [
        '写一个完整的 Rust 命令行程序，用标准库统计文本中出现次数最多的十个单词。先给出代码，再给出测试和复杂度分析。',
        'Write a detailed field guide to observing the night sky for a beginner in the southern hemisphere. Cover four seasons, target selection and equipment, in 600 words.',
        '下面是生产线的巡视记录。' + ''.join(f'批次{i}：设备温度{40+i%19}度，状态正常。' for i in range(160))
        + '请写一份详细的中文报告，总结温度的变化规律、给出三个具体批次示例，再设计一套异常检测方案。'
    ]
opener=request.build_opener(request.ProxyHandler({}))
health=json.load(opener.open(a.base+'/health',timeout=5))
print(json.dumps(health),flush=True)
rates=[]
for i in range(len(prompts)*a.rounds):
    j=i%len(prompts)
    data=dict(model="mistral-5-nano",messages=[dict(role="user",content=prompts[j])],
              temperature=a.temperature,reasoning_effort='low',max_tokens=a.tokens,stream=True,
              stream_options=dict(include_usage=True))
    r=request.Request(a.base+'/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    start=time.perf_counter()
    first=usage=None
    digest=hashlib.sha256()
    with opener.open(r,timeout=240) as resp:
        for line in resp:
            if not line.startswith(b'data: {'): continue
            obj=json.loads(line[6:])
            if 'error' in obj: raise RuntimeError(obj['error'])
            if obj.get('usage'): usage=obj['usage']
            for ch in obj['choices']:
                for key in ('reasoning_content','content'):
                    if key in ch['delta']:
                        if first is None: first=time.perf_counter()
                        digest.update(ch['delta'][key].encode())
                if ch.get('finish_reason'): end=time.perf_counter()
    # Tekken's opening think marker has no visible delta; exclude it and first piece.
    count=usage['completion_tokens']
    rate=(count-2)/(end-first)
    rates.append(rate)
    print(json.dumps(dict(prompt=j,input_tokens=usage["prompt_tokens"],generated=count,ttft=round(first-start,4),
        seconds=round(end-first,4),tps=round(rate,3),sha256=digest.hexdigest())),flush=True)
print('median',round(median(rates),3),flush=True)
