import json
import os
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

WORK = Path(os.environ['FINANCE_WORKSPACE']).resolve()
MODEL = os.getenv('FINANCE_MODEL', 'qwen3:4b')
HOST = os.environ['OLLAMA_HOST'].rstrip('/')
if urlparse(HOST).hostname not in {'localhost', '127.0.0.1', '::1'}:
    raise ValueError('本实验仅允许本机模型')
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def request(route, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(HOST+route, body, {'Content-Type':'application/json'})
    with http.open(req, timeout=150) as r:
        return json.load(r)


def schema(**fields):
    return dict(type='object', properties={k:dict(type='string', **({'enum':v} if v else {}))
                for k,v in fields.items()}, required=list(fields), additionalProperties=False)


def chat(messages, fmt, limit):
    start = time.perf_counter()
    payload = dict(model=MODEL, messages=messages, stream=False, think=False, format=fmt,
                   options=dict(temperature=0, seed=2026, num_ctx=8192, num_predict=limit))
    r = request('/api/chat', payload)
    usage = dict(input=r['prompt_eval_count'], output=r['eval_count'],
                 seconds=round(time.perf_counter()-start,3), stop=r.get('done_reason'))
    return r['message']['content'], usage
