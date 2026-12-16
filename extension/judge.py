"""独立运行课程评测器，仅转接本机模型的协议。"""
import argparse
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from local import MODEL, WORK, chat, schema

FORMAT = schema(context_quality=['CORRECT_INFO','INCORRECT_INFO','INSUFFICIENT_INFO'],
                evidence_text=None, reasoning=None)
FORMAT['properties']['evidence_text']['maxLength']=280
FORMAT['properties']['reasoning']['maxLength']=300


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        if self.path!='/v1/chat/completions':
            return self.send_error(404)
        try:
            obj=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if obj['model']!=MODEL or obj['temperature']!=0:
                return self.send_error(400)
            text,usage=chat(obj['messages'], FORMAT, 640)
            with self.server.usage.open('a',encoding='utf8') as f:
                print(json.dumps(usage),file=f)
            body=json.dumps({'choices':[{'message':{'content':text}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ValueError,KeyError,OSError) as exc:
            self.send_error(502,type(exc).__name__)


def judge(split,run,tag):
    folder=WORK/'outputs'/(split+'_'+run)
    dest=WORK.parent/'evaluation_outputs'/(folder.name+'_'+tag)
    dest.mkdir(parents=True,exist_ok=False)
    program=WORK.parent/'evaluation_only/evaluate.py'
    args=[sys.executable,str(program),'--split',split,'--predictions',str(folder/'predictions.json')]
    env={**os.environ,'NO_PROXY':'127.0.0.1,localhost'}
    env.pop('LLM_API_KEY',None)
    if split=='train':
        count=len(json.loads((folder/'predictions.json').read_text(encoding='utf8')))
        args+=['--limit',str(count)]
    subprocess.run(args+['--check-only','--output',str(dest/'check.json')],check=True,env=env,cwd=WORK)
    check=json.loads((dest/'check.json').read_text(encoding='utf8'))
    if check['empty_answers'] or check['missing_predictions']:
        raise ValueError('预测不完整')
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        server.usage=dest/'usage.jsonl'
        Thread(target=server.serve_forever,daemon=True).start()
        url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        try:
            subprocess.run(args+['--judge-url',url,'--model',MODEL,'--output',str(dest/'score.json')],
                           check=True,env=env,cwd=WORK)
        finally:
            server.shutdown()
    if not json.loads((dest/'score.json').read_text(encoding='utf8'))['evaluation_complete']:
        raise RuntimeError('评测有失败项，保留原始记录并检查接口')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','test'])
    parser.add_argument('--run',default='v1')
    parser.add_argument('--tag',default='first')
    args=parser.parse_args()
    if not args.run.isidentifier() or not args.tag.isidentifier():
        parser.error('目录名无效')
    judge(args.split,args.run,args.tag)
