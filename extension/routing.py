"""固定训练集第一轮证据，对比第二轮决策格式，保留每次真实请求的用量。"""
import argparse
import json
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from agent import DATA, INDEX, GROUPS, SYSTEM, WORK, chat, digest, invoke, manifest, readonly, schema, write


def decision(mode):
    if mode=='two_fields':
        return schema(tool=['metrics','change','finish'],group=list(GROUPS))
    if mode in ('compact','gated'):
        choices = ['finish']+[op+':'+g for op in ('metrics','change') for g in GROUPS]
        return schema(tool=choices)
    if mode!='full':
        raise ValueError('未知决策格式')
    fmt = schema(tool=['metrics','change','finish'],group=list(GROUPS),terms=None)
    fmt['properties']['terms']['maxLength'] = 90
    return fmt


def normalize(obj,compact):
    tool = obj['tool']
    if tool=='finish':
        return dict(tool=tool)
    if compact:
        tool,group = tool.split(':')
    else:
        group = obj['group']
    if tool not in ('metrics','change') or group not in GROUPS:
        raise ValueError('无效的第二轮动作')
    return dict(tool=tool,group=group)


def context(db,q):
    cik = q['company_cik']
    company, = db.execute('SELECT name FROM companies WHERE cik=?',(cik,)).fetchone()
    reports = sorted(p.name for p in (DATA/'filings'/cik).glob('*.htm'))
    return f"Company {company} ({cik}). Files {reports}. Question: {q['question']}"


def history(db,q,first):
    return [dict(role='system',content=SYSTEM),dict(role='user',content=context(db,q)),
            dict(role='assistant',content=json.dumps(first['action'])),
            dict(role='user',content='Evidence: '+json.dumps(first['result']['hits'],ensure_ascii=False))]


def ask(messages,prompt,fmt,limit,log):
    for attempt in range(2):
        try:
            text,usage = chat(messages+[dict(role='user',content=prompt+' /no_think')],fmt,limit*(attempt+1))
            log('model',usage=usage,text=text)
            if usage['stop']=='length':
                raise ValueError('模型输出截断')
            obj = json.loads(text)
            return obj
        except (OSError,ValueError,KeyError) as exc:
            log('error',detail=str(exc),retry=attempt==0)
            if attempt:
                raise


def records(src):
    events = defaultdict(list)
    for line in (src/'events.jsonl').read_text(encoding='utf8').splitlines():
        e = json.loads(line)
        events[e['question_id']].append(e)
    return events


MODES = ('full','compact','gated','two_fields')


def choose(messages,prompt,mode,log):
    action = normalize(ask(messages,prompt,decision(mode),120,log),mode in ('compact','gated'))
    if mode=='gated' and action['tool']!='finish':
        log('confirm',proposed=action)
        action = normalize(ask(messages,prompt,decision('full'),120,log),False)
    return action


def summarize(rows):
    calls = [e['usage'] for e in rows if e['event']=='model']
    decisions = [e for e in rows if e['event']=='decision']
    return dict(count=len(decisions),calls=len(calls),errors=sum(e['event']=='error' for e in rows),
                matched=sum(e['same'] for e in decisions),
                continued=sum(e['action']['tool']!='finish' for e in decisions),
                **{k:round(sum(u[k] for u in calls),3) for k in ('input','output','seconds')})


def experiment(run):
    if not run.isidentifier():
        raise ValueError('运行名无效')
    src = WORK/'outputs/train_final'
    dst = WORK/'outputs'/('train_'+run)
    state = manifest()
    if state!=json.loads((src/'config.json').read_text(encoding='utf8')):
        raise ValueError('模型、数据或冻结代码与训练记录不符')
    events = records(src)
    questions = json.loads((WORK/'train/questions.json').read_text(encoding='utf8'))
    if [es[0]['question'] for es in events.values()]!=questions:
        raise ValueError('训练日志与题目不一致')
    dst.mkdir(exist_ok=False)
    write(dst/'config.json',dict(base=state,source=digest(src/'events.jsonl'),script=digest(Path(__file__)),
                                  formats={m:decision(m) for m in MODES}))
    stats = defaultdict(list)
    count = 0
    with closing(readonly(DATA/'finance.db')) as db, closing(readonly(INDEX)) as index, \
            (dst/'events.jsonl').open('x',encoding='utf8') as out:
        for qid,es in events.items():
            tools = [e for e in es if e['event']=='tool']
            if tools[0]['action']['tool']!='report':
                print(json.dumps(dict(event='excluded',question_id=qid,reason='first_tool_not_report')),file=out)
                continue
            q = es[0]['question']
            messages = history(db,q,tools[0])
            prompt = [e['prompt'] for e in es if e['event']=='model'][1]
            original = normalize(tools[1]['action'],False) if len(tools)>1 else dict(tool='finish')
            if len(tools)==1 and not any(e['event']=='finish' for e in es):
                raise ValueError('缺少第二轮结束记录')
            # 每四题轮换一次完整顺序，每种格式在每个位置各出现一次。
            offset = count%len(MODES)
            for position,mode in enumerate(MODES[offset:]+MODES[:offset]):
                def log(event,**data):
                    row = dict(question_id=qid,mode=mode,position=position,event=event,**data)
                    print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
                    if event!='tool':
                        stats[mode].append(row)

                action = choose(messages,prompt,mode,log)
                result = None
                if action['tool']!='finish':
                    start = time.perf_counter()
                    result,_ = invoke(db,index,q['company_cik'],action)
                    log('tool',cik=q['company_cik'],action=action,result=result,seconds=time.perf_counter()-start)
                same = action==original and result==(tools[1]['result'] if len(tools)>1 else None)
                log('decision',action=action,original=original,same=same,prompt=prompt)
            count += 1
            print(count,flush=True)
    summary = {mode:summarize(stats[mode]) for mode in MODES}
    write(dst/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default='routing_ablation')
    experiment(parser.parse_args().run)
