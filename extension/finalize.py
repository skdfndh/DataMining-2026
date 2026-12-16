"""统一复核模型草稿中的同比数值，独立保存结果，保留草稿。"""
import argparse
import json
import re
from pathlib import Path
from agent import digest
from local import WORK, write

SEAL=WORK/'artifacts'/'review.json'
CHANGE=re.compile(r'\b(up|down|increased?|decreased?|rose|fell|grew|declined?)\s+from\s+\$?\s*([\d,.]+)\s*(billion|million|bn|m)\b',re.I)
CURRENT=re.compile(r'\$\s*([\d,.]+)\s*(billion|million|bn|m)\b',re.I)
PERCENT=re.compile(r'\b\d+(?:\.\d+)?\s*%')


def amount(pair):
    x,unit=pair
    return float(x.rstrip('.,').replace(',',''))*(1000 if unit.lower() in ('billion','bn') else 1)


def review(answer,validation):
    notes=validation.get('notes',[])
    if not notes:
        return answer,[]
    draft,sep,tail=answer.partition(notes[0])
    if not sep:
        raise ValueError('年度核验记录与原始回答不匹配')
    edits=[]
    clean=[]
    growth=[]
    for note in notes:
        tag=note.split()[0]
        rows=validation['rows']['values'][tag]
        dates=sorted(rows)
        pairs=[(a,b) for a,b in zip(dates,dates[1:]) if int(b[:4])-int(a[:4])==1]
        a,b=pairs[-1]
        x,y=(rows[t]['usd_million'] for t in (a,b))
        if x>0 and y>=0:
            growth.append(f'{tag} YoY ({a} to {b}): {100*(y/x-1):+.2f}%.')
    for sentence in re.split(r'(?<=[.!?])\s+',draft.strip()):
        match=CHANGE.search(sentence)
        if match:
            amounts=CURRENT.findall(sentence[:match.start()])
            if amounts:
                now=amount(amounts[-1])
                old=amount(match.groups()[1:])
                positive=match[1].lower() in ('up','increase','increased','rose','grew')
                if (now-old)*(1 if positive else -1)<0:
                    edits.append(dict(reason='direction_conflict',original=sentence))
                    continue
        # 模型自行给出的货币同比百分比统一改用结构化计算。
        if growth and PERCENT.search(sentence) and CURRENT.search(sentence) and re.search(
                r'\b(growth|increase|decrease|decline|yoy|change|rose|fell|grew)\b',sentence,re.I):
            edits.append(dict(reason='use_computed_rate',original=sentence))
            continue
        clean.append(sentence)
    result=' '.join(clean+[sep+tail])
    if growth:
        body,mark,refs=result.partition(' [Retrieved:')
        result=' '.join([body]+growth)+mark+refs
    return result,edits


def finalize(split,source,target):
    src=WORK/'outputs'/(split+'_'+source)
    dst=WORK/'outputs'/(split+'_'+target)
    config=json.loads((src/'config.json').read_text(encoding='utf8'))
    if config!=json.loads((WORK/'artifacts/frozen.json').read_text(encoding='utf8')):
        raise ValueError('作答版本和冻结记录不符')
    seal=json.loads(SEAL.read_text(encoding='utf8'))
    if seal['sha256']!=digest(Path(__file__)):
        raise ValueError('复核代码与冻结版本不符')
    events=(src/'events.jsonl').read_text(encoding='utf8').splitlines()
    checks={r['question_id']:r['result'] for r in map(json.loads,events) if r['event']=='validation'}
    preds=json.loads((src/'predictions.json').read_text(encoding='utf8'))
    dst.mkdir(exist_ok=False)
    for p in preds:
        qid=p['question_id']
        p['answer'],edits=review(p['answer'],checks.get(qid,{}))
        if edits:
            events.append(json.dumps(dict(question_id=qid,event='revision',edits=edits)))
    write(dst/'config.json',config)
    write(dst/'review.json',dict(**seal,source=src.name,input_hash=digest(src/'predictions.json')))
    (dst/'events.jsonl').write_text('\n'.join(events)+'\n',encoding='utf8')
    write(dst/'predictions.json',preds)
    print('复核完成',split,len(preds))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['freeze','train','test'])
    args=parser.parse_args()
    if args.mode=='freeze':
        write(SEAL,dict(sha256=digest(Path(__file__))))
    else:
        finalize(args.mode,'v3','final')
