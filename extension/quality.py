"""正式测试后的训练集回放，只读取作答记录和原始证据。"""
import argparse
import json
import re
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from agent import digest
from evidence import DATA, INDEX, GROUPS, SQL, facts, readonly
from local import WORK, write

DEFERRED = 'ContractWithCustomerLiabilityCurrent'
CAPEX = 'PaymentsToAcquirePropertyPlantAndEquipment'
BUYBACK = 'PaymentsForRepurchaseOfCommonStock'
LABELS = {DEFERRED:'Current deferred revenue', CAPEX:'Capital spending on property and equipment',
          BUYBACK:'Share repurchases', 'NetIncomeLoss':'Net income', 'OperatingIncomeLoss':'Operating income'}
REVENUE = GROUPS['earnings'][:3]
SEQ = re.compile(r'\bseq\.?\s*(\d+(?:\s*,\s*\d+)*)', re.I)


def select_tags(question, notes):
    q = question.lower()
    if re.search('deferred revenue|contract liabilit', q):
        return [DEFERRED]
    if re.search('capital investment|capital expenditure|capex', q):
        return [CAPEX]
    if 'dividend' in q:
        return ['PaymentsOfDividends','PaymentsOfDividendsCommonStock'] + (
            [BUYBACK] if re.search('repurchase|buyback', q) else [])
    if 'debt' in q:
        return ['LongTermDebtNoncurrent','LongTermDebtCurrent']
    return [line.split()[0] for line in notes]


def pair(rows, end):
    prior = str(int(end[:4])-1)+end[4:]
    if end in rows and prior in rows:
        return {d:rows[d] for d in (prior,end)}
    return {}


def describe(tag, rows):
    a,b = sorted(rows)
    x,y = (rows[d]['usd_million'] for d in (a,b))
    name = 'Consolidated revenue' if tag in REVENUE else LABELS.get(tag,tag)
    direction = 'rose' if y>x else 'fell' if y<x else 'was unchanged'
    if x<0 and y<0 and name.endswith('income'):
        name = name.replace('income','loss')
        direction = 'widened' if y<x else 'narrowed' if y>x else 'was unchanged'
        return f'{name} {direction} from USD {-x:,}m ({a}) to USD {-y:,}m ({b}).'
    rate = f', {100*(y/x-1):+.2f}%' if x>0 and y>=0 else ''
    return f'{name} {direction} from USD {x:,}m ({a}) to USD {y:,}m ({b}), change {y-x:+,.3f}m{rate}.'


def debt_table(index, cik, hits, end):
    # 缺少当年结构化标签时，核对表名、单位、列次和两列金额。
    year = int(end[:4])
    for h in hits:
        row = re.match(r'Long-term debt, net\s*\|[\s|$]*([\d,]+)[\s|$]+([\d,]+)\s*(?:/|$)',h['text'],re.I)
        if not row or not h['file'].endswith(end.replace('-','')+'.htm'):
            continue
        params = (cik,h['file'],h['seq']-50,h['seq'])
        sql = 'SELECT seq,body FROM docs WHERE cik=? AND file=? AND seq BETWEEN ? AND ? ORDER BY seq DESC'
        for seq,body in index.execute(sql,params):
            if re.search(r'consolidated balance sheets / \(in millions[^/]+/[^/]+/ '+str(year)
                         +r'[\s|]+'+str(year-1)+r'\b', body, re.I):
                now,old = row.groups()
                line = f'Long-term debt, net was USD {now}m in {year} versus USD {old}m in {year-1}.'
                return dict(line=line,sql=sql,params=params,header=body,row=h['text'],
                            refs=[f"{h['file']}#{n}" for n in (seq,h['seq'])])
    return {}


def breakdown(index, cik, question, end):
    # 只处理表头与合计行都在相邻片段中的两种表格布局。
    volume = re.search(r'(traffic|freight) volumes?',question,re.I)
    if not volume and not re.search(r'product sales|revenue sources',question,re.I):
        return {}
    title = 'Units |' if volume else 'Net product sales by product'
    sql = """SELECT h.file,h.seq,h.body,r.seq,r.body FROM docs h JOIN docs r
             ON h.cik=r.cik AND h.file=r.file AND r.seq BETWEEN h.seq+1 AND h.seq+15
             WHERE h.cik=? AND h.file LIKE ? AND h.body LIKE ? AND r.body LIKE ? ORDER BY h.seq,r.seq"""
    params = (cik,'%'+end.replace('-','')+'.htm',title+'%','%Total |%')
    year = int(end[:4])
    years = f'{year} | | {year-1} | | {year-2}'
    for file,h,header,r,row in index.execute(sql,params):
        if years not in header:
            continue
        if volume:
            if '(in thousands)' not in header:
                continue
            m = re.search(r'Total \| ([\d,]+\.\d+) [| ]+([\d,]+\.\d+) ',row)
            if not m:
                continue
            now,old = m.groups()
            line = f'Total volume was {now} thousand units in {year} versus {old} thousand in {year-1}.'
        else:
            if '(in millions)' not in header or not row.startswith(years+' / '):
                continue
            cells = re.split(r' / ',row.replace(' / $ |',' |'))
            if len(cells)!=4 or not cells[-1].startswith('Total |'):
                continue
            items = [[v.strip(' $') for v in s.split('|') if v.strip(' $')] for s in cells[1:]]
            if any(len(x)<3 or not re.fullmatch(r'\d[\d,]*',x[1]) for x in items):
                continue
            a,b,total = items
            if not re.fullmatch(r'\d[\d,]*',total[2]):
                continue
            if sum(int(x[1].replace(',','')) for x in (a,b))!=int(total[1].replace(',','')):
                continue
            line = (f'Net product sales in {year} were USD {total[1]}m ({a[0]} USD {a[1]}m, '
                    f'{b[0]} USD {b[1]}m), compared with USD {total[2]}m in {year-1}.')
        result = dict(line=line,sql=sql,params=params,header=header,row=row,
                      refs=[f'{file}#{h}',f'{file}#{r}'],kind='volume' if volume else 'products')
        if volume:
            result['thousands'] = [float(v.replace(',','')) for v in (now,old)]
        return result
    return {}


def replacement(sentence, values, table):
    s = sentence.lower()
    if table.get('kind')=='products' and '$' in s and ('product sales' in s or 'primary revenue source' in s):
        return 'products'
    if table.get('kind')=='volume' and 'exact figures not specified' in s:
        return 'volume'
    if table and 'long-term debt' in s and '$' in s:
        return 'debt_table'
    if DEFERRED in values and 'deferred revenue' in s and '$' in s:
        return DEFERRED
    if BUYBACK in values and re.match(r'no dividends paid\b',s) and re.search(r'\d[\d,.]*m\b',s):
        return 'dividend_scope'
    for tag in values:
        if tag in ('NetIncomeLoss','OperatingIncomeLoss') and s.startswith(LABELS[tag].lower()) and '$' in s:
            return tag
        if tag in REVENUE and re.match(
            r'^(?:evidence:\s*)?(?:(?:\d{4}|recent|total|consolidated) )?revenues?'
            r'(?: and (?:traffic|freight) volumes?)? (?:increased|decreased|grew|rose|fell|declined)\b',s):
            years = set(re.findall(r'\b(?:19|20)\d{2}\b',s))
            if years == {d[:4] for d in values[tag]}:
                return tag
    return None


def citations(body, hits, refs):
    # 同序号可能出现在多份年报中，只有唯一匹配才自动补引。
    before = set(refs)
    audit = []
    for m in SEQ.finditer(body):
        file = re.search(r'([\w.-]+\.htm)[\s,(]*$',body[:m.start()],re.I)
        for num in map(int,m[1].split(',')):
            matches = {f"{h['file']}#{num}" for h in hits if h['seq']==num and
                       (not file or h['file'].lower()==file[1].lower())}
            ref = next(iter(matches)) if len(matches)==1 else None
            if ref and ref not in refs:
                refs.append(ref)
            audit.append(dict(seq=num,ref=ref,already_listed=ref in before))
    return audit


def ratios(question, earnings, end, table):
    q = question.lower()
    for tag in REVENUE:
        revenue = pair(earnings.get(tag,{}),end)
        if revenue:
            break
    if not revenue or any(r['usd_million']<=0 for r in revenue.values()):
        return {}
    a,b = sorted(revenue)
    x,y = (revenue[d]['usd_million'] for d in (a,b))
    rows = {tag:dict(revenue)}
    lines = []
    if 'revenue growth' in q:
        prev = pair(earnings[tag],a)
        if prev and prev[min(prev)]['usd_million']>0:
            rows[tag].update(prev)
            old = 100*(x/prev[min(prev)]['usd_million']-1)
            lines.append(f'Revenue growth was {old:.2f}% in FY{a[:4]} versus {100*(y/x-1):.2f}% in FY{b[:4]}.')
    if 'revenue intensity' in q and table.get('kind')=='volume':
        # 百万美元除以千单位，换算成美元需要乘一千。
        now,old = table['thousands']
        if min(now,old)>0:
            lines.append(f'Revenue per unit was about USD {1000*x/old:,.0f} in {a[:4]} and '
                         f'USD {1000*y/now:,.0f} in {b[:4]} ({100*(y*old/(x*now)-1):+.2f}%).')
    if re.search('profitability|profit margin|operating ratio',q):
        for metric,label in [('OperatingIncomeLoss','Operating margin'),('NetIncomeLoss','Net margin')]:
            data = pair(earnings.get(metric,{}),end)
            if not data or ('operating ratio' in q and metric=='NetIncomeLoss'):
                continue
            rows[metric] = data
            u,v = (100*data[d]['usd_million']/revenue[d]['usd_million'] for d in (a,b))
            if 'railway operating ratio' in q:
                u,v = 100-u,100-v
                label = 'Estimated railway operating ratio (100% minus operating margin)'
            lines.append(f'{label}: {u:.2f}% ({a}) to {v:.2f}% ({b}), {v-u:+.2f} percentage points.')
    return dict(lines=lines,rows=rows) if lines else {}


def profit_driver(index,cik,end):
    sql = """SELECT file,seq,body FROM docs WHERE docs MATCH ? AND cik=? AND file LIKE ?
             ORDER BY bm25(docs),seq LIMIT 8"""
    params = ('"net income" AND "operating expenses" AND "primarily"',cik,'%'+end.replace('-','')+'.htm')
    for file,seq,body in index.execute(sql,params):
        first = body.split('. ',1)[0]
        if (first.lower().startswith(('income from','net income','operating income'))
                and 'primarily' in first and 'operating expenses' in first.lower()
                and end[:4] in first and str(int(end[:4])-1) in first and '|' not in first):
            return dict(line=first.rstrip('.')+'.',ref=f'{file}#{seq}',sql=sql,params=params,body=body)
    return {}


def improve(answer, events, db, index, cache, with_ratios=False):
    q = next(e['question'] for e in events if e['event']=='start')
    cik = q['company_cik']
    hits = [h for e in events if e['event']=='tool' for h in e['result'].get('hits',[])]
    notes = next((e['result']['notes'] for e in events if e['event']=='validation'),[])
    body,mark,tail = answer.partition(' [Retrieved: ')
    if not mark or not tail.endswith(']'):
        raise ValueError('缺少原始来源列表')
    refs = tail[:-1].split(', ')
    if notes:
        body,sep,_ = body.partition(' '.join(notes))
        if not sep:
            raise ValueError('原核验文字不匹配')
        refs = [r for r in refs if r!='10-K annual facts']
    tags = select_tags(q['question'],notes)
    extra,driver = {},{}
    calculate = with_ratios and re.search(
        'profitability|profit margin|railway operating ratio|revenue intensity|revenue growth',q['question'],re.I)
    values,table,queries = {},{},[]
    if tags or calculate:
        date = max(f.stem.split('-')[-1] for f in (DATA/'filings'/cik).glob('*.htm'))
        end = f'{date[:4]}-{date[4:6]}-{date[6:]}'
        for group,names in GROUPS.items():
            if not set(tags).intersection(names) and not (calculate and group=='earnings'):
                continue
            key = (cik,group)
            cached = key in cache
            if not cached:
                cache[key] = facts(db,cik,group)['values']
            queries.append(dict(sql=SQL,params=[[cik,t] for t in names],cached=cached))
            for tag in tags:
                rows = pair(cache[key].get(tag,{}),end)
                if rows:
                    values[tag] = rows
        if 'LongTermDebtNoncurrent' in tags and 'LongTermDebtNoncurrent' not in values:
            table = debt_table(index,cik,hits,end)
        elif any(t in REVENUE for t in values):
            table = breakdown(index,cik,q['question'],end)
        if calculate:
            extra = ratios(q['question'],cache[cik,'earnings'],end,table)
            if extra and re.search(r'what drove|drivers|why',q['question'],re.I):
                driver = profit_driver(index,cik,end)
    edits,kept = [],[]
    for sentence in re.split(r'(?<!vs\.)(?<=[.!?])\s+',body.strip(),flags=re.I):
        reason = replacement(sentence,values,table)
        if extra and sentence.lower().startswith('revenue intensity trend:'):
            reason = 'per_unit'
        if driver and sentence.startswith('This was driven by'):
            reason = 'source_driver'
        if driver and sentence.startswith('Evidence:') and SEQ.search(sentence):
            reason = 'source_reference'
        if extra and 'railway operating ratio' in sentence.lower() and 'percentage point' in sentence:
            reason = 'ratio_precision'
        if reason:
            edits.append(dict(reason=reason,original=sentence))
        else:
            kept.append(sentence)
    lines = [describe(t,v) for t,v in values.items()]
    if table:
        lines.append(table['line'])
    prefix = extra.get('lines',[])
    if driver:
        file,seq = driver['ref'].rsplit('#',1)
        prefix = prefix+[driver['line'],f"Source: {file} (seq {seq})."]
        hits.append(dict(file=file,seq=int(seq),text=driver['body']))
    text = ' '.join(prefix+(lines+kept if edits else kept+lines))
    audit = citations(text,hits,refs)
    refs.extend(table.get('refs',[]))
    refs.extend('10-K '+t for t in values)
    refs.extend('10-K '+t for t in extra.get('rows',{}))
    result = text+mark+', '.join(dict.fromkeys(refs))+']'
    return result,dict(edits=edits,removed_notes=notes,queries=queries,values=values,table=table,
                       unavailable=[t for t in tags if t not in values],citations=audit,ratios=extra,driver=driver)


def replay(run,with_ratios=False):
    if not run.isidentifier():
        raise ValueError('运行名无效')
    src = WORK/'outputs/train_final'
    dst = WORK/'outputs'/('train_'+run)
    if dst.exists():
        raise FileExistsError(dst)
    start = time.perf_counter()
    events = defaultdict(list)
    for line in (src/'events.jsonl').read_text(encoding='utf8').splitlines():
        event = json.loads(line)
        events[event['question_id']].append(event)
    preds = json.loads((src/'predictions.json').read_text(encoding='utf8'))
    if len(preds)!=len(events) or {p['question_id'] for p in preds}!=set(events):
        raise ValueError('预测与日志题号不匹配')
    logs,cache = [],{}
    with closing(readonly(DATA/'finance.db')) as db, closing(readonly(INDEX)) as index:
        for p in preds:
            qid = p['question_id']
            t = time.perf_counter()
            p['answer'],audit = improve(p['answer'],events[qid],db,index,cache,with_ratios)
            logs.append(dict(question_id=qid,seconds=time.perf_counter()-t,**audit))
    dst.mkdir(exist_ok=False)
    write(dst/'predictions.json',preds)
    write(dst/'audit.json',logs)
    refs = [r for log in logs for r in log['citations']]
    stats = dict(count=len(preds),with_ratios=with_ratios,derived=sum(bool(l['ratios']) for l in logs),
                 replaced=sum(len(log['edits']) for log in logs),
                 mentions=len(refs),before=sum(r['already_listed'] for r in refs),
                 after=sum(bool(r['ref']) for r in refs),seconds=time.perf_counter()-start)
    files = [src/'predictions.json',src/'events.jsonl',Path(__file__),Path(__file__).with_name('evidence.py')]
    write(dst/'replay.json',dict(source=src.name,sha256={p.name:digest(p) for p in files},
                                 output_sha256=digest(dst/'predictions.json'),**stats))
    print(stats)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default='quality')
    parser.add_argument('--ratios',action='store_true')
    args = parser.parse_args()
    replay(args.run,args.ratios)
