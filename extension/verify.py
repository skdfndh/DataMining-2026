"""检查数据隔离、工具行为、运行记录和官方评测结果。"""
import argparse
from collections import Counter
import json
import math
import sqlite3
from evidence import DATA, INDEX, readonly, facts, calculate, search
from local import WORK
from agent import trend_check


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]


def self_test():
    data,index=readonly(DATA/'finance.db'),readonly(INDEX)
    assert index.execute('SELECT count(distinct file) FROM docs').fetchone()[0]==9
    cik=read(WORK/'train/questions.json')[0]['company_cik']
    assert search(index,cik,'revenue') and search(index,cik,'+++')==[]
    assert all((DATA/'filings'/cik/r['file']).is_file() for r in search(index,cik,'market risk'))
    assert search(index,"' OR 1=1 --",'revenue')==[]
    assert facts(data,cik,'earnings')['values']
    assert not facts(data,cik,'balance')['values'].get('NetIncomeLoss')
    toy={'values':{'X':{str(y)+'-12-31':{'usd_million':v}
                        for y,v in [(2020,0),(2021,10),(2022,12),(2024,13)]}}}
    changes=calculate(toy)['changes']['X']
    assert len(changes)==2 and changes[0][-1] is None and changes[1][-2:]==[2,20]
    # 合成数据验证重复披露、季度记录、不同单位与零值。
    mem=sqlite3.connect(':memory:')
    mem.execute('CREATE TABLE companies(cik,name,fiscal_year_end)')
    mem.execute("INSERT INTO companies VALUES ('1','A','1231')")
    mem.execute('''CREATE TABLE financial_facts(cik,fact_name,fact_value,unit,form_type,
                frame,end_date,filed_date,accession_number,dimension_segment,dimension_geography)''')
    mem.executemany("""INSERT INTO financial_facts VALUES ('1','Revenues',?,?,'10-K',?,
                    '2024-12-31',?,'id','','')""",
                    [(1e6,'USD','CY2024','2025-01-01'),(2e6,'USD','CY2024','2025-02-01'),
                     (3e6,'USD','CY2024Q4','2025-03-01'),(4e6,'shares','CY2024','2025-04-01')])
    assert facts(mem,'1','earnings')['values']['Revenues']['2024-12-31']['usd_million']==2
    mem.execute("""INSERT INTO financial_facts VALUES ('1','Revenues',3000000,'USD','10-K',
                'CY2023','2023-12-31','2024-02-01','id','','')""")
    note=trend_check(mem,'1','How did revenue change?')['notes'][0]
    assert 'decreased' in note and '-1.0m' in note
    assert trend_check(mem,'1','What are the regulatory risks?') is None
    print('检索范围、参数化、财年口径、重复披露和计算边界检查通过')


def audit(split,run,tag):
    folder=WORK/'outputs'/(split+'_'+run)
    pred=read(folder/'predictions.json')
    qs=read(WORK/split/'questions.json')
    expected=[q['question_id'] for q in qs]
    assert len(qs)==len(set(expected))==(37 if split=='train' else 19)
    assert [a['question_id'] for a in pred]==expected
    assert all(isinstance(a['answer'],str) and a['answer'].strip() for a in pred)
    config=read(folder/'config.json')
    if split=='test':
        assert config==read(WORK/'artifacts/frozen.json')
    events=lines(folder/'events.jsonl')
    for key in ('start','done'):
        assert [e['question_id'] for e in events if e['event']==key]==expected
    companies={q['question_id']:q['company_cik'] for q in qs}
    tools=[e for e in events if e['event']=='tool']
    calls=Counter(e['question_id'] for e in tools)
    validations=[e for e in events if e['event']=='validation']
    answers={a['question_id']:a['answer'] for a in pred}
    for e in validations:
        assert e['cik']==companies[e['question_id']]
        assert all(cik==e['cik'] for cik,_ in e['result']['params'])
        assert all(s in answers[e['question_id']] for s in e['result']['notes'])
    assert all(1<=calls[q]<=2 for q in expected)
    for e in tools:
        assert e['cik']==companies[e['question_id']]
        assert 'error' not in e['result']
        for row in e['result'].get('hits',[]):
            assert (DATA/'filings'/e['cik']/row['file']).exists()
        for cik,_ in e['result'].get('params',[]):
            assert cik==e['cik']
    def usage(rows):
        return {k:round(sum(r[k] for r in rows),2) for k in ['input','output','seconds']}
    summary=dict(split=split,questions=len(qs),actions=Counter(e['action']['tool'] for e in tools),
                 checks=len(validations),verified=sum(bool(e['result']['notes']) for e in validations),
                 check_seconds=round(sum(e['seconds'] for e in validations),3),
                 agent=usage([e['usage'] for e in events if e['event']=='model']),
                 wall_seconds=round(sum(e['seconds'] for e in events if e['event']=='done'),2),
                 errors=sum(e['event']=='error' for e in events),
                 fallbacks=sum(e['event']=='fallback' for e in events),
                 empty_retrievals=sum(not e['result'].get('hits',e['result'].get('rows',{}).get('values')) for e in tools))
    if tag:
        path=WORK.parent/'evaluation_outputs'/(folder.name+'_'+tag)
        check=read(path/'check.json')
        score=read(path/'score.json')
        assert [r['question_id'] for r in score['results']]==expected
        assert all(score[k]==0 for k in ('empty_answers','missing_predictions'))
        assert check['missing_predictions']==check['empty_answers']==0
        assert score['evaluation_complete'] and score['model_calls']==len(qs)==score['expected_questions']
        assert score['api_failed']==0 and score['judge_model']==config['model']
        assert math.isclose(score['support_percentage'],100*score['correct_info']/len(qs))
        rows=lines(path/'usage.jsonl')
        assert len(rows)==len(qs)
        summary.update(judge=usage(rows),**{k:score[k] for k in ['correct_info','incorrect_info',
                       'insufficient_info','support_percentage','average_support_percentage']})
    print(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',nargs='?',choices=['train','test'])
    parser.add_argument('--run',default='v1')
    parser.add_argument('--tag')
    args=parser.parse_args()
    self_test()
    if args.split:
        audit(args.split,args.run,args.tag)
