import html
import re
import sqlite3
import time
from local import WORK, write

DATA = WORK/'data'
INDEX = WORK/'artifacts'/'reports.sqlite'
GROUPS = {
    'earnings': ['RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet',
                 'GrossProfit','OperatingIncomeLoss','NetIncomeLoss','ProfitLoss'],
    'costs': ['OperatingExpenses','ResearchAndDevelopmentExpense','SellingGeneralAndAdministrativeExpense',
              'SalesAndMarketingExpense','GeneralAndAdministrativeExpense','CostOfRevenue','InterestExpense'],
    'balance': ['Assets','AssetsCurrent','Liabilities','LiabilitiesCurrent','CashAndCashEquivalentsAtCarryingValue',
                'LongTermDebtNoncurrent','LongTermDebtCurrent','ContractWithCustomerLiabilityCurrent','StockholdersEquity'],
    'cash': ['NetCashProvidedByUsedInOperatingActivities','PaymentsToAcquirePropertyPlantAndEquipment',
             'PaymentsForRepurchaseOfCommonStock','PaymentsOfDividends','PaymentsOfDividendsCommonStock',
             'PaymentsToAcquireBusinessesNetOfCashAcquired']
}
SQL = """SELECT end_date,fact_value,frame,filed_date,accession_number
FROM financial_facts WHERE cik=? AND fact_name=? AND unit='USD' AND form_type='10-K'
AND coalesce(dimension_segment,'')='' AND coalesce(dimension_geography,'')=''
AND fact_value IS NOT NULL ORDER BY end_date DESC,filed_date DESC,accession_number DESC"""
SEARCH = """SELECT file,seq,body FROM docs WHERE docs MATCH ? AND cik=?
ORDER BY bm25(docs),file DESC,seq LIMIT 24"""


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)


def segments(path):
    raw = path.read_text(encoding='utf8')
    raw = re.sub(r'(?is)<(ix:header|script|style|head)\b[^>]*>.*?</\1>', '', raw)
    raw = re.sub(r'(?i)</t[dh]>', ' | ', raw)
    raw = re.sub(r'(?i)</(?:tr|p|div|h[1-6])>|<br\b[^>]*>', '\n', raw)
    lines = html.unescape(re.sub(r'<[^>]*>', '', raw)).splitlines()
    parts = []
    for line in lines:
        line = ' '.join(line.split()).strip(' |')
        if len(line)<3:
            continue
        for i in range(0,len(line),680):
            parts.append(line[max(0,i-80):i+680])
    for i,s in enumerate(parts):
        if len(s)<15:
            continue
        # 短行常为标题或表格，保留邻近上下文。
        yield i, (' / '.join(parts[max(0,i-2):i+3])[:900] if len(s)<150 else s)


def prepare():
    start=time.perf_counter()
    INDEX.parent.mkdir(exist_ok=True)
    if INDEX.exists():
        raise FileExistsError(INDEX)
    db=sqlite3.connect(INDEX)
    db.execute("CREATE VIRTUAL TABLE docs USING fts5(cik UNINDEXED,file UNINDEXED,seq UNINDEXED,body,tokenize='porter unicode61')")
    counts={}
    for file in sorted((DATA/'filings').glob('*/*.htm')):
        rows=[(file.parent.name,file.name,i,s) for i,s in segments(file)]
        assert rows
        db.executemany('INSERT INTO docs VALUES(?,?,?,?)',rows)
        counts[file.name]=len(rows)
    assert len(counts)==9
    db.commit()
    db.close()
    write(INDEX.with_suffix('.json'),dict(seconds=time.perf_counter()-start,segments=counts))
    print(counts)


def facts(db,cik,group):
    name,fye=db.execute('SELECT name,fiscal_year_end FROM companies WHERE cik=?',(cik,)).fetchone()
    result={}
    for tag in GROUPS[group]:
        years={}
        for end,v,frame,filed,acc in db.execute(SQL,(cik,tag)):
            if end[5:].replace('-','')!=fye:
                continue
            if group!='balance' and not re.fullmatch(r'CY\d{4}',frame or ''):
                continue
            if end not in years:
                years[end]=dict(usd_million=v/1e6,accession=acc,frame=frame,filed=filed)
            elif years[end]['filed']==filed and years[end]['usd_million']!=v/1e6:
                years[end]['ambiguous']=True
        values={d:r for d,r in years.items() if not r.get('ambiguous')}
        if values:
            result[tag]=dict(list(values.items())[:4])
    return dict(company=name,values=result)


def calculate(data):
    out={}
    for tag,rows in data['values'].items():
        dates=sorted(rows)
        for a,b in zip(dates,dates[1:]):
            if int(b[:4])-int(a[:4])!=1:
                continue
            x,y=rows[a]['usd_million'],rows[b]['usd_million']
            out.setdefault(tag,[]).append([a,b,round(y-x,4),round(100*(y/x-1),2) if x>0 else None])
    return dict(columns=['from','to','delta_USD_million','growth_percent'],changes=out)


def search(db,cik,terms):
    words=list(dict.fromkeys(re.findall('[a-z0-9]{2,}',terms.lower())))[:10]
    if not words:
        return []
    query=' OR '.join('"'+w+'"' for w in words)
    hits=[]
    candidates=db.execute(SEARCH,(query,cik)).fetchall()
    # 优先同一公司最近报告，仍允许历史报告补充证据。
    latest=max((row[0] for row in candidates),default='')
    ranked=sorted(enumerate(candidates),key=lambda pair:pair[0]+(6 if pair[1][0]!=latest else 0))
    for _,(file,i,s) in ranked:
        if any(h['text'][:100]==s[:100] or (h['file']==file and abs(h['seq']-i)<2) for h in hits):
            continue
        hits.append(dict(file=file,seq=i,text=s))
        if len(hits)==5:
            break
    return hits


if __name__=='__main__':
    prepare()
