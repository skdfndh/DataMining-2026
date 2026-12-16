"""使用合成数据验证训练回放规则。"""
import unittest

from quality import (BUYBACK, CAPEX, DEFERRED, REVENUE, breakdown, citations,
                     debt_table, describe, improve, pair, replacement, select_tags)


class QualityTests(unittest.TestCase):
    rows = {'2022-12-31':{'usd_million':-1},'2023-12-31':{'usd_million':-2}}

    def test_scope(self):
        self.assertEqual(select_tags('deferred revenue',['Revenues rose']),[DEFERRED])
        self.assertEqual(select_tags('capital investment and asset acquisitions',[]),[CAPEX])
        self.assertNotIn(BUYBACK,select_tags('dividend policy',[]))
        self.assertIn(BUYBACK,select_tags('dividends and buybacks',[]))

    def test_period(self):
        self.assertFalse(pair(self.rows,'2024-12-31'))
        self.assertFalse(pair(self.rows,'2023-01-31'))
        self.assertEqual(pair(self.rows,'2023-12-31'),self.rows)

    def test_loss(self):
        text = describe('NetIncomeLoss',self.rows)
        self.assertIn('Net loss widened',text)
        self.assertNotIn('%',text)
        self.assertIn('Operating loss narrowed',describe('OperatingIncomeLoss',
                      dict(zip(self.rows,reversed(list(self.rows.values()))))))

    def test_scope_of_directions(self):
        values = {REVENUE[0]:self.rows}
        for s in ['Merchandise revenues grew in 2023 vs. 2022.',
                  'Revenue growth slowed in 2023 vs. 2022.', 'Revenue grew in 2022 vs. 2021.']:
            self.assertIsNone(replacement(s,values,{}))
        self.assertTrue(replacement('Revenue grew in 2023 vs. 2022.',values,{}))

    def test_citations(self):
        hits = [dict(file=f,seq=n) for f,n in [('a.htm',1),('b.htm',1),('b.htm',2)]]
        refs = []
        audit = citations('seq 1. B.htm (seq 1, 2). seq 7.',hits,refs)
        self.assertEqual(refs,['b.htm#1','b.htm#2'])
        self.assertIsNone(audit[0]['ref'])
        self.assertIsNone(audit[-1]['ref'])

    def test_debt_header(self):
        class Index:
            def execute(self,sql,params):
                return [(1,'Consolidated Balance Sheets / (in millions) / December 31, / 2022 | | 2023')]
        hits = [dict(file='a-20231231.htm',seq=5,text='Long-term debt, net | 100 | | 50')]
        self.assertFalse(debt_table(Index(),'1',hits,'2023-12-31'))

    def test_product_sum(self):
        class Index:
            total = 33

            def execute(self,sql,params):
                header = 'Net product sales by product (in millions) / 2023 | | 2022 | | 2021'
                row = f'2023 | | 2022 | | 2021 / A | 11 | 10 / B | 22 | 20 / Total | {self.total} | 30'
                return [('x.htm',4,header,6,row)]
        index = Index()
        self.assertTrue(breakdown(index,'1','product sales','2023-12-31'))
        index.total = 34
        self.assertFalse(breakdown(index,'1','product sales','2023-12-31'))

    def test_no_guessed_sources(self):
        events = [dict(event='start',question=dict(company_cik='1',question='Market risks?'))]
        with self.assertRaises(ValueError):
            improve('Missing sources',events,None,None,{})


if __name__=='__main__':
    unittest.main()
