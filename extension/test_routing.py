"""用模拟响应检查字段、停止与复核逻辑，无需真实模型调用。"""
import unittest
from unittest.mock import patch

from routing import MODES, choose, decision, normalize, summarize


class RoutingTests(unittest.TestCase):
    def test_choices(self):
        compact = decision('compact')['properties']['tool']['enum']
        self.assertEqual(len(compact),9)
        for tool in compact:
            action = normalize({'tool':tool},True)
            self.assertEqual(normalize(action,False),action)

    def test_fields(self):
        self.assertEqual(decision('full')['required'],['tool','group','terms'])
        self.assertEqual(decision('two_fields')['required'],['tool','group'])
        self.assertEqual(decision('compact')['required'],['tool'])

    def test_invalid_action(self):
        for action in ['metrics:unknown','report:cash','metrics']:
            with self.assertRaises(ValueError):
                normalize({'tool':action},True)

    @patch('routing.chat')
    def test_finish(self,chat):
        chat.return_value = ('{"tool":"finish"}',{'stop':'stop'})
        for mode in MODES:
            self.assertEqual(choose([],'',mode,lambda *a,**k:None),{'tool':'finish'})
        self.assertEqual(chat.call_count,len(MODES))

    @patch('routing.chat')
    def test_confirm(self,chat):
        chat.side_effect = [('{"tool":"change:cash"}',{'stop':'stop'}),
                            ('{"tool":"metrics","group":"earnings","terms":""}',{'stop':'stop'})]
        action = choose([],'','gated',lambda *a,**k:None)
        self.assertEqual(action,dict(tool='metrics',group='earnings'))
        self.assertEqual(chat.call_count,2)

    @patch('routing.chat')
    def test_retry_cost(self,chat):
        calls = []
        def log(event,**data):
            calls.append(dict(event=event,**data))
        chat.side_effect = [('',dict(stop='length',input=10,output=5,seconds=1)),
                            ('{"tool":"finish","group":"cash"}',dict(stop='stop',input=10,output=4,seconds=1))]
        action = choose([],'','two_fields',log)
        log('decision',action=action,same=True)
        self.assertEqual(summarize(calls),dict(count=1,calls=2,errors=1,matched=1,continued=0,
                                               input=20,output=9,seconds=2))


if __name__=='__main__':
    unittest.main()
