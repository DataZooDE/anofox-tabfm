"""Acceptance logic must reject flips and >0.1% RMSE changes, even improvements."""
import copy
import csv
import unittest
import gate

class GateTests(unittest.TestCase):
    def test_committed_holdout_is_complete_and_separate(self):
        p = gate.protocol()
        self.assertEqual(sum(c['queries'] for c in p['cases']),384)
        self.assertGreaterEqual(max(c['context'] for c in p['cases']),1000)
        self.assertEqual(p['order'], ['AB','BA','AB'])
        for c in p['cases']:
            with (gate.FIXTURES/(c['name']+'.csv')).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),c['context']+c['queries'])
            self.assertEqual({r['label'] for r in rows[:c['context']]},{'c0','c1','c2'})

    def test_any_label_flip_fails_even_when_accuracy_could_improve(self):
        a = [{'row_id':'0','yhat':'c0','proba':{'c0':.6,'c1':.4}}]
        b = [{'row_id':'0','yhat':'c1','proba':{'c0':.49,'c1':.51}}]
        q = gate.quality(a,b,{},'classification')
        self.assertFalse(q['passed'])
        self.assertEqual(q['flips'],1)
        self.assertAlmostEqual(q['max_abs_dprob'],.11)
        b[0]['yhat']='c0'
        self.assertTrue(gate.quality(a,b,{},'classification')['passed'])

    def test_regression_uses_truth_and_relative_rmse(self):
        case = gate.protocol()['cases'][0]
        with (gate.FIXTURES/'linear.csv').open() as f:
            data = list(csv.DictReader(f))[case['context']:]
        a = [{'row_id':r['row_id'],'yhat':float(r['target'])+10} for r in data]
        b = copy.deepcopy(a)
        for row in b:
            row['yhat'] += .009
        self.assertTrue(gate.quality(a,b,case,'regression')['passed'])
        for row in b:
            row['yhat'] += .002
        self.assertFalse(gate.quality(a,b,case,'regression')['passed'])
        for row in b:
            row['yhat'] -= .022
        self.assertFalse(gate.quality(a,b,case,'regression')['passed'])

    def test_sql_does_not_expose_query_targets(self):
        case = gate.protocol()['cases'][2]
        sql = gate.sql(case,'classification','mitra',gate.Path('/cache'),gate.Path('/out'))
        self.assertIn('row_id < 1024',sql)
        self.assertIn('SELECT row_id,x0,x1,x2,x3 FROM data WHERE row_id >= 1024',sql)
        self.assertIn("features := ['x0','x1','x2','x3']",sql)
        self.assertNotIn('tabfm_download',sql)

if __name__ == '__main__':
    unittest.main()
