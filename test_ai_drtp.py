import unittest
import numpy as np
import pandas as pd
from ai_drtp import demo_inputs, risk_scores, prioritize, evaluate

class PrototypeTests(unittest.TestCase):
    def setUp(self):
        self.c, self.t, self.m = demo_inputs()
        self.r = risk_scores(self.c)

    def test_example(self):
        self.assertAlmostEqual(self.r.set_index('component').loc['M01','risk'], .546)

    def test_bounds(self):
        self.assertTrue(self.r['risk'].between(0,1).all())

    def test_bad_weights(self):
        with self.assertRaises(ValueError): risk_scores(self.c, (.5,.5,.5))

    def test_missing(self):
        c = self.c.copy(); c.loc[0,'S'] = np.nan
        with self.assertRaises(ValueError): risk_scores(c)

    def test_out_of_range(self):
        c = self.c.copy(); c.loc[0,'P'] = 1.1
        with self.assertRaises(ValueError): risk_scores(c)

    def test_monotonic(self):
        c = self.c.copy(); c.loc[0,'P'] = .8
        self.assertGreater(risk_scores(c).set_index('component').loc['M01','risk'], .546)

    def test_duplicate(self):
        with self.assertRaises(ValueError): risk_scores(pd.concat([self.c,self.c.iloc[:1]]))

    def test_all_tests_retained(self):
        p = prioritize(self.t, self.m, self.r)
        self.assertEqual(set(p['test']), set(self.t['test']))
        self.assertEqual(p['test'].tolist(), ['TC01','TC04','TC06','TC03','TC02','TC05'])
        self.assertEqual(int(p['mandatory'].sum()), 3)

    def test_max_and_tie(self):
        p = prioritize(self.t, self.m, self.r).set_index('test')
        self.assertAlmostEqual(p.loc['TC06','risk'], p.loc['TC04','risk'])
        self.assertLess(p.loc['TC04','rank'], p.loc['TC06','rank'])

    def test_unmapped(self):
        with self.assertRaises(ValueError): prioritize(self.t, self.m.iloc[:-2], self.r)

    def test_unknown_component(self):
        m = self.m.copy(); m.loc[0,'component'] = 'UNKNOWN'
        with self.assertRaises(ValueError): prioritize(self.t,m,self.r)

    def test_metrics(self):
        m = evaluate(np.array([0,0,1,1]), np.array([.1,.7,.4,.9]))
        self.assertEqual([m['tn'],m['fp'],m['fn'],m['tp']],[1,1,1,1])
        self.assertAlmostEqual(m['recall'], .5)
        self.assertAlmostEqual(m['f1'], .5)

if __name__ == '__main__': unittest.main(verbosity=2)
