import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
from holdout import choose, ROOT, sha, PRIOR_HASH


class HoldoutTests(unittest.TestCase):
    def test_frozen_ids(self):
        self.assertEqual(sha((ROOT/'used_ids.json').read_text()),PRIOR_HASH)

    def test_disjoint(self):
        def record(i,stem):
            return dict(id=i,question=stem,answerKey='2',
                        choices=dict(label=list('1234'),text=list('abcd')))
        arc=[record(i,k) for i,k in enumerate(['old',' OLD  ','TRAIN','new','next'])]
        train=[record(7,' train ')]
        val=['a'*650,'A'*700,'x'*680,'b'*651,'z'*20,'b'*651]
        a=choose(arc,train,[0],val,['x'*650],2,2)
        b=choose(arc[::-1],train,[0],val[::-1],['x'*650],2,2)
        self.assertEqual(a,b)
        self.assertEqual({r[0] for r in a['arc']},{3,4})
        self.assertTrue(all(r[-1]=='B' for r in a['arc']))
        self.assertEqual({t[0].lower() for t in a['wiki']},{'a','b'})
        with self.assertRaises(ValueError):
            choose(arc,train,[0],val,['x'*650],3,2)
