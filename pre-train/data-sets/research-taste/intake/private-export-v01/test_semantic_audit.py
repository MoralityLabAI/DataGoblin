import json, tempfile, unittest
import numpy as np
from prune import P, run, Dedup, candidate
from test_prune import conv, ANSWER
from semantic_audit import audit, segments, LexicalEncoder

class FixtureEncoder:
    identity={'kind':'synthetic_fixture'}
    def encode(self,texts): return np.tile(np.array([[1.,0.]],dtype=np.float32),(len(texts),1))

class SemanticTests(unittest.TestCase):
    def fixture(self,d):
        source=d/'conversations.json'; source.write_text(json.dumps([conv()])); run(source,d/'review')
        ref=d/'reference.jsonl'; ref.write_text(json.dumps({'text':ANSWER.replace('calibration','reliability')+' 95%'})+'\n'); return ref
    def test_near_duplicate_retained(self):
        with tempfile.TemporaryDirectory() as t:
            d=Dedup(P(t)/'d.sqlite'); a={'id':'a','text':ANSWER,'flags':[]}; b={'id':'b','text':ANSWER,'flags':[]}
            self.assertIsNone(d.check(a)); self.assertIsNone(d.check(b)); self.assertIn('near_duplicate_review',b['flags']); self.assertEqual(d.check(b),'exact_duplicate'); d.db.close()
    def test_math_not_folded(self):
        a,_=candidate(conv(a=ANSWER+' Consider X².'))
        b,_=candidate(conv(a=ANSWER+' Consider x².'))
        self.assertNotEqual(a['id'],b['id']); self.assertIn('X²',a['text'])
    def test_segment_coverage(self):
        s=list(segments(' '.join(map(str,range(175))),80,60)); self.assertEqual([(x,y) for x,y,_ in s],[(0,80),(60,140),(120,175)])
    def test_scoring_and_numeric_difference(self):
        with tempfile.TemporaryDirectory() as t:
            d=P(t); r=self.fixture(d); stats=audit(d/'review',d/'audit',[r],FixtureEncoder(),.99)
            self.assertEqual(stats['matched_candidates'],1); self.assertGreater(stats['numeric_difference_pairs'],0); self.assertFalse((d/'audit'/'vectors.f32').exists())
            q=json.loads((d/'audit'/'semantic_queue.jsonl').read_text()); self.assertEqual(q['matches'][0]['kind'],'reference'); self.assertTrue(q['matches'][0]['numeric_difference'])
    def test_budget_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            d=P(t); r=self.fixture(d)
            with self.assertRaises(ValueError): audit(d/'review',d/'audit',[r],FixtureEncoder(),max_pairs=1)
            self.assertFalse((d/'audit').exists())
    def test_lexical_baseline(self):
        with tempfile.TemporaryDirectory() as t:
            d=P(t); r=self.fixture(d); stats=audit(d/'review',d/'audit',[r],LexicalEncoder(),.5)
            self.assertEqual(stats['matched_candidates'],1)
            receipt=json.loads((d/'audit'/'semantic_receipt.json').read_text()); self.assertEqual(receipt['encoder']['kind'],'lexical_baseline')
if __name__=='__main__': unittest.main()
