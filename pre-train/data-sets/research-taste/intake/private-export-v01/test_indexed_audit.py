import json, tempfile, unittest
import numpy as np
from prune import P, run
from test_prune import conv, ANSWER
from semantic_audit import LexicalEncoder
from indexed_audit import VectorIndex, audit

class FixedEncoder:
    identity={'kind':'synthetic_fixture'}
    def encode(self, texts): return np.tile(np.array([[1.,0.]],dtype=np.float32),(len(texts),1))

class IndexedTests(unittest.TestCase):
    def fixture(self,d):
        p=d/'conversations.json'; p.write_text(json.dumps([conv()])); run(p,d/'review'); ref=d/'ref.jsonl'; ref.write_text(json.dumps({'text':ANSWER.replace('calibration','reliability')+' 95%'})+'\n'); return ref
    def test_fixture_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); ref=self.fixture(d); r=audit(d/'review',d/'out',[ref],FixedEncoder(),sample=100)
            self.assertEqual(r['sampled_pair_recall'],1); self.assertFalse(r['admission_eligible']); self.assertGreater(r['counts']['exact_threshold_pairs'],0)
            self.assertTrue(json.loads((d/'out'/'indexed_queue.jsonl').read_text())['matches'][0]['numeric_difference'])
    def test_neighbor_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); ref=self.fixture(d)
            with self.assertRaisesRegex(ValueError,'neighbor cap'): audit(d/'review',d/'out',[ref],FixedEncoder(),neighbor_cap=1)
            self.assertFalse((d/'out'/'indexed_receipt.json').exists())
    def test_real_lexical(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); ref=self.fixture(d); r=audit(d/'review',d/'out',[ref],LexicalEncoder(),threshold=.5,sample=100)
            self.assertGreater(r['counts']['exact_threshold_pairs'],0); self.assertEqual(r['status'],'private_indexed_triage_only')
    def test_zero_match_recall_is_null(self):
        class Orthogonal:
            identity={'kind':'fixture'}
            def encode(self, texts): return np.array([[1.,0.] if 'user:' not in t and 'assistant:' not in t else [0.,1.] for t in texts],dtype=np.float32)
        # directly test the vector layer with distinct documents
        with tempfile.TemporaryDirectory() as tmp:
            idx=VectorIndex(P(tmp),tables=2,bits=4)
            try:
                idx.append(Orthogonal(),[('r','reference',0,1,'x','hello'),('c','candidate',0,1,'x','user: hi')]); idx.finish(); self.assertEqual(idx.exact(1,.99,32),{})
            finally: idx.close()
if __name__=='__main__': unittest.main()
