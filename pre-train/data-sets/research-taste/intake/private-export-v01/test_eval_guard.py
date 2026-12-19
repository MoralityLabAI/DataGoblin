import json,tempfile,unittest
from prune import P, run, file_sha
from test_prune import conv, ANSWER
from test_semantic_audit import FixtureEncoder
from review_gate import audit as lexical, jsonl
from semantic_audit import audit as semantic
from eval_guard import audit, validate, minimizers

class GuardTests(unittest.TestCase):
    def fixture(self,d,holdout=ANSWER):
        p=d/'conversations.json'; p.write_text(json.dumps([conv()])); run(p,d/'review'); h=d/'holdout.jsonl'; h.write_text(json.dumps({'text':holdout})+'\n'); return h
    def test_embedded_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); h=self.fixture(d,' '.join(ANSWER.split()[10:55])); r=audit(d/'review',d/'hold',[h]); self.assertEqual(r['counts']['blocked_rows'],1)
    def test_short_turn(self):
        from test_prune import QUESTION
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); h=self.fixture(d,QUESTION); audit(d/'review',d/'hold',[h]); self.assertTrue(next(jsonl(d/'hold'/'holdout_queue.jsonl'))['exact_turn'])
    def test_winnowing_guarantee(self):
        s=' '.join('word'+str(i) for i in range(100)); fragment=' '.join(s.split()[27:58]); self.assertTrue(set(minimizers(s)) & set(minimizers(fragment,16,1)))
    def test_unrelated(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); h=self.fixture(d,'Astronomical observations of binary pulsars.'); r=audit(d/'review',d/'hold',[h]); self.assertEqual(r['counts']['blocked_rows'],0)
    def test_guard_blocks_semantic_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); h=self.fixture(d,'Astronomical observations of binary pulsars.'); audit(d/'review',d/'hold',[h]); lexical(d/'review',d/'lex',[h]); semantic(d/'review',d/'sem',[h],FixtureEncoder()); q=next(jsonl(d/'lex'/'queue.jsonl')); q.update(decision='approve',split='train'); p=d/'decisions.jsonl'; p.write_text(json.dumps(q)+'\n')
            with self.assertRaisesRegex(ValueError,'semantic holdout match'): validate(d/'review',d/'lex',d/'sem',d/'hold',p)
            q['decision']='reject'; p.write_text(json.dumps(q)+'\n'); self.assertEqual(validate(d/'review',d/'lex',d/'sem',d/'hold',p),file_sha(d/'hold'/'holdout_receipt.json'))
            (d/'hold'/'semantic_holdout_ids.jsonl').write_text('{}\n'); self.assertRaises(ValueError,validate,d/'review',d/'lex',d/'sem',d/'hold',p)
    def test_missing_holdout_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=P(tmp); h=self.fixture(d); audit(d/'review',d/'hold',[h]); ref=d/'other.jsonl'; ref.write_text(json.dumps({'text':'other'})); lexical(d/'review',d/'lex',[ref]); semantic(d/'review',d/'sem',[ref],FixtureEncoder())
            with self.assertRaisesRegex(ValueError,'holdout missing'): validate(d/'review',d/'lex',d/'sem',d/'hold',d/'missing')
if __name__=='__main__': unittest.main()
