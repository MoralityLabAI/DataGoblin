import json, tempfile, unittest
from prune import P, run, file_sha
from review_gate import audit, jsonl
from semantic_audit import audit as semantic_audit
from test_semantic_audit import FixtureEncoder
from test_prune import conv, ANSWER
from admit_strict import validate_semantic, recount

class StrictTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.d=P(tmp.name)
        self.review=self.d/'review'; self.lex=self.d/'lex'; self.sem=self.d/'sem'; self.dec=self.d/'decisions.jsonl'; self.tok=self.d/'tokenizer.json'
        source=self.d/'conversations.json'; source.write_text(json.dumps([conv()])); m=run(source,self.review)
        self.tok.write_text('synthetic tokenizer fixture'); p=self.review/m['shards'][0]['file']; r=next(jsonl(p)); r['tokens']=123; p.write_text(json.dumps(r)+'\n'); m['shards'][0].update(bytes=p.stat().st_size,sha256=file_sha(p)); m['tokenizer_sha256']=file_sha(self.tok); m['candidate_tokens']=123; (self.review/'manifest.json').write_text(json.dumps(m))
        ref=self.d/'ref.jsonl'; ref.write_text(json.dumps({'text':'Unrelated reference text with 42 items.'})+'\n'); audit(self.review,self.lex,[ref]); semantic_audit(self.review,self.sem,[ref],FixtureEncoder())
        self.q=next(jsonl(self.lex/'queue.jsonl')); self.s=next(jsonl(self.sem/'semantic_queue.jsonl')); self.q.update(decision='approve',semantic_matches=[]); self.save()
    def save(self): self.dec.write_text(json.dumps(self.q)+'\n')
    def pretend_semantic(self):
        # Tests only: a receipt simulates real encoder metadata. Never a real semantic result.
        p=self.sem/'semantic_receipt.json'; x=json.loads(p.read_text()); x['encoder']={'kind':'local_sentence_transformer','fixture':True}; p.write_text(json.dumps(x))
    def validate(self): return validate_semantic(self.review,self.lex,self.sem,self.dec)
    def test_fixture_cannot_admit(self): self.assertRaises(ValueError,self.validate)
    def test_missing_adjudication(self): self.pretend_semantic(); self.assertRaises(ValueError,self.validate)
    def test_adjudicated(self):
        self.pretend_semantic(); self.q['semantic_matches']=[{'other_id':m['other_id'],'kind':m['kind'],'outcome':'distinct_result','reason':'synthetic review fixture'} for m in self.s['matches']]; self.save(); self.assertEqual(self.validate(),file_sha(self.sem/'semantic_receipt.json'))
    def test_token_recount(self):
        self.assertEqual(recount(self.review,self.tok,lambda t:123),123); self.assertRaises(ValueError,recount,self.review,self.tok,lambda t:122); self.tok.write_text('changed'); self.assertRaises(ValueError,recount,self.review,self.tok,lambda t:123)
    def test_semantic_queue_tampering(self):
        self.pretend_semantic(); (self.sem/'semantic_queue.jsonl').write_text('{}\n'); self.assertRaises(ValueError,self.validate)
if __name__=='__main__': unittest.main()
