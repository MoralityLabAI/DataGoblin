import json, tempfile, unittest, zipfile
from prune import P, run, file_sha, digest, normal
from review_gate import inventory, audit, admit, jsonl, CHECKS
from test_prune import conv, ANSWER

class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.d=P(self.tmp.name); self.addCleanup(self.tmp.cleanup)
        s=self.d/'conversations.json'; s.write_text(json.dumps([conv()])); self.review=self.d/'review'; self.m=run(s,self.review)
        # Simulate a tokenized manifest for gate tests only. Not a real tokenizer count.
        p=self.review/self.m['shards'][0]['file']; r=next(jsonl(p)); r['tokens']=100; p.write_text(json.dumps(r)+'\n'); self.m['shards'][0].update(bytes=p.stat().st_size,sha256=file_sha(p)); self.m['tokenizer_sha256']='fixture'; self.m['candidate_tokens']=100; (self.review/'manifest.json').write_text(json.dumps(self.m)); self.r=r
    def ref(self,text='Unrelated reference corpus text'):
        p=self.d/'ref.jsonl'; p.write_text(json.dumps({'text':text})+'\n'); return p
    def queue(self,ref=None):
        a=self.d/'audit'; audit(self.review,a,[ref or self.ref()]); return a,next(jsonl(a/'queue.jsonl'))
    def decide(self,q,approve=True):
        q.update(decision='approve' if approve else 'reject',checks={k:True for k in CHECKS},reviewer='synthetic-reviewer',group_id='g1',split='train'); p=self.d/'decisions.jsonl'; p.write_text(json.dumps(q)+'\n'); return p
    def test_inventory(self):
        z=self.d/'export.zip'
        with zipfile.ZipFile(z,'w') as f: f.writestr('conversations.json','[]'); f.writestr('unknown.parquet','fixture')
        o=self.d/'inv'; self.assertEqual(inventory(z,o)['archive_members'],2); self.assertFalse(json.loads((o/'inventory.json').read_text())['complete_for_pruning'])
    def test_admit_approved(self):
        a,q=self.queue(); self.assertIsNone(q['overlap']); o=self.d/'release'; self.assertEqual(admit(self.review,a,self.decide(q),o)['approved_tokens'],100); self.assertEqual(next(jsonl(o/'research-taste-train.jsonl'))['text'],self.r['text'])
    def test_exact_overlap_blocks(self):
        a,q=self.queue(self.ref(self.r['text'])); self.assertTrue(q['overlap']['exact']); self.assertRaises(ValueError,admit,self.review,a,self.decide(q),self.d/'release')
    def test_missing_checks_blocks(self):
        a,q=self.queue(); d=self.decide(q); q['checks']['privacy']=False; d.write_text(json.dumps(q)+'\n'); self.assertRaises(ValueError,admit,self.review,a,d,self.d/'release')
    def test_tamper_blocks(self):
        a,q=self.queue(); (self.review/self.m['shards'][0]['file']).write_text('corrupt'); self.assertRaises(ValueError,admit,self.review,a,self.decide(q),self.d/'release')
    def test_missing_decision_blocks(self):
        a,q=self.queue(); d=self.d/'decisions.jsonl'; d.write_text(''); self.assertRaises(ValueError,admit,self.review,a,d,self.d/'release')
    def test_reject_zero(self):
        a,q=self.queue(); self.assertEqual(admit(self.review,a,self.decide(q,False),self.d/'release'),{})
    def test_prefix_overlap(self):
        from review_gate import Index
        idx=Index(self.d/'idx.sqlite'); t=' '.join('word'+str(i) for i in range(700)); idx.add(t,'existing_corpus'); hit=idx.match('prefix '+t+' '+' '.join('novel'+str(i) for i in range(500))); self.assertFalse(hit['exact']); self.assertGreater(hit['reference_fraction'],.9); self.assertLess(hit['candidate_fraction'],.9); idx.db.close()
if __name__=='__main__': unittest.main()
