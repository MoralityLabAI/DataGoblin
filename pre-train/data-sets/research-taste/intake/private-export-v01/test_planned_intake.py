import gzip,json,tempfile,unittest,zipfile
from pathlib import Path as P
from planned_intake import plan,run,validate
from planned_release import verify_coverage
from prune import file_sha
from test_prune import conv,ANSWER

class PlannedTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.root=P(self.temp.name); self.src=self.root/'src'; self.src.mkdir()
    def prepare(self):
        d=self.root/'plan'; plan(self.src,d,'synthetic-revision'); path=d/'plan.json'; p=json.loads(path.read_text())
        for e in p['entries']: e.update(decision='include' if e['supported'] else 'exclude',reason='synthetic reviewed fixture')
        path.write_text(json.dumps(p)); return path
    def source(self,rows): (self.src/'generic-name.json').write_text(json.dumps(rows))
    def test_generic_and_excluded(self):
        self.source([conv()]); (self.src/'notes.txt').write_text('unrelated'); p=self.prepare(); m=run(self.src,p,self.root/'out'); self.assertTrue(m['complete']); self.assertEqual(m['counts']['candidate'],1); self.assertEqual(m['admitted_tokens'],0); self.assertIsNone(m['candidate_tokens']); ledger=json.loads((self.root/'out/review/source_coverage.json').read_text()); self.assertEqual(len(ledger['entries']),2)
    def test_pending(self):
        self.source([conv()]); d=self.root/'p'; plan(self.src,d); self.assertRaises(ValueError,run,self.src,d/'plan.json',self.root/'out')
    def test_mutated_source(self):
        self.source([conv()]); p=self.prepare(); self.source([conv(),conv()]); self.assertRaises(ValueError,run,self.src,p,self.root/'out')
    def test_resume(self):
        self.source([conv(),conv(),conv(a=ANSWER+' Contact person@example.com'),conv('Hello','Hello'),conv(a=ANSWER+' A new experiment achieved 71 percent accuracy.')]); p=self.prepare(); out=self.root/'out'
        with self.assertRaises(InterruptedError): run(self.src,p,out,batch_size=2,interrupt_after=2)
        self.assertFalse((out/'review').exists()); resumed=run(self.src,p,out,batch_size=2); clean=run(self.src,p,self.root/'clean',batch_size=2); self.assertEqual(resumed,clean); self.assertEqual(resumed['counts']['conversations_seen'],5); self.assertEqual(resumed['counts']['exact_duplicate'],1); self.assertEqual(resumed['counts']['candidate'],2); self.assertEqual(run(self.src,p,out),resumed)
    def test_zip_gzip(self):
        with zipfile.ZipFile(self.src/'mixed.zip','w') as z:
            z.writestr('generic.jsonl.gz',gzip.compress((json.dumps(conv())+'\n').encode())); z.writestr('photo.png',b'fixture')
        p=self.prepare(); m=run(self.src,p,self.root/'out'); self.assertTrue(m['complete']); self.assertEqual(m['counts']['candidate'],1)
    def test_malformed_no_release(self):
        (self.src/'data.jsonl').write_text(json.dumps(conv())+'\n{broken\n'); p=self.prepare(); out=self.root/'out'; self.assertRaises(ValueError,run,self.src,p,out,batch_size=1); self.assertFalse((out/'review').exists())
    def test_schema_error_incomplete(self):
        self.source([conv(),{'unexpected':True}]); p=self.prepare(); m=run(self.src,p,self.root/'out'); self.assertFalse(m['complete']); self.assertEqual(m['counts']['schema_error'],1)
    def test_output_in_source(self):
        self.source([conv()]); self.assertRaises(ValueError,plan,self.src,self.src/'out')
    def test_plan_binding(self):
        self.source([conv(),conv()]); p=self.prepare(); out=self.root/'out'; self.assertRaises(InterruptedError,run,self.src,p,out,batch_size=1,interrupt_after=1); data=json.loads(p.read_text()); data['entries'][0]['reason']='changed'; p.write_text(json.dumps(data)); self.assertRaises(ValueError,run,self.src,p,out)
    def test_coverage(self):
        self.source([conv(),conv()]); p=self.prepare(); out=self.root/'out'; run(self.src,p,out); r=verify_coverage(self.src,p,out/'review'); self.assertEqual(r['conversations_seen'],2); self.assertEqual(r['included_entries'],1)
    def test_coverage_tamper(self):
        self.source([conv()]); p=self.prepare(); out=self.root/'out'; run(self.src,p,out); review=out/'review'; c=review/'source_coverage.json'; v=json.loads(c.read_text()); v['entries'][0]['rows']=2; c.write_text(json.dumps(v)); m=review/'manifest.json'; a=json.loads(m.read_text()); a['source_coverage_sha256']=file_sha(c); m.write_text(json.dumps(a)); self.assertRaises(ValueError,verify_coverage,self.src,p,review)
    def test_source_pointer_tamper(self):
        self.source([conv()]); p=self.prepare(); out=self.root/'out'; run(self.src,p,out); review=out/'review'; m=review/'manifest.json'; a=json.loads(m.read_text()); shard=review/a['shards'][0]['file']; row=json.loads(shard.read_text()); row['source_ordinal']=999; shard.write_text(json.dumps(row)+'\n'); a['shards'][0].update(bytes=shard.stat().st_size,sha256=file_sha(shard)); m.write_text(json.dumps(a)); self.assertRaises(ValueError,verify_coverage,self.src,p,review)
if __name__=='__main__': unittest.main()
