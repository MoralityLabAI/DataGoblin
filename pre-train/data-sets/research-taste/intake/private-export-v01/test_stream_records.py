import io,json,random,tempfile,unittest,sqlite3
from pathlib import Path as P
from stream_records import records
from planned_intake import plan,run
from test_prune import conv,ANSWER

class StreamingTests(unittest.TestCase):
    def parse(self,data,chunk=7,limit=10000,name='data.json'):
        f=io.BytesIO(data); result=list(records(f,name,max_chars=limit,chunk_chars=chunk)); self.assertFalse(f.closed); return result
    def test_small_chunks_unicode_escapes_numbers(self):
        rows=[{'content':'é 中 🧪 \\" ] , {'},[1,-.1,1e30,2.5e-5,True,None],{},42,'x',-123,0]
        data=json.dumps(rows,ensure_ascii=False).encode()
        for n in (1,2,3,7,19,64): self.assertEqual(self.parse(data,n),rows)
    def test_whitespace_and_bom(self):
        self.assertEqual(self.parse(b'\xef\xbb\xbf'+b' '*200+b'[ '+b' '*50+b'{} ]  ',2,10),[{}])
        self.assertEqual(self.parse(b' [ \r\n ] '),[])
    def test_malformed(self):
        for data in (b'[{',b'[{},]',b'[{} {}]',b'[{"a":1} ] extra',b'{"a":1}',b'[1e]',b'[NaN]',b'[1 2]',b'[] []',b'[',b'[true',b'[,{}]'):
            with self.subTest(data=data): self.assertRaises(ValueError,self.parse,data,2)
    def test_record_bound(self):
        self.assertRaises(ValueError,self.parse,b'["'+b'a'*33+b'"]',2,32)
        self.assertEqual(self.parse(b'["'+b'a'*30+b'"]',2,32),['a'*30])
        self.assertRaises(ValueError,self.parse,b'"'+b'a'*33+b'"\n',3,32,'data.jsonl')
    def test_jsonl(self):
        self.assertEqual(self.parse(b'\xef\xbb\xbf{}\r\n\n  [1,2]\nnull',name='data.jsonl'),[{},[1,2],None])
        self.assertRaises(ValueError,self.parse,b'{}\nNaN\n',7,100,'data.jsonl')
    def test_random_chunk_parity(self):
        rng=random.Random(5)
        for i in range(50):
            rows=[{'n':rng.uniform(-1e12,1e12),'s':''.join(rng.choices('a,[]\\"🧪\n',k=rng.randrange(100)))} for _ in range(rng.randrange(20))]
            self.assertEqual(self.parse(json.dumps(rows,ensure_ascii=False).encode(),rng.randrange(1,60)),rows)
    def test_codec_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=P(tmp); src=root/'generic.json';src.write_text(json.dumps([conv(),conv(),conv(a=ANSWER+' A distinct numerical outcome of 73 percent.')]))
            plan(src,root/'plan'); pp=root/'plan/plan.json'; p=json.loads(pp.read_text()); p['entries'][0].update(decision='include',reason='synthetic');pp.write_text(json.dumps(p))
            a=run(src,pp,root/'plain',codec='plain')
            with self.assertRaises(InterruptedError):run(src,pp,root/'compressed',codec='zlib',batch_size=1,interrupt_after=1)
            with self.assertRaises(ValueError):run(src,pp,root/'compressed',codec='plain')
            b=run(src,pp,root/'compressed',codec='zlib');self.assertEqual(a,b)
            with sqlite3.connect(root/'compressed/state.sqlite') as db: self.assertEqual(db.execute('SELECT typeof(row) FROM payload LIMIT 1').fetchone()[0],'blob')
            with sqlite3.connect(root/'plain/state.sqlite') as db: self.assertEqual(db.execute('SELECT typeof(row) FROM payload LIMIT 1').fetchone()[0],'text')
if __name__=='__main__': unittest.main()
