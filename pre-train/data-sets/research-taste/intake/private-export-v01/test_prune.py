import json, pathlib, tempfile, unittest
from prune import candidate, run
P=pathlib.Path
QUESTION='Design an experiment to test whether model training improves gradient calibration. Include a baseline, held-out evaluation and a hypothesis.'
ANSWER=('The proposed benchmark measures model training against a fixed baseline. The hypothesis is that a stronger verifier improves calibration. '
        'An ablation isolates the gradient intervention and uses matched compute. A counterexample would be a benchmark where held-out accuracy declines despite better training loss. '
        'Record uncertainty and compare seed-level outcomes. The control group must receive the same dataset and token budget. Preserve the negative result in the report and distinguish measurement from speculation. '
        'Repeat the experiment with an independent evaluation set and use a paired bootstrap over matched seeds.')
def conv(q=QUESTION,a=ANSWER): return {'messages':[{'role':'user','content':q},{'role':'assistant','content':a}]}
class IntakeTests(unittest.TestCase):
    def test_research(self):
        r,reason=candidate(conv()); self.assertEqual(reason,'candidate'); self.assertEqual(r['lane'],'research-taste'); self.assertEqual(r['status'],'private_review_only')
    def test_private(self):
        for suffix in [' Contact person@example.com',' password: fakecredential',' C:\\Users\\Example\\file',' My medical record is here',' -----BEGIN PRIVATE KEY-----']:
            r,reason=candidate(conv(a=ANSWER+suffix)); self.assertIsNone(r); self.assertTrue(reason.startswith('privacy:'))
    def test_branch(self):
        def node(role,text,parent,channel=None): return {'parent':parent,'message':{'author':{'role':role},'content':{'content_type':'text','parts':[text]},'channel':channel}}
        c={'current_node':'final','mapping':{'root':{'parent':None,'message':None},'q':node('user',QUESTION,'root'),'hidden':node('assistant','SECRET_REASONING','q','analysis'),'final':node('assistant',ANSWER,'hidden','final'),'alt':node('assistant','ALTERNATIVE_BRANCH','q','final')}}
        r,_=candidate(c); self.assertNotIn('SECRET_REASONING',r['text']); self.assertNotIn('ALTERNATIVE_BRANCH',r['text']); self.assertEqual(len(r['messages']),2)
    def test_code(self):
        r,_=candidate(conv(a=ANSWER+'\n'+chr(96)*3+'python\nSECRET_CODE\n'+chr(96)*3)); self.assertNotIn('SECRET_CODE',r['text']); self.assertIn('code_omitted',r['flags'])
    def test_low_signal(self): self.assertEqual(candidate(conv('Hello','Hello'))[1],'low_research_signal')
    def test_run(self):
        with tempfile.TemporaryDirectory() as d:
            d=P(d); source=d/'conversations.json'; source.write_text(json.dumps([conv(),conv(),conv(a=ANSWER+' Contact person@example.com'),conv('Hello','Hello'),{'bad':True}])); m=run(source,d/'review'); self.assertEqual(m['counts']['candidate'],1); self.assertEqual(m['counts']['exact_duplicate'],1); self.assertEqual(m['counts']['low_research_signal'],1); self.assertEqual(m['counts']['schema_error'],1); self.assertEqual(m['admitted_tokens'],0); self.assertIsNone(m['candidate_tokens']); self.assertFalse(m['complete']); self.assertNotIn('person@example.com',(d/'review'/m['shards'][0]['file']).read_text())
    def test_git_output(self):
        with tempfile.TemporaryDirectory() as d:
            d=P(d); (d/'.git').mkdir(); s=d/'conversations.json'; s.write_text('[]'); self.assertRaises(ValueError,run,s,d/'output')
if __name__=='__main__': unittest.main()
