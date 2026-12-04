import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from analyze import summarize
from counterbalance import answer_key, reversed_form
from run_tom import command, execute, extract_answers, plan, run
from score import final_grade, score
from tom_data import BANK, CONFIG, ROOT, load_bank, read_csv, read_jsonl, write_csv


class OfflineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_bank()
        cls.config = json.loads(CONFIG.read_text())
        cls.jobs = list(plan(cls.items,cls.config))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def cli(self,script,*args):
        # Test the entry point under the same Python, with local cache/temp directories.
        env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(self.tmp/'mpl'),
                   TMPDIR=str(self.tmp),XDG_CACHE_HOME=str(self.tmp/'cache'))
        return subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)],env=env,
                              capture_output=True,text=True,check=True)

    def args(self,**kw):
        vals=dict(items=BANK,config=CONFIG,results=self.tmp/'raw.jsonl',subject=['gpt62-astra'],
                  condition=['quick'],workers=2,timeout=3,retries=0,limit=2,dry_run=False)
        return argparse.Namespace(**(vals|kw))

    def fake_cli(self):
        stub = """
import json, os, re, sys, time
from pathlib import Path
assert not list(Path.cwd().iterdir())
is_codex = Path(sys.argv[0]).name == 'codex'
if is_codex:
    assert Path(sys.argv[sys.argv.index('-C')+1]) == Path.cwd()
assert '--mode' not in sys.argv or sys.argv[sys.argv.index('--mode')+1]=='plan'
mode = os.environ.get('TOM_STUB_MODE','ok')
if mode=='sleep':
    print('in progress', flush=True)
    time.sleep(20)
if mode=='error':
    print('offline failure', file=sys.stderr)
    sys.exit(7)
marker = os.environ.get('TOM_STUB_MARKER')
invalid = mode=='bad' or (marker and not Path(marker).exists())
if marker:
    Path(marker).touch()
keys = re.findall(r'^(q[0-9]+)　',sys.argv[-1],re.M)
response = 'broken output' if invalid else json.dumps({'answers':dict.fromkeys(keys,'A')})
if is_codex:
    Path(sys.argv[sys.argv.index('-o')+1]).write_text(response)
    print('CLI transcript')
else:
    print(response)
"""
        for name in ('codex','agy'):
            f=self.tmp/name
            f.write_text('#!'+sys.executable+'\n'+stub)
            f.chmod(0o755)
        # The child can find only the two local stubs.
        return patch.dict(os.environ,PATH=str(self.tmp),PYTHONDONTWRITEBYTECODE='1')

    def test_schema_and_answer_key(self):
        self.assertEqual(len(self.items),51)
        self.assertEqual(Counter(q['type'] for i in self.items for q in i['questions']),{'choice':95,'free':17})
        self.assertEqual(Counter(i['variant'] for i in self.items if i['category']=='E'),{'control':3,'faux_pas':6})
        self.assertEqual((BANK.parent/'answer_key.md').read_text(),answer_key(self.items))
        self.assertEqual(len({i['story'] for i in self.items}),51)
        bad=self.tmp/'bad.jsonl'
        copy=json.loads(json.dumps(self.items))
        del copy[-1]['questions'][-1]['rubric']['required']
        bad.write_text(''.join(json.dumps(i)+'\n' for i in copy))
        with self.assertRaises((KeyError,ValueError)):
            load_bank(bad)

    def test_minimal_pairs(self):
        for f,t in zip(self.items[:20:2],self.items[1:20:2]):
            self.assertEqual(f['pair_id'],t['pair_id'])
            fs,ts=f['story'].split('。'),t['story'].split('。')
            self.assertEqual(len(fs),len(ts))
            self.assertEqual(sum(a!=b for a,b in zip(fs,ts)),1)
            answers=lambda i:[q['choices'][q['answer']] for q in i['questions']]
            self.assertEqual(answers(f)[0],answers(t)[0])
            self.assertNotEqual(*answers(f))
            self.assertEqual(*answers(t))
        for a,b in [(self.items[32],self.items[33]),(self.items[34],self.items[35])]:
            self.assertEqual(a['pair_id'],b['pair_id'])
            self.assertEqual(re.findall('「([^」]+)」',a['story'])[-1],re.findall('「([^」]+)」',b['story'])[-1])

    def test_reversed_cli_and_semantics(self):
        self.cli('counterbalance.py','--out',self.tmp)
        rev=load_bank(self.tmp/'items.jsonl')
        self.assertEqual(reversed_form(rev),self.items)
        self.assertEqual((self.tmp/'answer_key.md').read_text(),answer_key(rev))
        for i,j in zip(self.items,rev):
            for q,r in zip(i['questions'],j['questions']):
                if q['type']=='choice':
                    self.assertEqual(q['choices'][q['answer']],r['choices'][r['answer']])
                    self.assertEqual(list(q['choices'].values()),list(reversed(r['choices'].values())))
                else:
                    self.assertEqual(q,r)

    def test_parser(self):
        s='{"answers":{"q1":"Ｂ","q2":"引用は「}」でもよい"}}'
        self.assertEqual(extract_answers('解答です。\n```json\n'+s+'\n```',['q1','q2']),json.loads(s)['answers'])
        self.assertEqual(extract_answers('{"answers":{"q":"B"}} 最終 {"answers":{"q":"A"}}',['q']),{'q':'A'})
        for bad in ['none','{"answers": {"q1":"A"}','{"answers": {"q1":8}}','{"answers":{"q1":" "}}',
                    '{"answers":{}}','{"answers":{"q1":"A","q2":"B"}}','{"answers":{"q1":"A","q1":"B"}}']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                extract_answers(bad,['q1'])

    def test_profiles_and_blinding(self):
        self.assertEqual(len(self.jobs),612)
        self.assertEqual(len({j['run_id'] for j in self.jobs}),612)
        for j in self.jobs:
            self.assertNotIn('"rubric"',j['prompt'])
            self.assertNotIn('典型的誤答',j['prompt'])
            self.assertNotIn(j['item_id'],j['prompt'])
            self.assertIn('ツールを使わず',j['prompt'])
            self.assertIn('物語だけ',j['prompt'])
            args=command(j,'cwd','out')
            if j['cli']=='codex':
                self.assertIn(f'model_reasoning_effort="{j["effort"]}"',args)
            else:
                self.assertTrue(j['model'].endswith(j['effort']))

    def test_dry_run_never_launches_or_writes(self):
        with patch('run_tom.subprocess.Popen',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(run(self.args(dry_run=True)),0)
        self.assertEqual(buf.getvalue().count('cwd=<empty-workdir>'),2)
        self.assertEqual(list(self.tmp.iterdir()),[])

    def test_retries_failure_resume_parallel_and_torn_tail(self):
        args=self.args(limit=1,retries=1)
        with self.fake_cli(),contextlib.redirect_stdout(io.StringIO()):
            with patch.dict(os.environ,TOM_STUB_MARKER=str(self.tmp/'marker')):
                self.assertEqual(run(args),0)
            rows=list(read_jsonl(args.results))
            self.assertEqual([r['status'] for r in rows],['parse_error','ok'])
            self.assertEqual(rows[0]['raw'],'broken output')
            self.assertEqual(rows[1]['stdout'].strip(),'CLI transcript')
            self.assertEqual([r['attempt'] for r in rows],[1,2])
            with args.results.open('ab') as f:
                f.write(b'{"torn":')
            self.assertEqual(run(self.args()),0)
            rows=list(read_jsonl(args.results))
            self.assertEqual(len(rows),4)
            self.assertEqual(len({r['run_id'] for r in rows if r['status']=='ok'}),3)
            with patch.dict(os.environ,TOM_STUB_MODE='bad'):
                self.assertEqual(run(args),1)
            self.assertEqual(run(args),0)
            rows=list(read_jsonl(args.results))
            self.assertEqual([r['attempt'] for r in rows[-3:]],[1,2,3])
            self.assertEqual(len({r['run_id'] for r in rows[-3:]}),1)

    def test_agy_timeout_and_cli_failure(self):
        job=next(j for j in self.jobs if j['cli']=='agy')
        with self.fake_cli():
            self.assertEqual(execute(job,self.tmp,3,1)['status'],'ok')
            with patch.dict(os.environ,TOM_STUB_MODE='sleep'):
                timed=execute(job,self.tmp,.4,1)
                self.assertEqual(timed['status'],'timeout')
                self.assertIn('in progress',timed['raw'])
            with patch.dict(os.environ,TOM_STUB_MODE='error'):
                err=execute(job,self.tmp,3,1)
                self.assertEqual(err['status'],'cli_error')
                self.assertEqual(err['returncode'],7)
                self.assertIn('offline failure',err['stderr'])

    def synthetic_rows(self):
        lookup={i['id']:i for i in self.items}
        for j in self.jobs:
            if j['subject'] not in ('gpt62-astra','gpt62-sol'):
                continue
            i=lookup[j['item_id']]
            aa={q['qid']:q.get('answer','擬似記述') for q in i['questions']}
            if j['subject']=='gpt62-astra' and j['condition']=='quick':
                if i['id']=='A01F':
                    aa['q2']='Z'
                if i['id']=='A02T':
                    aa['q1']=next(k for k in i['questions'][0]['choices'] if k!=aa['q1'])
                if i['id']=='A03F':
                    yield dict(j,status='parse_error',attempt=1,answers=None)
                    continue
            yield dict(j,status='ok',attempt=1,answers=aa)

    def test_score_analyze_end_to_end(self):
        raw=self.tmp/'raw.jsonl'
        raw.write_text(''.join(json.dumps(r)+'\n' for r in self.synthetic_rows()))
        self.cli('score.py','--raw',raw,'--out',self.tmp/'pre')
        sheet=read_csv(self.tmp/'pre/review.csv')
        self.assertEqual(len(sheet),4*17)
        for g in sheet:
            g.update(human='1',llm='1')
        g=sheet[0]
        g.update(llm='0',adjudicated='1')
        ratings=self.tmp/'ratings.csv'
        write_csv(ratings,sheet,list(g))
        self.cli('score.py','--raw',raw,'--grades',ratings,'--out',self.tmp/'post')
        self.cli('analyze.py','--scores',self.tmp/'post/scores.csv','--out',self.tmp/'plots')
        for name in ['heatmap','pairs','conditions']:
            self.assertEqual((self.tmp/f'plots/{name}.png').read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
        load=lambda name:read_csv(self.tmp/f'plots/{name}.csv')
        quick=lambda r:r['subject']=='gpt62-astra' and r['condition']=='quick'
        cat=next(r for r in load('categories') if quick(r) and r['category']=='ALL')
        self.assertEqual([cat[k] for k in ('correct','scored','expected','failed','pending','invalid_choice')],
                         ['108','110','112','2','0','1'])
        pair=next(r for r in load('pairs') if quick(r) and r['category']=='A')
        self.assertEqual((pair['both_correct'],pair['complete']),('7','9'))
        joint=[r for r in load('reality_belief') if quick(r)]
        self.assertEqual([r['reality_only'] for r in joint],['1','0'])
        self.assertEqual([r['belief_only'] for r in joint],['0','1'])
        cond=next(r for r in load('conditions') if r['subject']=='gpt62-astra')
        self.assertEqual(cond['matched'],'110')
        self.assertAlmostEqual(float(cond['delta_right_minus_left']),2/110)
        self.assertEqual({r['matched'] for r in load('models')},{'110','112'})

    def test_pending_exclusion_and_stale_ratings(self):
        rows=list(self.synthetic_rows())
        scores,sheet=score(self.items,rows)
        self.assertEqual(sum(r['status']=='pending' for r in scores),68)
        reports=summarize(self.items,scores)
        self.assertTrue(all(p['complete']==0 for p in reports[1] if p['category']=='D'))
        sheet[0]['rating_id']='stale'
        with self.assertRaisesRegex(ValueError,'stale'):
            score(self.items,rows,sheet)
        for h,m,a,expected in [('1','','',''),('0','1','',''),('0','0','','0'),('1','0','0','0')]:
            self.assertEqual(final_grade(dict(human=h,llm=m,adjudicated=a)),expected)
        with self.assertRaises(ValueError):
            final_grade(dict(human='2',llm='0',adjudicated=''))

    def test_missing_is_distinct_from_failure_and_wrong(self):
        row=next(self.synthetic_rows())
        scores,_=score(self.items,[row])
        cat=next(r for r in summarize(self.items,scores)[0] if r['category']=='ALL')
        self.assertEqual((cat['unattempted'],cat['scored'],cat['failed']),(110,2,0))
        with self.assertRaisesRegex(ValueError,'bank/form'):
            score(reversed_form(self.items),[row])


if __name__=='__main__':
    unittest.main()
