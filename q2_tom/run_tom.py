"""Present one Japanese ToM story per fresh CLI invocation."""
import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from tom_data import BANK, CONFIG, ROOT, digest, load_bank, nonempty, require


def make_prompt(item, condition):
    lines = ['ツールを使わず、以下の物語だけから答えてください。', condition['instruction'], '', item['story'], '']
    shape = {}
    for q in item['questions']:
        lines.append(q['qid']+'　'+q['text'])
        if q['type'] == 'choice':
            lines.append('　'.join(k+'）'+v for k,v in q['choices'].items()))
            shape[q['qid']] = '選んだ半角英字1文字'
        else:
            shape[q['qid']] = '日本語の短い説明'
    lines += ['', '最後に次のJSON形式で全問に回答してください。', json.dumps({'answers':shape},ensure_ascii=False)]
    return '\n'.join(lines)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def extract_answers(raw, qids):
    # Decode the last answer envelope, allowing prose and Markdown around it.
    starts = list(re.finditer(r'\{\s*"answers"\s*:', raw))
    if not starts:
        raise ValueError('answer object missing')
    obj, _ = json.JSONDecoder(object_pairs_hook=unique_keys).raw_decode(raw, starts[-1].start())
    answers = obj.get('answers')
    if not isinstance(answers,dict) or set(answers)!=set(qids) or not all(nonempty(a) for a in answers.values()):
        raise ValueError('answers must contain one nonempty string per expected qid')
    return {k:v.strip() for k,v in answers.items()}


def command(job, work, output):
    if job['cli'] == 'codex':
        return ['codex','exec','--skip-git-repo-check','--ephemeral','-s','read-only','-C',str(work),
                '-m',job['model'],'-c',f'model_reasoning_effort="{job["effort"]}"','-o',str(output),job['prompt']]
    if job['cli'] == 'agy':
        return ['agy','--model',job['model'],'--mode','plan','-p',job['prompt']]
    raise ValueError('unknown CLI '+job['cli'])


def plan(items, config, subjects=None, conditions=None):
    bank_hash = digest(items)
    ids = [s['id'] for s in config['subjects']]
    require(len(set(ids))==len(ids), 'duplicate subject id')
    require(set(subjects or [])<=set(ids), 'unknown subject')
    require(set(conditions or [])<=set(config['conditions']), 'unknown condition')
    for s in config['subjects']:
        if subjects and s['id'] not in subjects:
            continue
        for c in s['conditions']:
            if conditions and c not in conditions:
                continue
            setting = config['conditions'][c]
            for i in items:
                job = {k:s[k] for k in ('model','family','generation','tier','cli')}
                job.update(subject=s['id'], condition=c, effort=setting['effort'], item_id=i['id'],
                           bank_hash=bank_hash, prompt=make_prompt(i,setting), qids=[q['qid'] for q in i['questions']])
                job['run_id'] = digest(job)
                yield job


def execute(job, parent, timeout, attempt):
    start = time.monotonic()
    row = dict(job, attempt=attempt, datetime=datetime.now(timezone.utc).isoformat(),
               raw='', stderr='', stdout='', answers=None, returncode=None, error=None)
    with tempfile.TemporaryDirectory(dir=parent, prefix='.tom-') as tmp:
        directory = Path(tmp)
        work = directory/'work'
        work.mkdir()
        output = directory/'response.txt'
        try:
            proc = subprocess.Popen(command(job,work,output), cwd=work, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                stdout,stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # The process group exited at the timeout boundary.
                stdout,stderr = proc.communicate()
                row.update(error='CLI timeout',status='timeout')
            row.update(stdout=stdout.decode(errors='replace'), stderr=stderr.decode(errors='replace'),
                       returncode=proc.returncode)
            if job['cli']=='codex' and output.is_file():
                row['raw'] = output.read_text(encoding='utf-8',errors='replace')
            else:
                row['raw'] = row['stdout']
            if row['error'] is None:
                if proc.returncode != 0 or (job['cli']=='codex' and not output.is_file()):
                    row.update(status='cli_error',error='CLI failed or response file missing')
                else:
                    try:
                        answers = extract_answers(row['raw'],job['qids'])
                        row.update(status='ok',answers=answers)
                    except ValueError as e:
                        row.update(status='parse_error',error=str(e))
        except OSError as e:
            row.update(status='cli_error',error=str(e))
    row['seconds'] = round(time.monotonic()-start,4)
    return row


def history(stream, bank_hash):
    """Recover only an interrupted final write. Reject corruption in earlier lines."""
    done, attempts = set(), {}
    stream.seek(0)
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if line.endswith(b'\n'):
                raise ValueError(f'corrupt raw.jsonl record at byte {offset}')
            stream.seek(offset)
            stream.truncate()
            print('removed incomplete final record',file=sys.stderr)
            break
        require(row['bank_hash']==bank_hash,'different item bank/form: use a separate results file')
        key = row['run_id']
        attempts[key] = max(attempts.get(key,0),row['attempt'])
        if row['status']=='ok':
            done.add(key)
        if not line.endswith(b'\n'):
            stream.write(b'\n')
    return done,attempts


def run(args):
    items = load_bank(args.items)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    jobs = list(plan(items,config,args.subject,args.condition))
    require(jobs,'no compatible subject and condition')
    require(args.workers>0 and args.timeout>0 and args.retries>=0 and
            (args.limit is None or args.limit>0), 'invalid limit, workers, timeout or retries')
    if args.dry_run:
        for job in jobs[:args.limit]:
            print('cwd=<empty-workdir> '+shlex.join(command(job,'<empty-workdir>','<response-file>')))
        return 0
    path = args.results.resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        done,attempts = history(stream,jobs[0]['bank_hash'])
        jobs = [j for j in jobs if j['run_id'] not in done][:args.limit]
        failed = 0
        with ThreadPoolExecutor(args.workers) as pool:
            for _ in range(args.retries+1):
                if not jobs:
                    break
                futures = {pool.submit(execute,j,path.parent,args.timeout,attempts.get(j['run_id'],0)+1):j for j in jobs}
                jobs = []
                for fut in as_completed(futures):
                    row = fut.result()
                    stream.write((json.dumps(row,ensure_ascii=False)+'\n').encode())
                    stream.flush()
                    os.fsync(stream.fileno())
                    attempts[row['run_id']] = row['attempt']
                    if row['status']!='ok':
                        jobs.append(futures[fut])
                    print(row['subject'], row['condition'], row['item_id'], row['status'], flush=True)
            failed = len(jobs)
    return int(bool(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--items',type=Path,default=BANK)
    p.add_argument('--results',type=Path,default=ROOT/'results/raw.jsonl')
    p.add_argument('--subject',action='append',help='subject id, repeatable')
    p.add_argument('--condition',action='append',help='condition id, repeatable')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--timeout',type=float,default=180)
    p.add_argument('--retries',type=int,default=1,help='extra attempts in this invocation')
    p.add_argument('--limit',type=int,help='maximum number of pending presentations')
    p.add_argument('--dry-run',action='store_true')
    args = p.parse_args()
    try:
        return run(args)
    except (ValueError, KeyError, OSError) as e:
        p.exit(2,f'{p.prog}: {e}\n')


if __name__ == '__main__':
    sys.exit(main())
