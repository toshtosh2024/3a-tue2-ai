"""Shared data validation and serialization for the offline ToM benchmark."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BANK = ROOT / 'items/items.jsonl'
CONFIG = ROOT / 'subjects.json'


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as e:
                raise ValueError(f'{path}:{n}: invalid JSON') from e


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def nonempty(s):
    return isinstance(s, str) and bool(s.strip())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_bank(path=BANK):
    items = list(read_jsonl(path))
    seen = set()
    pairs = defaultdict(list)
    for i in items:
        ident = i['id']
        require(all(nonempty(i[k]) for k in ('id','story','variant','notes')), f'{ident}: text')
        require(ident not in seen and i['category'] in list('ABCDEF'), f'{ident}: ID/category')
        seen.add(ident)
        if i['pair_id'] is not None:
            require(nonempty(i['pair_id']), f'{ident}: pair_id')
            pairs[i['pair_id']].append(i)
        qs = i['questions']
        require(isinstance(qs,list) and qs and len({q['qid'] for q in qs}) == len(qs), f'{ident}: questions')
        for q in qs:
            require(all(nonempty(q[k]) for k in ('qid','text','role')), f'{ident}: question fields')
            if q['type'] == 'choice':
                opts = q['choices']
                require(isinstance(opts,dict) and 2 <= len(opts) <= 26 and
                        list(opts) == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(opts)]) and
                        all(nonempty(v) for v in opts.values()) and len(set(opts.values())) == len(opts)
                        and q['answer'] in opts, f'{ident}: choices/answer')
            else:
                require(q['type'] == 'free', f'{ident}: question type')
                for k in ('required','typical_errors'):
                    v = q['rubric'][k]
                    require(isinstance(v,list) and v and all(nonempty(t) for t in v), f'{ident}: rubric')
        if i['category'] == 'A':
            require(i['pair_id'] and [q['role'] for q in qs] == ['reality','belief']
                    and all(q['type']=='choice' for q in qs), f'{ident}: A questions')
        if i['category'] == 'D':
            require([q['type'] for q in qs] == ['choice','free'], f'{ident}: D questions')
        if i['category'] == 'E':
            require([q['role'] for q in qs] == ['detection','speaker','explanation','speaker_knowledge'],
                    f'{ident}: faux pas questions')
    require(Counter(i['category'] for i in items) == dict(A=20,B=6,C=6,D=6,E=9,F=4), 'category totals')
    for name, pair in pairs.items():
        require(len(pair) == 2 and len({i['category'] for i in pair}) == 1, f'{name}: incomplete pair')
        if pair[0]['category'] == 'A':
            left,right = pair
            require({i['variant'] for i in pair} == {'true','false'}, f'{name}: variants')
            for q,r in zip(left['questions'],right['questions']):
                require(q['text']==r['text'] and q['choices']==r['choices'] and
                        (q['answer']==r['answer']) == (q['role']=='reality'), f'{name}: minimal pair answers')
    return items
