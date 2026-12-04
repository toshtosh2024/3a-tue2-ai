"""Score choice responses and export or import independent rubric judgments."""
import argparse
import unicodedata
from pathlib import Path

from tom_data import BANK, ROOT, digest, load_bank, read_csv, read_jsonl, require, write_csv

META = ['subject','model','family','generation','tier','condition','effort']
SCORED = META + ['run_id','bank_hash','item_id','category','pair_id','variant','qid','role','type','status','score']
RATINGS = ['rating_id','item_id','qid','story','question','response','required','typical_errors',
           'human','llm','adjudicated']


def final_grade(row):
    h,m,a = [row[k].strip() for k in ('human','llm','adjudicated')]
    require(all(g in ('','0','1') for g in (h,m,a)), 'grades must be blank, 0 or 1')
    if a:
        require(h and m and h!=m,'adjudicate only a disagreement between two ratings')
        return a
    return h if h==m else ''


def score(items, raw, grades=None):
    lookup = {i['id']:i for i in items}
    bank_hash = digest(items)
    latest = {}
    for row in raw:
        require(row['bank_hash']==bank_hash, 'item bank/form does not match raw data')
        key = (row['subject'],row['condition'],row['item_id'])
        old = latest.get(key)
        require(old is None or row['run_id']==old['run_id'], 'mixed prompt/settings: score each experiment separately')
        if old is None or (row['status']=='ok',row['attempt']) > (old['status']=='ok',old['attempt']):
            latest[key] = row
    require(latest,'no attempts in raw data')
    scored, sheet = [], []
    supplied = {}
    for g in grades or []:
        require(g['rating_id'] not in supplied,'duplicate rating ID')
        supplied[g['rating_id']] = g
    for key,r in sorted(latest.items()):
        i = lookup[r['item_id']]
        for q in i['questions']:
            value = ''
            status = r['status']
            if status=='ok':
                response = r['answers'][q['qid']]
                if q['type']=='choice':
                    label = unicodedata.normalize('NFKC',response.strip()).upper()
                    value = int(label==q['answer'])
                    status = 'scored' if label in q['choices'] else 'invalid_choice'
                else:
                    rid = digest([r['run_id'],q['qid'],response])
                    g = supplied.pop(rid, dict(human='',llm='',adjudicated=''))
                    value = final_grade(g)
                    status = 'scored' if value!='' else 'pending'
                    sheet.append(dict(rating_id=rid,item_id=i['id'],qid=q['qid'],story=i['story'],
                                      question=q['text'],response=response,required=' ／ '.join(q['rubric']['required']),
                                      typical_errors=' ／ '.join(q['rubric']['typical_errors']),
                                      **{k:g[k] for k in ('human','llm','adjudicated')}))
            scored.append(dict(**{k:r[k] for k in META+['run_id','bank_hash']},item_id=i['id'],category=i['category'],
                               pair_id=i['pair_id'] or '',variant=i['variant'],qid=q['qid'],role=q['role'],
                               type=q['type'],status=status,score=value))
    require(not supplied,'unknown or stale rating IDs: check raw data, item form and responses')
    return scored,sheet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items',type=Path,default=BANK)
    p.add_argument('--raw',type=Path,default=ROOT/'results/raw.jsonl')
    p.add_argument('--grades',type=Path,help='completed copy of the review sheet')
    p.add_argument('--out',type=Path,default=ROOT/'results/scored')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    review=a.out/'review.csv'
    if review.exists() and any(any(row[k].strip() for k in ('human','llm','adjudicated')) for row in read_csv(review)):
        p.error('review.csv contains judgments: choose a new --out to preserve them')
    rows,sheet=score(load_bank(a.items),read_jsonl(a.raw),read_csv(a.grades) if a.grades else None)
    write_csv(review,sheet,RATINGS)
    write_csv(a.out/'scores.csv',rows,SCORED)
    print(f'{len(rows)} question records, {len(sheet)} review rows')


if __name__=='__main__':
    main()
