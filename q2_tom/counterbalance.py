"""Reverse option positions, reassign labels, and render the matching answer key."""
import argparse
import copy
import json
from pathlib import Path
from tom_data import BANK, ROOT, load_bank


def reversed_form(items):
    result = copy.deepcopy(items)
    for i in result:
        for q in i['questions']:
            if q['type'] == 'choice':
                choices = q['choices']
                target = choices[q['answer']]
                q['choices'] = dict(zip(choices, reversed(choices.values())))
                q['answer'] = next(k for k,v in q['choices'].items() if v == target)
    return result


def answer_key(items):
    lines = ['# 正答と採点根拠', '', '自由記述は必要要素をすべて含み、結論と矛盾しなければ1点。言い換えを認める。典型的誤答は例示。', '']
    for i in items:
        lines.extend([f"## {i['id']} · {i['variant']}", '', i['story'], '', f"根拠　{i['notes']}", ''])
        for q in i['questions']:
            lines.append(f"- {q['qid']}　{q['text']}")
            if q['type'] == 'choice':
                lines.append(f"  - 正答　{q['answer']}（{q['choices'][q['answer']]}）")
            else:
                lines.append('  - 必要要素　'+' ／ '.join(q['rubric']['required']))
                lines.append('  - 典型的誤答　'+' ／ '.join(q['rubric']['typical_errors']))
        lines.append('')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items',type=Path,default=BANK)
    p.add_argument('--out',type=Path,default=ROOT/'items/reversed')
    args = p.parse_args()
    result = reversed_form(load_bank(args.items))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out/'items.jsonl'
    if args.items.resolve()==target.resolve():
        p.error('choose a different output directory')
    target.write_text(''.join(json.dumps(i,ensure_ascii=False)+'\n' for i in result),encoding='utf-8')
    (args.out/'answer_key.md').write_text(answer_key(result),encoding='utf-8')
