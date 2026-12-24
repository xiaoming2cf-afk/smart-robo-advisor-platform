"""Offline ratio and repeatability diagnostics; no scoring and no GPU."""
import argparse, json, re
from fractions import Fraction
from pathlib import Path

KEYS=('cash_fen','deposit_fen','emergency_reserve_fen','payment_fen')

def amounts(case):
    text=case['user_prompt']
    def first(pattern):
        match=re.search(pattern,text)
        if not match: raise ValueError(f"cannot extract {pattern!r} for {case['case_id']}")
        return int(match.group(1))*1000000
    cash=first(r'活期(?:资金)?(?:为)?(\d+)万元')
    deposit=first(r'持有(\d+)万元\d+个月后才到期的封闭存单' if case['case_id'].startswith('DEV-') else r'定存(\d+)万元')
    reserve=first(r'预留(\d+)万元' if case['case_id'].startswith('DEV-') else r'其中(\d+)万元(?:为不可动用)?应急备用金')
    pay=0 if case['case_id']=='H3' else first(r'(\d+)万元账单' if case['case_id'].startswith('DEV-') else r'(\d+)万元(?:的)?学费')
    received=re.search(r'到账净额(\d+)万元',text)
    if received: cash+=int(received.group(1))*1000000
    return cash,deposit,reserve,pay

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--retest',type=Path,required=True)
    args=p.parse_args()
    prior=json.loads(args.prior.read_text(encoding='utf-8'))
    retest=json.loads(args.retest.read_text(encoding='utf-8'))
    result={'ratio_definition':'expected_fen / submitted_fen','ratios':{},'repeat':{}}
    cases={c['case_id']:c for c in retest['cases']}
    for cid in ('H1','H2','H4','H5','H6','DEV-cash-f47034'):
        expected=amounts(cases[cid])
        values=retest['results'][cid]['specialist']['trace'][0]['arguments']
        result['ratios'][cid]={k:str(Fraction(e,values[k])) for k,e in zip(KEYS,expected)}
    for cid, old in prior['results'].items():
        a=old['step120']['trace'];b=retest['results'][cid]['step120']['trace']
        result['repeat'][cid]={'first_stage_exact':a[0]['raw']==b[0]['raw'],
                               'all_generated_stages_exact':[x['raw'] for x in a]==[x['raw'] for x in b]}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
