"""Compare valid first-call amounts; optionally inspect rejected first XML offline."""
import argparse,json,re
from pathlib import Path
from diagnose_tool_retest import amounts,KEYS
from tool_compare import parse

def evaluate(case,row,extract_rejected=False):
    name=row.get('tool_name');args=row.get('arguments')
    if extract_rejected and not args:
        match=re.search(r'<tool_call>.*?</tool_call>',row['raw'],re.S)
        if match:
            try: name,args=parse(match.group())
            except ValueError:pass
    if name!='calculate_cash_gap' or args is None:
        return {'kind':'other_or_rejected','protocol_error':row.get('protocol_error'),'no_tool_call':row.get('no_tool_call',False)}
    target=dict(zip(KEYS,amounts(case)))
    fields={k:args[k]==target[k] for k in KEYS}
    positive={k:fields[k] for k in KEYS if target[k]>0}
    return {'kind':'cash_call','amount_fields':fields,'correct_count':sum(fields.values()),
            'positive_correct_count':sum(positive.values()),'positive_field_count':len(positive)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True);a=p.parse_args()
    baseline=json.loads(a.baseline.read_text(encoding='utf-8')); exp=json.loads(a.experiment.read_text(encoding='utf-8'))
    cases={c['case_id']:c for c in baseline['cases']};report={}
    for cid,c in cases.items():
        old=baseline['results'][cid]['specialist']['trace'][0];new=exp['results'][cid]
        report[cid]={'baseline_formal':evaluate(c,old),'experiment_formal':evaluate(c,new),
                     'experiment_isolated_first_xml_diagnostic':evaluate(c,new,True)}
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
