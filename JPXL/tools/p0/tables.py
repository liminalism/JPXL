"""Produce the durable P0 tables. Raw inputs, detailed traces and logs stay private."""
import csv
import json
import re
from pathlib import Path

import numpy as np

from run import check, rows, sha, PANEL
from summarize import read

def load(name):
    return json.loads(Path(name+'.json').read_text())

def table(name,items):
    with Path('p0-'+name+'.csv').open('w',newline='') as f:
        fields=dict.fromkeys(field for row in items for field in row)
        writer=csv.DictWriter(f,fieldnames=list(fields),lineterminator='\n')
        writer.writeheader()
        for row in items:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})

def curves():
    result=[]
    for key,data in load('lossy-results').items():
        if '-vs-' not in key:
            continue
        for group,values in data.items():
            if not isinstance(values,dict) or not values:
                continue
            result.append(dict(comparison=key,group=group,n=values['n'],
                               eligible_families=data['eligible'] if group=='all' else None,
                               wins=values['wins'],median_bd_pct=values['median'],
                               low95=values['ci'][0],high95=values['ci'][1],mean_bd_pct=values['mean'],
                               p95=values['p95'],worst=values['worst'][0],worst_bd_pct=values['worst'][1]))
    table('lossy',result)
    result=[]
    extra=load('class-supplement')['results']
    for key,data in load('lossless-results').items():
        for group,values in {**data,**extra[key]}.items():
            result.append(dict(jpxl_vs_cjxl_efforts=key,group=group,n=values['n'],
                               byte_ratio=values['ratio'],low95=values.get('ci',[None,None])[0],
                               high95=values.get('ci',[None,None])[1],p95=values.get('p95'),
                               worst=(values.get('worst') or [None])[0],
                               worst_ratio=(values.get('worst') or [None,None])[1]))
    table('lossless',result)

def pairs():
    result=[]
    for panel,name,v in [(panel,n,r) for panel in ('timing-results','extended-results')
                         for n,r in load(panel).items()]:
        row=dict(panel=panel,image=name,key=v['key'])
        if 'error' in v:
            row['error']=v['error']
        else:
            row.update(ref=v['ref'],pairs=v['pairs'],matched=v['match'],precise=v['precise'],
                       wall_ratio=v['ci'][1],low95=v['ci'][0],high95=v['ci'][2])
            for enc,k in (('jp',v['key']),('cj',v['ref'])):
                for attr,value in v[k].items():
                    if attr=='control':
                        row[enc+'_1t_ms']=value.get('median_ms')
                    else:
                        row[enc+'_'+attr]=value
        result.append(row)
    table('paired',result)

def phase_table():
    # Keep the command and its stage totals together. Never subtract a separate
    # bench run from the wall time of another invocation.
    result=[]
    native={r['stream']:r for r in read('native.jsonl')}
    for record in read('trace.jsonl'):
        row=dict(image=record['image'],key=record['key'],stream=record.get('stream'),
                 trace_wall_ms=record['ns']/1e6)
        if 'trace' in record:
            trace=json.loads(record['trace'])
            for name in ('pixel_probes','exact_prices','structural_builds','status'):
                row[name]=trace[name]
            row.update(trace['work'])
            row.update({k+'_ms':v for k,v in trace['wall_by_phase'].items()})
            row['routing_observed']='routed_candidates' in trace
        elif record['key'].startswith('b-'):
            row.update(dict(re.findall(r'(\w+)=(\S+)',record['log'].split('controller:')[-1].split('trace:')[0])))
        if 'stages' in record:
            for line in record['stages']['log'].splitlines():
                prefix,_,body=line.partition('=')
                fields=dict(re.findall(r'(\w+)=(\S+)',body))
                if prefix=='mode':
                    row['bench_wall_ms']=fields['wall_ms_median']
                elif prefix in ('rate_plan_fast','rate_plan_full'):
                    for name in ('plans','plan_ms','entropy_ms','entropy_trainings','cover_ms','quantize_ms'):
                        row[prefix+'_'+name]=fields.get(name)
                elif prefix=='rate_diag':
                    row['structural_builds']=fields.get('structural_builds')
                elif prefix=='diag' and record['key'].startswith('m-'):
                    row.update(fields)
        if 'unassigned' in record and record['stream'] in native:
            more=native[record['stream']]
            assert more['image']==record['image'] and more['key']==record['key']
            row.update(dict(re.findall(r'(\w+)=(\S+)',more['diag'])))
            row['unassigned']='Separate byte-identical native counter replay. Process overhead unassigned.'
        else:
            row['unassigned']=record.get('unassigned','Uninstrumented stages and process overhead')
        result.append(row)
    table('phases',result)


def main():
    check()
    curves()
    pairs()
    phase_table()
    diag=load('diagnostics')
    table('balanced',diag['balanced'])
    by_name={r['name']:r for r in rows()}
    reasons=[]
    image_rates=[]
    diag_matches=[]
    for key,images in load('lossy-images').items():
        for name,item in images.items():
            if item['bd'] is None:
                reasons.append(dict(comparison=key,image=name,reason=item['span_or_exclusion']))
            if key.endswith('-vs-7') and item['bd'] is not None:
                low,high=item['span_or_exclusion']
                image_rates.append(dict(image=name,comparison=key,bd_pct=item['bd'],
                                        min_shared_score=low,max_shared_score=high))
        same_time=[i['equal_time_diagnostic'] for i in images.values() if i['equal_time_diagnostic']]
        if same_time:
            d,r=np.median(same_time,axis=0)
            diag_matches.append(dict(comparison=key,n=len(same_time),median_score_delta=d,median_byte_ratio=r))
    if reasons:
        table('exclusions',reasons)
    table('per-image',image_rates)
    if diag_matches:
        table('time-screen',diag_matches)
    table('fixtures',[dict(image=r['name'],family=r['family'],group=r['class'],split=r['split'],
                           width=r['width'],height=r['height'],depth=r['bits_per_sample'],
                           channels=r['channels'],tracks='+'.join(r['tracks']),sha256=r['sha256'])
                      for r in by_name.values()])
    files=['p0.json','lossless.jsonl','lossy.jsonl','times.jsonl','extended.jsonl','trace.jsonl',
           'lossless.host','lossy.host','trace.host','supplement.jsonl','supplement.host',
           'old_a.jsonl','old_v2.jsonl','memory.jsonl','memory.host','native.jsonl']
    for name in files:
        print(sha(name),name)

if __name__=='__main__':
    main()
