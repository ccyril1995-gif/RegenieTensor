"""Compare saved phase 4 runs by allele, marker and sample ID."""
import json
from pathlib import Path
import sys
import numpy as np
CASES={'qt':['Q1','Q2'],**{k:['B1','B2'] for k in ['score','spa','firth']}}


def errors(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    if not ok.any():
        return dict(count=0)
    a,b=a[ok],b[ok]
    return dict(count=len(a),max_abs=float(np.max(abs(a-b))),mean_abs=float(np.mean(abs(a-b))),
                corr=float(np.corrcoef(a,b)[0,1]) if len(a)>1 else None)


def compare(root,mode):
    """Align tests by marker and LOCO by sample ID before computing deviations from REGENIE."""
    gpu='gpu'+mode
    ref='ref'+mode
    with np.load(root/(gpu+'.npz')) as z:
        vals=dict(z)
    assert vals['backend'].item()=='native'
    ids=vals['variant']
    assert len(ids)==len(set(ids))==100000 and len(vals['iid'])==100000
    assert list(vals['traits'])==CASES[mode]
    kind='qt' if mode=='qt' else 'bt'
    fit=(root/('fit'+kind+'.log')).read_text()
    h2=[float(row.split()[0]) for row in fit.splitlines() if '<- min value' in row]
    ref_times=json.loads((root/(ref+'.json')).read_text())
    gpu_times=json.loads((root/(gpu+'.json')).read_text())
    report=dict(original=ref_times,gpu=gpu_times,ref_seconds=sum(ref_times['times']),
                gpu_seconds=sum(gpu_times['times']),speedup=sum(ref_times['times'])/sum(gpu_times['times']))
    print(mode,report['ref_seconds'],report['gpu_seconds'],report['speedup'],flush=True)
    for i,trait in enumerate(CASES[mode]):
        path=root/(ref+'_'+trait+'.regenie')
        with path.open() as f:
            header=f.readline().split()
            table={}
            for row in f:
                r=dict(zip(header,row.split()))
                assert r['ID'] not in table
                table[r['ID']]=r
        assert set(table)==set(ids)
        records=[table[k] for k in ids]
        for j,r in enumerate(records):
            assert (r['CHROM'],int(r['GENPOS']),r['ALLELE0'],r['ALLELE1'])==(
                vals['chrom'][j],vals['position'][j],vals['allele0'][j],vals['allele1'][j])
            assert int(r['N'])==len(vals['iid']) and r['TEST']=='ADD'
        with (root/f'fit{kind}_{i+1}.loco').open() as f:
            keys=f.readline().split()[1:]
            lookup={k:j for j,k in enumerate(keys)}
            assert len(keys)==len(lookup)==len(vals['iid'])
            indices=[lookup[a+'_'+b] for a,b in zip(vals['fid'],vals['iid'])]
            forecasts={}
            for line in f:
                label,data=line.split(maxsplit=1)
                if label in vals['loco_chrom']:
                    forecasts[label]=np.fromstring(data,sep=' ')[indices]
        offsets=np.stack([forecasts[k] for k in vals['loco_chrom']])
        methods=vals['test'][i]
        selected=(methods=='spa')|(methods=='firth')
        result=dict(loco=errors(offsets,vals['loco'][i]),penalty=[h2[i],float(vals['penalty'][i])],
                    failed=int(np.isin(methods,['failed','invalid']).sum()),corrected=int(selected.sum()))
        for col,key in [('BETA','beta'),('SE','se'),('LOG10P','neg_log10_p')]:
            a=np.array([float(r[col]) if r[col]!='NA' else np.nan for r in records])
            b=vals[key][i]
            result[key]=errors(a,b)
            if selected.any():
                result[key+'_corrected']=errors(a[selected],b[selected])
            if col=='LOG10P':
                result['lead']=[str(ids[np.nanargmax(v)]) for v in (a,b)]
                result['ref_missing']=int((~np.isfinite(a)).sum())
                result['genomewide_disagreements']=int(np.sum((a>=-np.log10(5e-8))!=(b>=-np.log10(5e-8))))
                if mode in ('firth','spa'):
                    score=(root/f'refscore_{trait}.regenie').read_text().splitlines()
                    column=score[0].split().index('LOG10P')
                    cutoff=-np.log10(float(ref_times['commands'][1][-3]))
                    targets={r.split()[2] for r in score[1:] if r.split()[column]!='NA' and float(r.split()[column])>cutoff}
                    result['ref_targets']=len(targets)
                    result['target_disagreements']=len(set(ids[selected])^targets)
        report[trait]=result
        print(root.name,mode,trait,result['penalty'],result['lead'],result['corrected'],result['failed'],
              'max errors',*[f"{result[k]['max_abs']:.5g}" for k in ['loco','beta','se','neg_log10_p']],flush=True)
    return report


if __name__=='__main__':
    for root in map(Path,sys.argv[1:]):
        report={mode:compare(root,mode) for mode in CASES}
        (root/'phase4.json').write_text(json.dumps(report,indent=2))
