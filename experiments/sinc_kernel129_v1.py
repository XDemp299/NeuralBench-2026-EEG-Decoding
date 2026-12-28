#!/usr/bin/env python3
"""Test a 129-sample Sinc filter against the existing 65-sample branch.

Only kernel support changes: same 9795 learned parameters, original training
groups, paired seeds, batches, Adam .001 and fixed epoch50. No head constraint
on the new branch, matching the original unconstrained kernel65 comparator.
The current constrained kernel33 branch remains fixed for ensemble comparison.
No augmentation, new data, test scoring, packaging or upload.
"""
import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch

NAME='sinc-kernel129-v1'
SEEDS=(33,34,35,36,37)
HELPER_SHA='6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
PROTOCOL=dict(
    version=NAME,splits=[1,2,3],seeds=list(SEEDS),epochs=50,batch_size=64,
    change='Sinc time_filter_len 65 -> 129; same padding',
    model='stock SincShallowNet',trainable_parameters=9795,
    optimizer='Adam',learning_rate=.001,weight_decay=0.,loss='CrossEntropyLoss',gradient_clip=1.,
    head_constraint=None,bn_momentum=.99,augmentation=False,
    initialization='identical learned parameters and RNG as paired kernel65; kernel buffers differ',
    batch_order='identical paired seed',selection='fixed final epoch50',early_stopping=False,
    data='original six-person training groups only',external_data=False,test_scoring=False,
    inference='unchanged full 41x480 window, batch1, stateless, all channels',
    candidates=dict(replace_long10='50% current headnorm33_5 + 50% kernel129_5',
                    add_kernel129_15='equal thirds current headnorm33_5, original kernel65_5, kernel129_5'),
    primary_candidate='replace_long10',weight_search=False,
    gate=dict(min_gain_pp=.5,min_improved_splits=2,min_worst_split_gain_pp=-2.,paired_gain_positive=True),
    limitations='Repeated development participants; 15 seed pairs are not independent cohorts. '
                'The gate is a screening rule, not statistical significance or a sealed-score guarantee. '
                'The secondary addition increases ensemble members from 10 to 15.'
)


def require(ok,message):
    if not ok:raise RuntimeError(message)


def dependencies(root):
    path=root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_SHA,'Verified reference helper changed.')
    spec=importlib.util.spec_from_file_location('kernel129_verified_package',path)
    package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    builder,head,base=package.dependencies(root)
    _,_,_,trainer=head.dependencies(root)
    base.configure_torch()
    return package,builder,head,base,trainer


def references(root,output,package,builder,head,base):
    with contextlib.redirect_stdout(io.StringIO()):
        payload,records,_,selected,_=package.audit(root,output,builder,head,base)
    del payload
    for r in records.values():r['short']=r.pop('new')
    check=base.read_json(root/'sinc-headnorm-package-v1/package_check.json')
    require(check['status']=='SINC_HEADNORM_PACKAGE_CHECK_PASSED','Reference package has not passed.')
    require(abs(check['development_score']-selected['validation'])<1e-12,'Reference score changed.')
    require(base.digest_file(root/'submissions'/Path(check['zip']).name)==check['zip_sha256'],'Reference ZIP changed.')
    return records,selected['validation']


def variant_view(base,length):
    return SimpleNamespace(**dict(vars(base),MODEL=dict(base.MODEL,time_filter_len=length)))


def initialization_check(base,seed,expected_65=None,device='cuda'):
    base.seed_all(seed)
    old=base.SincShallowNet(**dict(base.MODEL,time_filter_len=65)).to(device)
    old_hash=base.state_hash(old)
    if expected_65 is not None:require(old_hash==expected_65,'Paired kernel65 initialization changed.')
    rng=torch.get_rng_state().clone()
    cuda_rng=[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    base.seed_all(seed)
    new=base.SincShallowNet(**dict(base.MODEL,time_filter_len=129)).to(device)
    require(torch.equal(rng,torch.get_rng_state()),'CPU RNG differs after model construction.')
    if cuda_rng:
        require(all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all())),'CUDA RNG differs.')
    op,np_=dict(old.named_parameters()),dict(new.named_parameters())
    require(op.keys()==np_.keys() and all(torch.equal(op[k],np_[k]) for k in op),'Learned initialization differs.')
    require(sum(v.numel() for v in new.parameters())==9795,'Parameter count changed.')
    require(new.sinc_filter_layer.kernel_size==129 and old.sinc_filter_layer.kernel_size==65,'Wrong filter support.')
    layers=[m for m in new.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    require(len(layers)==2 and all(m.momentum==.99 for m in layers),'Normalization settings changed.')
    result=dict(seed=seed,reference_initial_state=old_hash,candidate_initial_state=base.state_hash(new),
                identical_learned_parameters=True,identical_initial_rng=True,trainable_parameters=9795)
    del old,new;gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return result


def summarize(base,metric,output,records,current):
    rows,pairs,cells,single,branch_rows=[],[],[],[],[]
    totals={'current':[]};decisions=[]
    for name in PROTOCOL['candidates']:
        old_all,new_all,pair_deltas=[],[],[]
        for split in (1,2,3):
            r=records[split];short,long,new=r['short'],r['long'],r['new']
            oldp=(short.mean(0)+long.mean(0))*.5
            newp=(short.mean(0)+new.mean(0))*.5 if name=='replace_long10' else (short.mean(0)+long.mean(0)+new.mean(0))/3
            a=base.cells(metric,r['y'],oldp,r['groups']);b=base.cells(metric,r['y'],newp,r['groups'])
            old_all.extend(a.tolist());new_all.extend(b.tolist())
            rows.append(dict(candidate=name,split=split,cells=len(a),current=float(a.mean()),
                             validation=float(b.mean()),gain_pp=float(100*(b-a).mean())))
            for key,old,value in zip(np.unique(r['groups'],axis=0),a,b):
                cells.append(dict(candidate=name,split=split,subject=key[0],session=key[1],interface=key[2],
                                  current=float(old),validation=float(value),gain_pp=float(100*(value-old))))
            for seed,s,l,n in zip(SEEDS,short,long,new):
                before=base.cells(metric,r['y'],(s+l)*.5,r['groups'])
                after=base.cells(metric,r['y'],(s+n)*.5 if name=='replace_long10' else (s+l+n)/3,r['groups'])
                pair_deltas.extend((100*(after-before)).tolist())
                pairs.append(dict(candidate=name,split=split,seed=seed,current=float(before.mean()),
                                  validation=float(after.mean()),gain_pp=float(100*(after-before).mean())))
        require(abs(float(np.mean(old_all))-current)<1e-12,'Current ensemble no longer reproduces.')
        totals['current']=old_all;totals[name]=new_all
        subset=[v for v in rows if v['candidate']==name]
        score=float(np.mean(new_all));gain=100*(score-current)
        wins=sum(v['gain_pp']>0 for v in subset);worst=min(v['gain_pp'] for v in subset);paired=float(np.mean(pair_deltas))
        decisions.append(dict(candidate=name,validation=score,current=current,gain_pp=gain,improved_splits=wins,
            worst_split_gain_pp=worst,paired_cell_weighted_gain_pp=paired,
            positive_pairs=sum(v['gain_pp']>0 for v in pairs if v['candidate']==name),
            ensemble_members=10 if name=='replace_long10' else 15,
            passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0)))
    branch_totals={k:[] for k in ('kernel65_5','kernel129_5')}
    for split,r in records.items():
        for seed,a,b in zip(SEEDS,r['long'],r['new']):
            av=base.cells(metric,r['y'],a,r['groups']);bv=base.cells(metric,r['y'],b,r['groups'])
            single.append(dict(split=split,seed=seed,kernel65=float(av.mean()),kernel129=float(bv.mean()),
                               gain_pp=float(100*(bv-av).mean())))
        for name,key in [('kernel65_5','long'),('kernel129_5','new')]:
            v=base.cells(metric,r['y'],r[key].mean(0),r['groups'])
            branch_totals[name].extend(v.tolist())
            branch_rows.append(dict(branch=name,split=split,cells=len(v),validation=float(v.mean())))
    means={name:float(np.mean(v)) for name,v in totals.items()}
    eligible=[v for v in decisions if v['passes_gate']]
    decision=dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_CURRENT_HEADNORM',
                  preferred=max(eligible,key=lambda v:v['validation'])['candidate'] if eligible else 'current',
                  highest_observed=max(means,key=means.get),combination_scores=means,candidates=decisions,
                  standalone_branch_scores={k:float(np.mean(v)) for k,v in branch_totals.items()},
                  completed_new_runs=15,reused_reference_runs=30,uploaded=False,sealed_score=None,
                  limitations=PROTOCOL['limitations'])
    output.mkdir(parents=True,exist_ok=True)
    for filename,values in [('split_summary.csv',rows),('paired_runs.csv',pairs),('cell_scores.csv',cells),
                            ('single_model_pairs.csv',single),('standalone_branches.csv',branch_rows)]:
        pd.DataFrame(values).to_csv(output/filename,index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(decision,indent=2))
    return decision


def run(root):
    package,builder,head,base,trainer=dependencies(root)
    require(torch.cuda.is_available(),'Use the existing CUDA-enabled Ubuntu environment.')
    expected=base.read_json(root/'sinc-confirm-v1/environment.json')
    env=dict(torch=str(torch.__version__),numpy=np.__version__,braindecode=importlib.metadata.version('braindecode'),
             model_source_sha256=base.digest_file(Path(inspect.getfile(base.SincShallowNet))))
    for key,value in env.items():require(value==expected[key],f'Training environment changed: {key}')
    home=Path.home()/'neuroai-track2';work=home/NAME;output=root/NAME
    work.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    script_sha=base.digest_file(Path(__file__))
    base.lock_json(output/'protocol.json',PROTOCOL);base.lock_json(output/'environment.json',env)
    base.lock_json(output/'source_identity.json',dict(script_sha256=script_sha,helper_sha256=HELPER_SHA,
                   reference_sha256=base.digest_file(root/'sinc-headnorm-v1/decision.json')))
    if Path(__file__).resolve()!=(output/Path(__file__).name).resolve():shutil.copyfile(__file__,output/Path(__file__).name)
    records,current=references(root,output/'reference-audit',package,builder,head,base)
    metric=base.official_metrics(root);variant=variant_view(base,129)
    print(f'CURRENT REFERENCE: {current:.6%}. Train 15 kernel129 models; no upload.',flush=True)
    for split in (1,2,3):
        data,_,groups,_,data_digest=base.prepare_split(root,home/'sinc-screen-v1',output,split)
        r=records[split]
        for key in ('y','stream','subject'):np.testing.assert_array_equal(data[f'val_{key}'],r[key])
        np.testing.assert_array_equal(groups.astype(str),r['groups'])
        predictions=[]
        for index,seed in enumerate(SEEDS):
            tag=f'split{split}_seed{seed}';report=output/tag;old_folder=root/'sinc-targeted-tuning-v1/kernel65'/tag
            old_config=base.read_json(old_folder/'config.json');old_done=base.read_json(old_folder/'DONE.json')
            require(old_config['data_digest']==data_digest and old_config['model_kwargs']==dict(base.MODEL,time_filter_len=65),
                    'Paired reference data/model changed.')
            initial=initialization_check(base,seed,old_done['initial_state_sha256'])
            base.lock_json(report/'initialization.json',initial)
            config=dict(protocol=PROTOCOL,split=split,seed=seed,data_digest=data_digest,model_kwargs=variant.MODEL,
                        environment=env,script_sha256=script_sha,paired_reference_fingerprint=old_done['fingerprint'])
            base.lock_json(report/'config.json',config)
            done=head.fit_seed(variant,trainer,data['train_x'],data['train_y'].astype(np.int64),seed,work/tag,report,
                               base.digest_json(config),expected_initial=initial['candidate_initial_state'],limit=None)
            require(done['optimizer_steps']==old_done['optimizer_steps'] and done['training_windows']==old_done['training_windows'],
                    'Paired training exposure differs.')
            require(done['initial_state_sha256']==initial['candidate_initial_state'],'Saved initial state differs.')
            prediction_file=report/'validation_predictions.npz';score_file=report/'score.json'
            if score_file.exists():
                score=base.read_json(score_file)
                require(score['weights_sha256']==done['weights_sha256'] and
                        base.digest_file(prediction_file)==score['predictions_sha256'],'Cached prediction provenance changed.')
                p=base.load_npz(prediction_file)
                for key,value in [('target',r['y']),('groups',r['groups']),('stream',r['stream']),('subject',r['subject'])]:
                    np.testing.assert_array_equal(p[key],value)
                probability=p['probability']
            else:
                saved=torch.load(report/'epoch_050.pt',map_location='cpu',weights_only=True)
                require(saved['epoch']==50 and saved['head_limit'] is None and saved['model_kwargs']==variant.MODEL,'Wrong checkpoint recipe.')
                model=base.SincShallowNet(**variant.MODEL).to('cuda').eval();model.load_state_dict(saved['model'],strict=True)
                before=base.state_hash(model);probability=base.predict(model,data['val_x'],'cuda',1)
                require(base.state_hash(model)==before,'Validation changed model state.')
                base.save_npz(prediction_file,probability=probability,target=r['y'],groups=r['groups'],stream=r['stream'],subject=r['subject'])
                base.write_json(score_file,dict(validation=float(base.cells(metric,r['y'],probability,r['groups']).mean()),
                    predictions_sha256=base.digest_file(prediction_file),weights_sha256=done['weights_sha256'],epoch=50,
                    model_state_unchanged=True,time_filter_len=129))
                del model,saved;gc.collect();torch.cuda.empty_cache()
            predictions.append(probability)
            old=float(base.cells(metric,r['y'],r['long'][index],r['groups']).mean())
            value=float(base.cells(metric,r['y'],probability,r['groups']).mean())
            print(f'KERNEL129 {tag}: paired kernel65 {old:.3%} -> kernel129 {value:.3%}',flush=True)
        r['new']=np.stack(predictions)
        del data;gc.collect()
    summarize(base,metric,output,records,current)
    print('\nALL 15 SINC KERNEL129 RUNS COMPLETE')
    print(f'REPORTS: {output}')
    print('No upload. Existing experiments, data and submission packages were preserved.')


def self_test(root):
    package,builder,head,base,trainer=dependencies(root)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    check=initialization_check(base,33,device=device)
    x=np.random.default_rng(129).normal(0,10,(67,41,480)).astype(np.float32);y=(np.arange(67)%3).astype(np.int64)
    control=variant_view(base,65);candidate=variant_view(base,129)
    with tempfile.TemporaryDirectory() as temporary:
        p=Path(temporary)
        trainer.MODEL=control.MODEL;trainer.SincShallowNet=base.SincShallowNet
        old=trainer.fit_seed(x,y,33,p/'old',p/'old-report','self-test',epochs=2,device=device)
        null=head.fit_seed(control,trainer,x,y,33,p/'null',p/'null-report','self-test',limit=None,epochs=2,device=device)
        require(old['final_state_sha256']==null['final_state_sha256'],'Training loop does not reproduce kernel65 control.')
        full=head.fit_seed(candidate,trainer,x,y,33,p/'full',p/'full-report','self-test',limit=None,epochs=2,device=device,
                           expected_initial=check['candidate_initial_state'])
        head.fit_seed(candidate,trainer,x,y,33,p/'resume',p/'resume-report','self-test',limit=None,epochs=2,device=device,stop_after=1)
        resumed=head.fit_seed(candidate,trainer,x,y,33,p/'resume',p/'resume-report','self-test',limit=None,epochs=2,device=device)
        require(full['final_state_sha256']==resumed['final_state_sha256'],'Interrupted training differs from continuous training.')
        net=base.SincShallowNet(**candidate.MODEL).to(device).eval()
        net.load_state_dict(torch.load(p/'full/epoch_002.pt',map_location='cpu',weights_only=True)['model'],strict=True)
        state=base.state_hash(net);probability=base.predict(net,x[:3],device,1)
        require(probability.shape==(3,3) and np.isfinite(probability).all() and base.state_hash(net)==state,'Stream inference failed.')
        records,current=references(root,p/'reference',package,builder,head,base)
        for r in records.values():r['new']=r['long'].copy()
        with contextlib.redirect_stdout(io.StringIO()):
            decision=summarize(base,base.official_metrics(root),p/'summary',records,current)
        require(decision['combination_scores']['replace_long10']==current,'Null replacement changed current score.')
    print('SINC KERNEL129 SELF-TEST PASSED: same trainable initialization/parameter count, kernel65 training equivalence, exact resume, batch1 inference, official score.')
    print('Synthetic training inputs only; not a new competition score.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test(args.root)
    else:run(args.root)


if __name__=='__main__':main()
