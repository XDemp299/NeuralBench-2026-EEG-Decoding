#!/usr/bin/env python3
"""Re-estimate Sinc BatchNorm buffers from training windows only.

No gradient updates. Compare unchanged, short-only, long-only and both-branch
recalibration at fixed ensemble size ten, equal weights and existing splits.
Validation windows are used only for scoring after calibration is complete.
"""
import argparse
import contextlib
import copy
import gc
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch

NAME = 'sinc-bn-recalibrate-v1'
HELPER_SHA = '6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
SEEDS = (33,34,35,36,37)
COMBINATIONS = dict(current=('short','long'), short_bn=('cal_short','long'),
                    long_bn=('short','cal_long'), both_bn=('cal_short','cal_long'))
LAYERS = ('depthwiseconv.0','temporal_aggregation.0')
PROTOCOL = dict(version=NAME,seeds=list(SEEDS),splits=[1,2,3],batch_size=64,
                source_models='verified headnorm33 + original kernel65, fixed epoch50',
                change='training-data mean and unbiased variance of each BN input, in forward layer order',
                method='two sequential passes per model, eval mode, float32 batch moments merged in float64',
                modified_buffers=['running_mean','running_var','num_batches_tracked'],
                trainable_weights_unchanged=True,dropout_disabled=True,gradient_updates=0,
                calibration_labels_used=False,calibration_data='original six-person training group only',
                validation_used_for_calibration=False,test_scoring=False,external_data=False,
                ensemble_members=10,aggregation='five-seed means, fixed 50:50',weight_search=False,
                candidates=['short_bn','long_bn','both_bn'],calibrated_models=30,paired_comparisons_per_candidate=15,
                gate=dict(min_gain_pp=.5,min_improved_splits=2,min_worst_split_gain_pp=-2.,paired_gain_positive=True),
                limitations='Repeated development participants; related seed pairs are not independent cohorts. '
                            'A screening gate is not a significance test or a sealed-score guarantee.')


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def dependencies(root):
    file=root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py'
    require(hashlib.sha256(file.read_bytes()).hexdigest()==HELPER_SHA,'Verified helper changed.')
    spec=importlib.util.spec_from_file_location('bn_verified_package',file)
    package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    builder,head,base=package.dependencies(root)
    base.configure_torch()
    return package,builder,head,base


@torch.no_grad()
def recalibrate(model,train_x,batch_size=64):
    """Only X is accepted: no labels, validation inputs, or identifiers."""
    require(train_x.ndim==3 and train_x.shape[1:]==(41,480) and len(train_x)>1,'Invalid training inputs.')
    require(train_x.dtype==np.float32 and np.isfinite(train_x).all(),'Training inputs must be finite float32.')
    model.eval();device=next(model.parameters()).device
    layers=[(name,m) for name,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm2d)]
    require(tuple(name for name,_ in layers)==LAYERS,'Unexpected BatchNorm order.')
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    report=[]
    for name,layer in layers:
        count,batches=0,0
        mean=torch.zeros(layer.num_features,device=device,dtype=torch.float64)
        m2=torch.zeros_like(mean)
        def collect(module,args):
            nonlocal count,batches,mean,m2
            v=args[0]
            require(v.ndim==4 and v.shape[1]==layer.num_features,'Unexpected BN input.')
            n=v.numel()//v.shape[1]
            variance,batch_mean=torch.var_mean(v,dim=(0,2,3),correction=0)
            variance=variance.to(torch.float64);batch_mean=batch_mean.to(torch.float64)
            require(bool(torch.isfinite(variance).all() and torch.isfinite(batch_mean).all()),'Nonfinite BN moments.')
            delta=batch_mean-mean;total=count+n
            m2=m2+variance*n+delta.square()*(count*n/total)
            mean=mean+delta*(n/total)
            count=total;batches+=1
        handle=layer.register_forward_pre_hook(collect)
        try:
            for start in range(0,len(train_x),batch_size):
                model(torch.from_numpy(train_x[start:start+batch_size]).to(device))
        finally:
            handle.remove()
        require(count>1 and batches>0,'No calibration observations.')
        variance=(m2/(count-1)).clamp_min(0)
        layer.running_mean.copy_(mean.to(layer.running_mean.dtype))
        layer.running_var.copy_(variance.to(layer.running_var.dtype))
        layer.num_batches_tracked.fill_(batches)
        report.append(dict(layer=name,training_windows=len(train_x),observations_per_channel=count,
                           batches=batches,min_variance=float(variance.min()),max_variance=float(variance.max())))
    allowed={f'{name}.{key}' for name in LAYERS for key in ('running_mean','running_var','num_batches_tracked')}
    for key,value in model.state_dict().items():
        if key not in allowed:
            require(torch.equal(value.detach().cpu(),before[key]),f'Unexpected model change: {key}')
    require(all(not m.training for m in model.modules()),'Calibration changed inference mode.')
    return dict(layers=report,trainable_weights_unchanged=True,other_buffers_unchanged=True,
                labels_used=False,validation_used=False)


def summarize(base,metric,output,records,current_score):
    rows,pairs,cells=[],[],[]
    totals={k:[] for k in COMBINATIONS};deltas={k:[] for k in COMBINATIONS}
    for split in (1,2,3):
        r=records[split]
        current=base.cells(metric,r['y'],(r['short'].mean(0)+r['long'].mean(0))*.5,r['groups'])
        for name,(a,b) in COMBINATIONS.items():
            v=base.cells(metric,r['y'],(r[a].mean(0)+r[b].mean(0))*.5,r['groups'])
            totals[name].extend(v.tolist())
            rows.append(dict(candidate=name,split=split,cells=len(v),current=float(current.mean()),
                             validation=float(v.mean()),gain_pp=float(100*(v-current).mean())))
            for key,old,new in zip(np.unique(r['groups'],axis=0),current,v):
                cells.append(dict(candidate=name,split=split,subject=key[0],session=key[1],interface=key[2],
                                  current=float(old),validation=float(new),gain_pp=float(100*(new-old))))
            for i,seed in enumerate(SEEDS):
                old=base.cells(metric,r['y'],(r['short'][i]+r['long'][i])*.5,r['groups'])
                new=base.cells(metric,r['y'],(r[a][i]+r[b][i])*.5,r['groups'])
                deltas[name].extend((100*(new-old)).tolist())
                pairs.append(dict(candidate=name,split=split,seed=seed,current=float(old.mean()),
                                  validation=float(new.mean()),gain_pp=float(100*(new-old).mean())))
    means={k:float(np.mean(v)) for k,v in totals.items()}
    require(abs(means['current']-current_score)<1e-12,'Verified reference score changed.')
    candidates=[]
    for name in PROTOCOL['candidates']:
        subset=[v for v in rows if v['candidate']==name]
        gain=100*(means[name]-current_score);wins=sum(v['gain_pp']>0 for v in subset)
        worst=min(v['gain_pp'] for v in subset);paired=float(np.mean(deltas[name]))
        candidates.append(dict(candidate=name,validation=means[name],current=current_score,gain_pp=gain,
                               improved_splits=wins,worst_split_gain_pp=worst,paired_cell_weighted_gain_pp=paired,
                               positive_pairs=sum(v['gain_pp']>0 for v in pairs if v['candidate']==name),
                               passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0)))
    eligible=[v for v in candidates if v['passes_gate']]
    decision=dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_CURRENT_HEADNORM',
                  preferred=max(eligible,key=lambda v:v['validation'])['candidate'] if eligible else 'current',
                  highest_observed=max(means,key=means.get),combination_scores=means,candidates=candidates,
                  calibrated_models=30,new_gradient_training_runs=0,uploaded=False,sealed_score=None,
                  limitations=PROTOCOL['limitations'])
    output.mkdir(parents=True,exist_ok=True)
    for filename,data in [('split_summary.csv',rows),('paired_runs.csv',pairs),('cell_scores.csv',cells)]:
        pd.DataFrame(data).to_csv(output/filename,index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(decision,indent=2))
    return decision


def controls(root,output,package,builder,head,base):
    payload,records,_,selected,_=package.audit(root,output, builder,head,base)
    del payload
    for r in records.values():
        r['short']=r.pop('new')
    checked=base.read_json(root/'sinc-headnorm-package-v1/package_check.json')
    require(checked['status']=='SINC_HEADNORM_PACKAGE_CHECK_PASSED','Current package has not passed.')
    require(abs(checked['development_score']-selected['validation'])<1e-12,'Reference score disagrees.')
    require(base.digest_file(root/'submissions'/Path(checked['zip']).name)==checked['zip_sha256'],'Verified ZIP changed.')
    return records,selected['validation']


def run(root):
    package,builder,head,base=dependencies(root)
    require(torch.cuda.is_available(),'Use the existing Ubuntu CUDA environment.')
    home=Path.home()/'neuroai-track2';output=root/NAME
    output.mkdir(parents=True,exist_ok=True)
    script_sha=base.digest_file(Path(__file__))
    base.lock_json(output/'protocol.json',PROTOCOL)
    base.lock_json(output/'source_identity.json',dict(script_sha256=script_sha,helper_sha256=HELPER_SHA,
                   current_decision_sha256=base.digest_file(root/'sinc-headnorm-v1/decision.json')))
    if Path(__file__).resolve()!=(output/Path(__file__).name).resolve():
        shutil.copyfile(__file__,output/Path(__file__).name)
    records,current=controls(root,output/'reference-audit',package,builder,head,base)
    metric=base.official_metrics(root)
    for split in (1,2,3):
        data,_,groups,_,data_digest=base.prepare_split(root,home/'sinc-screen-v1',output,split)
        r=records[split]
        for key in ('y','stream','subject'):
            np.testing.assert_array_equal(data[f'val_{key}'],r[key])
        np.testing.assert_array_equal(groups.astype(str),r['groups'])
        for branch,stage in [('short','sinc-headnorm-v1'),('long','sinc-targeted-tuning-v1/kernel65')]:
            predictions=[]
            for seed in SEEDS:
                original=root/stage/f'split{split}_seed{seed}'
                folder=output/branch/f'split{split}_seed{seed}'
                source=original/'epoch_050.pt'
                old_config=base.read_json(original/'config.json');old_done=base.read_json(original/'DONE.json')
                require(old_config['data_digest']==data_digest,'Calibration data differ from original training data.')
                require(base.digest_file(source)==old_done['weights_sha256'],'Source checkpoint changed.')
                config=dict(protocol=PROTOCOL,split=split,seed=seed,branch=branch,data_digest=data_digest,
                            source_weights_sha256=old_done['weights_sha256'],model_kwargs=old_config['model_kwargs'],
                            script_sha256=script_sha)
                base.lock_json(folder/'config.json',config)
                fingerprint=base.digest_json(config);done_file=folder/'DONE.json'
                weights=folder/'calibrated_weights.pt';pred_file=folder/'validation_predictions.npz'
                if done_file.exists():
                    done=base.read_json(done_file)
                    require(done['fingerprint']==fingerprint,'Completed calibration configuration changed.')
                    require(base.digest_file(weights)==done['weights_sha256'] and
                            base.digest_file(pred_file)==done['predictions_sha256'],'Completed output changed.')
                    p=base.load_npz(pred_file)
                    for key,expected in [('target',r['y']),('groups',r['groups']),('stream',r['stream']),('subject',r['subject'])]:
                        np.testing.assert_array_equal(p[key],expected)
                    probability=p['probability']
                    print(f'SKIP completed {branch} split{split} seed{seed}',flush=True)
                else:
                    saved=torch.load(source,map_location='cpu',weights_only=True)
                    require(saved['epoch']==50 and saved['model_kwargs']==config['model_kwargs'],'Wrong source model.')
                    model=base.SincShallowNet(**config['model_kwargs']).to('cuda').eval()
                    model.load_state_dict(saved['model'],strict=True)
                    calibration=recalibrate(model,data['train_x'],64)
                    state=base.state_hash(model)
                    probability=base.predict(model,data['val_x'],'cuda',1)
                    require(base.state_hash(model)==state,'Validation changed calibrated model state.')
                    base.save_torch(weights,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                                    epoch=50,seed=seed,model_kwargs=config['model_kwargs'],fingerprint=fingerprint,
                                    calibration=calibration,source_weights_sha256=old_done['weights_sha256']))
                    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['model'],strict=True)
                    require(base.state_hash(model)==state,'Serialized model differs.')
                    base.save_npz(pred_file,probability=probability,target=r['y'],groups=r['groups'],stream=r['stream'],subject=r['subject'])
                    base.write_json(done_file,dict(fingerprint=fingerprint,weights_sha256=base.digest_file(weights),
                                    predictions_sha256=base.digest_file(pred_file),calibration=calibration,
                                    validation=float(base.cells(metric,r['y'],probability,r['groups']).mean()),
                                    original_epoch=50,gradient_updates=0))
                    del model,saved;gc.collect();torch.cuda.empty_cache()
                    print(f'CALIBRATED {branch} split{split} seed{seed}',flush=True)
                predictions.append(probability)
            r['cal_'+branch]=np.stack(predictions)
        del data;gc.collect()
    summarize(base,metric,output,records,current)
    print('\nSINC BN RECALIBRATION CHECK COMPLETE')
    print(f'REPORTS: {output}')
    print('No gradient training or upload. Existing models and submission packages were preserved.')


def self_test(root):
    package,builder,head,base=dependencies(root)
    with tempfile.TemporaryDirectory() as temp:
        with contextlib.redirect_stdout(io.StringIO()):
            records,current=controls(root,Path(temp)/'reference',package,builder,head,base)
            for r in records.values():
                r['cal_short']=r['short'].copy();r['cal_long']=r['long'].copy()
            report=summarize(base,base.official_metrics(root),Path(temp)/'summary',records,current)
        require(all(v==current for v in report['combination_scores'].values()),'Identical controls produce a different score.')
    saved=torch.load(root/'sinc-headnorm-v1/split1_seed33/epoch_050.pt',map_location='cpu',weights_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=base.SincShallowNet(**base.MODEL).to(device).eval();model.load_state_dict(saved['model'])
    x=np.random.default_rng(20).normal(4,12,(9,41,480)).astype(np.float32)
    other=copy.deepcopy(model)
    recalibrate(model,x,4);recalibrate(other,x,7)
    for name in LAYERS:
        left=model.get_submodule(name);right=other.get_submodule(name)
        torch.testing.assert_close(left.running_mean,right.running_mean,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(left.running_var,right.running_var,rtol=2e-4,atol=2e-5)
        inputs=[]
        handle=left.register_forward_pre_hook(lambda module,args:inputs.append(args[0].detach().cpu()))
        with torch.inference_mode():model(torch.from_numpy(x).to(device))
        handle.remove()
        direct=torch.cat(inputs).to(torch.float64)
        variance,mean=torch.var_mean(direct,dim=(0,2,3),correction=1)
        torch.testing.assert_close(left.running_mean.cpu().double(),mean,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(left.running_var.cpu().double(),variance,rtol=2e-4,atol=2e-5)
    require(any(not torch.equal(model.get_submodule(name).running_mean.cpu(),saved['model'][name+'.running_mean'])
                for name in LAYERS),'Synthetic calibration did not change any BN mean.')
    print('BN RECALIBRATION SELF-TEST PASSED: real weights preserved, sequential moments match direct calculation, batch-size agreement, null scoring.')
    print('Synthetic calibration inputs only; not a new competition score.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test(args.root)
    else:run(args.root)


if __name__=='__main__':main()
