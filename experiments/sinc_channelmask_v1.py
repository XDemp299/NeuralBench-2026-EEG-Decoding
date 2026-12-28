#!/usr/bin/env python3
"""Fifteen paired Sinc-33 runs: mask four random EEG channels during training.

Same original six-person splits, initialization, batch order, 50 epochs,
Adam and head constraint. No masking at inference, new data or submission.
Reference idea: https://braindecode.org/stable/generated/braindecode.augmentation.ChannelsDropout.html
This fixed-count variant masks exactly 4/41 channels, without amplitude rescaling.
"""
import argparse
import contextlib
import copy
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

NAME = 'sinc-channelmask-v1'
SEEDS = (33, 34, 35, 36, 37)
HELPER_SHA = '6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
MASKED_CHANNELS = 4
PROTOCOL = dict(
    version=NAME, splits=[1,2,3], seeds=list(SEEDS), epochs=50, batch_size=64,
    model='stock kernel33 SincShallowNet', optimizer='Adam', learning_rate=.001,
    weight_decay=0., loss='CrossEntropyLoss', gradient_clip=1., classifier_row_l2_max=1.,
    change='set exactly four uniformly sampled channels per training window to zero',
    mask_shared_across_time=True, amplitude_rescaling=False, independent_mask_per_window=True,
    masking_at_inference=False, augmentation_rng='separate CPU generator seeded seed+1000003',
    initialization='identical to paired headnorm33 run', batch_order='identical paired seed',
    selection='fixed final epoch50', early_stopping=False,
    data='original training group only, unchanged labels, participants and window count',
    external_data=False, validation_used_for_training=False, test_scoring=False,
    candidates=dict(replace_short10='50% masked-training short5 + 50% original long5',
                    add_mask15='equal thirds current short5, original long5, masked-training short5'),
    primary_candidate='replace_short10', weight_search=False,
    gate=dict(min_gain_pp=.5, min_improved_splits=2, min_worst_split_gain_pp=-2., paired_gain_positive=True),
    limitations='Previously used development participants; 15 seed pairs are not independent cohorts. '
                'Gate is a screening rule, not statistical significance or a sealed-score guarantee. '
                'The secondary addition increases ensemble members from 10 to 15.'
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dependencies(root):
    path=root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_SHA, 'Verified helper changed.')
    spec=importlib.util.spec_from_file_location('channelmask_verified_package',path)
    package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    builder,head,base=package.dependencies(root)
    base.configure_torch()
    return package,builder,head,base


def references(root, output, package, builder, head, base):
    with contextlib.redirect_stdout(io.StringIO()):
        payload,records,_,selected,_=package.audit(root,output,builder,head,base)
    del payload
    for r in records.values():
        r['short']=r.pop('new')
    checked=base.read_json(root/'sinc-headnorm-package-v1/package_check.json')
    require(checked['status']=='SINC_HEADNORM_PACKAGE_CHECK_PASSED','Reference package has not passed.')
    require(abs(checked['development_score']-selected['validation'])<1e-12,'Reference score changed.')
    require(base.digest_file(root/'submissions'/Path(checked['zip']).name)==checked['zip_sha256'],'Reference ZIP changed.')
    return records,selected['validation']


def mask_channels(x, generator, count=MASKED_CHANNELS):
    """Only input signals; labels and validation never enter this operation."""
    require(x.ndim==3 and x.shape[1:]==(41,480), 'Expected B x 41 x 480.')
    require(0<=count<41, 'Invalid channel count.')
    if count==0:
        return x
    chosen=torch.rand((len(x),41),generator=generator,device='cpu').topk(count,dim=1,largest=False).indices
    mask=torch.ones((len(x),41),dtype=x.dtype,device='cpu')
    mask.scatter_(1,chosen,0.)
    return x * mask.to(x.device).unsqueeze(-1)


def fit_seed(base,head,x,y,seed,folder,output,fingerprint,expected_initial=None,
             count=MASKED_CHANNELS,epochs=50,device='cuda',stop_after=None):
    folder.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    final=folder/f'epoch_{epochs:03d}.pt';last=folder/'last.pt';done_path=output/'DONE.json'
    if done_path.exists():
        done=base.read_json(done_path)
        require(done['fingerprint']==fingerprint and done['masked_channels']==count,'Completed configuration changed.')
        require(base.digest_file(final)==done['weights_sha256'],'Completed weights changed.')
        require(base.digest_file(output/final.name)==done['weights_sha256'],'Exported weights changed.')
        if expected_initial is not None:
            require(done['initial_state_sha256']==expected_initial,'Completed initial state differs.')
        print(f'SKIP completed seed {seed}',flush=True)
        return done
    base.seed_all(seed)
    model=base.SincShallowNet(**base.MODEL).to(device)
    initial=base.state_hash(model)
    if expected_initial is not None:
        require(initial==expected_initial,'Initial state differs from paired headnorm baseline.')
    require(sum(p.numel() for p in model.parameters())==9795,'Parameter count changed.')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    generator=torch.Generator().manual_seed(seed)
    augmentation=torch.Generator(device='cpu').manual_seed(seed+1000003)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=64,
                      shuffle=True,drop_last=False,num_workers=0,pin_memory=str(device).startswith('cuda'),
                      generator=generator)
    history,start,seconds=[],0,0.
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        require(saved['fingerprint']==fingerprint and saved['masked_channels']==count,'Resume configuration differs.')
        model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng']:torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        generator.set_state(saved['loader_rng'].cpu());augmentation.set_state(saved['augmentation_rng'].cpu())
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        start,history,seconds=saved['epoch'],saved['history'],saved['training_seconds']
        require(0<=start<=epochs,'Invalid resume epoch.')
        del saved
        print(f'RESUME seed {seed} after epoch {start}',flush=True)
    else:
        print(f'START seed {seed}: {len(y)} windows, {len(loader)} steps/epoch, {epochs} epochs, mask {count}/41',flush=True)
    criterion=torch.nn.CrossEntropyLoss()
    for epoch in range(start+1,epochs+1):
        began=time.perf_counter();model.train();total,num=0.,0
        for bx,by in loader:
            bx,by=bx.to(device,non_blocking=True),by.to(device,non_blocking=True)
            bx=mask_channels(bx,augmentation,count)
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(bx),by)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();head.project_head(model,1.)
            total+=float(loss.detach())*len(by);num+=len(by)
        seconds+=time.perf_counter()-began
        norms=model.final_layer.weight.detach().norm(dim=1)
        require(float(norms.max())<=1.+2e-6,'Head constraint failed.')
        history.append(dict(epoch=epoch,train_loss_on_masked_inputs=total/num,optimizer_steps=epoch*len(loader),
                            masked_channels=count,head_norm_max=float(norms.max())))
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f'seed {seed} | epoch {epoch:02d}/{epochs} | masked train loss={total/num:.6f}',flush=True)
        if epoch%5==0 or epoch==epochs or epoch==stop_after:
            base.save_torch(last,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                optimizer=copy.deepcopy(optimizer.state_dict()),epoch=epoch,history=history,
                fingerprint=fingerprint,masked_channels=count,training_seconds=seconds,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),loader_rng=generator.get_state(),
                augmentation_rng=augmentation.get_state()))
            pd.DataFrame(history).to_csv(output/'training_curve.csv',index=False)
        if epoch==stop_after and epoch<epochs:return None
    base.save_torch(final,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                       epoch=epochs,seed=seed,model_kwargs=base.MODEL,fingerprint=fingerprint,
                       head_limit=1.,masked_channels=count,masking_at_inference=False))
    reloaded=base.SincShallowNet(**base.MODEL).to(device).eval()
    reloaded.load_state_dict(torch.load(final,map_location='cpu',weights_only=True)['model'],strict=True)
    require(base.state_hash(reloaded)==base.state_hash(model),'Checkpoint reload differs.')
    shutil.copyfile(final,output/final.name)
    done=dict(seed=seed,epoch=epochs,head_limit=1.,masked_channels=count,fingerprint=fingerprint,checkpoint=str(final),
              weights_sha256=base.digest_file(final),initial_state_sha256=initial,final_state_sha256=base.state_hash(model),
              training_windows=len(y),optimizer_steps=epochs*len(loader),training_seconds=seconds,
              training_loss_on_masked_inputs=history[-1]['train_loss_on_masked_inputs'],head_norm_max=history[-1]['head_norm_max'])
    base.write_json(done_path,done)
    del model,reloaded,optimizer,loader
    gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return done


def summarize(base,metric,output,records,current):
    rows,pairs,cell_rows,single=[],[],[],[]
    totals={'current':[]};candidate_decisions=[]
    for name in PROTOCOL['candidates']:
        old_all,new_all,pair_changes=[],[],[]
        for split in (1,2,3):
            r=records[split];short,long,new=r['short'],r['long'],r['new']
            oldp=(short.mean(0)+long.mean(0))*.5
            newp=(new.mean(0)+long.mean(0))*.5 if name=='replace_short10' else (short.mean(0)+long.mean(0)+new.mean(0))/3
            a=base.cells(metric,r['y'],oldp,r['groups']);b=base.cells(metric,r['y'],newp,r['groups'])
            old_all.extend(a.tolist());new_all.extend(b.tolist())
            rows.append(dict(candidate=name,split=split,cells=len(a),current=float(a.mean()),
                             validation=float(b.mean()),gain_pp=float(100*(b-a).mean())))
            for key,old,value in zip(np.unique(r['groups'],axis=0),a,b):
                cell_rows.append(dict(candidate=name,split=split,subject=key[0],session=key[1],interface=key[2],
                                      current=float(old),validation=float(value),gain_pp=float(100*(value-old))))
            for seed,s,l,n in zip(SEEDS,short,long,new):
                before=base.cells(metric,r['y'],(s+l)*.5,r['groups'])
                after=base.cells(metric,r['y'],(n+l)*.5 if name=='replace_short10' else (s+l+n)/3,r['groups'])
                pair_changes.extend((100*(after-before)).tolist())
                pairs.append(dict(candidate=name,split=split,seed=seed,current=float(before.mean()),
                                  validation=float(after.mean()),gain_pp=float(100*(after-before).mean())))
        require(abs(float(np.mean(old_all))-current)<1e-12,'Current reference score changed.')
        totals['current']=old_all;totals[name]=new_all
        subset=[v for v in rows if v['candidate']==name]
        score=float(np.mean(new_all));gain=100*(score-current);wins=sum(v['gain_pp']>0 for v in subset)
        worst=min(v['gain_pp'] for v in subset);paired=float(np.mean(pair_changes))
        candidate_decisions.append(dict(candidate=name,validation=score,current=current,gain_pp=gain,
            improved_splits=wins,worst_split_gain_pp=worst,paired_cell_weighted_gain_pp=paired,
            positive_pairs=sum(v['gain_pp']>0 for v in pairs if v['candidate']==name),
            ensemble_members=10 if name=='replace_short10' else 15,
            passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0)))
    for split,r in records.items():
        for seed,a,b in zip(SEEDS,r['short'],r['new']):
            av=base.cells(metric,r['y'],a,r['groups']);bv=base.cells(metric,r['y'],b,r['groups'])
            single.append(dict(split=split,seed=seed,current_short=float(av.mean()),masked_short=float(bv.mean()),
                               gain_pp=float(100*(bv-av).mean())))
    means={name:float(np.mean(v)) for name,v in totals.items()}
    eligible=[v for v in candidate_decisions if v['passes_gate']]
    decision=dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_CURRENT_HEADNORM',
                  preferred=max(eligible,key=lambda v:v['validation'])['candidate'] if eligible else 'current',
                  highest_observed=max(means,key=means.get),combination_scores=means,candidates=candidate_decisions,
                  completed_new_runs=15,reused_reference_runs=30,uploaded=False,sealed_score=None,
                  limitations=PROTOCOL['limitations'])
    output.mkdir(parents=True,exist_ok=True)
    for filename,values in [('split_summary.csv',rows),('paired_runs.csv',pairs),('cell_scores.csv',cell_rows),
                            ('single_model_pairs.csv',single)]:
        pd.DataFrame(values).to_csv(output/filename,index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(decision,indent=2))
    return decision


def run(root):
    package,builder,head,base=dependencies(root)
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
    metric=base.official_metrics(root)
    print(f'CURRENT VERIFIED REFERENCE: {current:.6%}; train 15 channel-mask models.',flush=True)
    for split in (1,2,3):
        data,_,groups,_,data_digest=base.prepare_split(root,home/'sinc-screen-v1',output,split)
        r=records[split]
        for key in ('y','stream','subject'):np.testing.assert_array_equal(data[f'val_{key}'],r[key])
        np.testing.assert_array_equal(groups.astype(str),r['groups'])
        predictions=[]
        for index,seed in enumerate(SEEDS):
            tag=f'split{split}_seed{seed}';report=output/tag;reference=root/'sinc-headnorm-v1'/tag
            old_config=base.read_json(reference/'config.json');old_done=base.read_json(reference/'DONE.json')
            require(old_config['data_digest']==data_digest and old_config['model_kwargs']==base.MODEL,'Paired data/model differ.')
            config=dict(protocol=PROTOCOL,split=split,seed=seed,data_digest=data_digest,model_kwargs=base.MODEL,
                        environment=env,script_sha256=script_sha,paired_reference_fingerprint=old_done['fingerprint'])
            base.lock_json(report/'config.json',config)
            done=fit_seed(base,head,data['train_x'],data['train_y'].astype(np.int64),seed,work/tag,report,
                          base.digest_json(config),expected_initial=old_done['initial_state_sha256'])
            require(done['optimizer_steps']==old_done['optimizer_steps'],'Paired optimizer step count changed.')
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
                model=base.SincShallowNet(**base.MODEL).to('cuda').eval()
                saved=torch.load(report/'epoch_050.pt',map_location='cpu',weights_only=True)
                require(saved['epoch']==50 and saved['masked_channels']==4 and not saved['masking_at_inference'], 'Wrong model recipe.')
                model.load_state_dict(saved['model'],strict=True)
                before=base.state_hash(model)
                probability=base.predict(model,data['val_x'],'cuda',1)
                require(base.state_hash(model)==before,'Validation changed model state.')
                base.save_npz(prediction_file,probability=probability,target=r['y'],groups=r['groups'],stream=r['stream'],subject=r['subject'])
                base.write_json(score_file,dict(validation=float(base.cells(metric,r['y'],probability,r['groups']).mean()),
                    predictions_sha256=base.digest_file(prediction_file),weights_sha256=done['weights_sha256'],
                    epoch=50,model_state_unchanged=True,masking_at_inference=False))
                del model,saved;gc.collect();torch.cuda.empty_cache()
            predictions.append(probability)
            old=float(base.cells(metric,r['y'],r['short'][index],r['groups']).mean())
            value=float(base.cells(metric,r['y'],probability,r['groups']).mean())
            print(f'CHANNELMASK {tag}: paired short {old:.3%} -> {value:.3%}',flush=True)
        r['new']=np.stack(predictions)
        del data;gc.collect()
    summarize(base,metric,output,records,current)
    print('\nALL 15 SINC CHANNELMASK RUNS COMPLETE')
    print(f'REPORTS: {output}')
    print('No upload performed. Existing models, data and submission packages were preserved.')


def self_test(root):
    package,builder,head,base=dependencies(root)
    _,_,_,trainer=head.dependencies(root)
    x=torch.arange(1,1+7*41*480,dtype=torch.float32).reshape(7,41,480)
    before=x.clone();rng=torch.get_rng_state().clone();gen=torch.Generator().manual_seed(51)
    masked=mask_channels(x,gen)
    mask=masked[:,:,0]==0
    require(torch.equal(x,before) and torch.equal(rng,torch.get_rng_state()),'Mask changes inputs or global RNG.')
    require(torch.all(mask.sum(1)==4).item() and torch.all(masked[mask]==0).item(),'Wrong mask size or time extent.')
    require(torch.equal(masked[~mask],x[~mask]),'Retained channels were rescaled or reordered.')
    require(torch.unique(mask,dim=0).shape[0]>1,'Masks incorrectly shared across windows.')
    require(mask_channels(x,gen,0) is x,'Null augmentation changed input.')
    arrays=np.random.default_rng(51).normal(0,10,(67,41,480)).astype(np.float32)
    labels=(np.arange(67)%3).astype(np.int64)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as temporary:
        p=Path(temporary)
        old=head.fit_seed(base,trainer,arrays,labels,33,p/'old',p/'old-report','self-test',epochs=2,device=device)
        null=fit_seed(base,head,arrays,labels,33,p/'null',p/'null-report','self-test',count=0,epochs=2,device=device)
        require(old['final_state_sha256']==null['final_state_sha256'],'Zero masking does not reproduce reference training.')
        full=fit_seed(base,head,arrays,labels,33,p/'full',p/'full-report','self-test',epochs=2,device=device)
        fit_seed(base,head,arrays,labels,33,p/'resume',p/'resume-report','self-test',epochs=2,device=device,stop_after=1)
        resumed=fit_seed(base,head,arrays,labels,33,p/'resume',p/'resume-report','self-test',epochs=2,device=device)
        require(full['initial_state_sha256']==old['initial_state_sha256'],'Paired initialization changed.')
        require(full['final_state_sha256']==resumed['final_state_sha256'],'Resumed augmentation differs from uninterrupted training.')
        require(full['final_state_sha256']!=null['final_state_sha256'],'Active augmentation did not affect learning.')
        net=base.SincShallowNet(**base.MODEL).to(device).eval()
        net.load_state_dict(torch.load(p/'full/epoch_002.pt',map_location='cpu',weights_only=True)['model'])
        state=base.state_hash(net);prediction=base.predict(net,arrays[:3],device,1)
        require(prediction.shape==(3,3) and np.isfinite(prediction).all() and base.state_hash(net)==state,'Reloaded inference failed.')
        records,current=references(root,p/'reference',package,builder,head,base)
        for r in records.values():r['new']=r['short'].copy()
        with contextlib.redirect_stdout(io.StringIO()):
            report=summarize(base,base.official_metrics(root),p/'summary',records,current)
        require(report['combination_scores']['replace_short10']==current,'Null replacement changed reference score.')
    print('SINC CHANNELMASK SELF-TEST PASSED: null-control equivalence, exact resume, paired initialization, train-only mask, streamed inference and official scoring.')
    print('Synthetic training inputs only; not a new competition score.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test(args.root)
    else:run(args.root)


if __name__=='__main__':main()
