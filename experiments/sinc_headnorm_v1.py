#!/usr/bin/env python3
"""Train 15 paired stock Sinc-33 models with one classifier weight constraint.

Only change: after each Adam step, cap each row of final_layer.weight at L2
norm 1.0. No projection at initialization; no bias or other layer constraint.
Same six-person splits, seeds, batch order, 50 epochs and optimizer settings.
No test scoring, downloads, packaging or upload. All prior runs are preserved.
"""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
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

NAME = 'sinc-headnorm-v1'
SEEDS = (33, 34, 35, 36, 37)
HELPER_SHA = 'c3744e12bd9172258215c6708bbdb76831e865a4e771a8838c14f03d233e7a4c'
HEAD_LIMIT = 1.0
PROTOCOL = dict(
    version=NAME, seeds=list(SEEDS), splits=[1,2,3], epochs=50, batch_size=64,
    model='stock SincShallowNet kernel33; original ELU and average pooling',
    optimizer='Adam', learning_rate=.001, weight_decay=0., loss='CrossEntropyLoss',
    gradient_clip=1., classifier_row_l2_max=HEAD_LIMIT,
    projection='after each optimizer step; only final_layer.weight, not bias',
    initialization='paired original seed, identical parameters and RNG; no initial projection',
    selection='fixed final epoch 50', early_stopping=False, test_scoring=False,
    external_data=False, data_change=False, normalization_change=False,
    primary_reference='current kernel33_5 + kernel65_5, fixed 50:50',
    candidates=dict(replace_short10='50% constrained kernel33_5 + 50% original kernel65_5',
                    add_headnorm15='equal thirds original kernel33_5, original kernel65_5, constrained kernel33_5'),
    weight_search=False,
    gate=dict(min_gain_over_current_pp=.5, min_positive_splits=2, min_worst_split_pp=-2.,
              paired_cell_weighted_gain_positive=True, exceeds_best_observed_logvar_blend=True),
    limitations='Previously used development subjects; 15 pairs are not independent cohorts. '
                'No guaranteed sealed-score improvement. Addition uses 15 members, replacement uses 10.',
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dependencies(root):
    file = root/'sinc-logvariance-v1/sinc_logvariance_v1.py'
    require(hashlib.sha256(file.read_bytes()).hexdigest()==HELPER_SHA,'Archived reference helper changed.')
    spec=importlib.util.spec_from_file_location('headnorm_references',file)
    refs=importlib.util.module_from_spec(spec);sys.modules[spec.name]=refs;spec.loader.exec_module(refs)
    helper,base,trainer=refs.dependencies(root)
    # Reuse only reference/data helpers. This experiment uses stock Sinc,
    # including its original ELU/mean pooling; no log-variance model is trained.
    trainer.SincShallowNet=base.SincShallowNet
    return refs,helper,base,trainer


@torch.no_grad()
def project_head(model, limit):
    if limit is None:
        return
    require(limit>0,'Norm limit must be positive.')
    w=model.final_layer.weight
    norm=w.norm(p=2,dim=1,keepdim=True)
    w.mul_((limit/norm.clamp_min(1e-12)).clamp(max=1.))


def fit_seed(base,trainer,x,y,seed,folder,output,fingerprint,expected_initial=None,
             limit=HEAD_LIMIT,epochs=50,device='cuda',stop_after=None):
    folder.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    final=folder/f'epoch_{epochs:03d}.pt';last=folder/'last.pt';done_path=output/'DONE.json'
    if done_path.exists():
        done=base.read_json(done_path)
        require(done['fingerprint']==fingerprint and done['head_limit']==limit,'Completed configuration changed.')
        require(base.digest_file(final)==done['weights_sha256'],'Completed checkpoint changed.')
        require(base.digest_file(output/final.name)==done['weights_sha256'],'Exported checkpoint changed.')
        print(f'SKIP completed seed {seed}',flush=True)
        return done
    base.seed_all(seed)
    model=base.SincShallowNet(**base.MODEL).to(device)
    initial=base.state_hash(model)
    if expected_initial is not None:
        require(initial==expected_initial,'Initial state differs from paired baseline.')
    require(sum(p.numel() for p in model.parameters())==9795,'Parameter count changed.')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=64,
                      shuffle=True,drop_last=False,num_workers=0,pin_memory=str(device).startswith('cuda'),
                      generator=generator)
    history,start,seconds=[],0,0.
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        require(saved['fingerprint']==fingerprint and saved['head_limit']==limit,'Resume identity differs.')
        model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng']:torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        generator.set_state(saved['loader_rng'].cpu())
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        start,history,seconds=saved['epoch'],saved['history'],saved['training_seconds']
        require(0<=start<=epochs,'Invalid resume epoch.')
        del saved
        print(f'RESUME seed {seed} after epoch {start}',flush=True)
    else:
        print(f'START seed {seed}: {len(y)} windows, {len(loader)} steps/epoch, {epochs} epochs',flush=True)
    criterion=torch.nn.CrossEntropyLoss()
    for epoch in range(start+1,epochs+1):
        began=time.perf_counter();model.train();total,count=0.,0
        for bx,by in loader:
            bx,by=bx.to(device,non_blocking=True),by.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(bx),by)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            project_head(model,limit)
            total+=float(loss.detach())*len(by);count+=len(by)
        seconds+=time.perf_counter()-began
        norms=model.final_layer.weight.detach().norm(dim=1)
        if limit is not None:require(float(norms.max())<=limit+2e-6,'Projection constraint failed.')
        history.append(dict(epoch=epoch,train_loss=total/count,optimizer_steps=epoch*len(loader),
                            head_norm_min=float(norms.min()),head_norm_max=float(norms.max())))
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f'seed {seed} | epoch {epoch:02d}/{epochs} | loss={total/count:.6f} | head norm max={float(norms.max()):.4f}',flush=True)
        if epoch%5==0 or epoch==epochs or epoch==stop_after:
            trainer.save_torch(last,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                optimizer=copy.deepcopy(optimizer.state_dict()),epoch=epoch,history=history,
                fingerprint=fingerprint,head_limit=limit,training_seconds=seconds,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),loader_rng=generator.get_state()))
            pd.DataFrame(history).to_csv(output/'training_curve.csv',index=False)
        if epoch==stop_after and epoch<epochs:return None
    trainer.save_torch(final,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                       epoch=epochs,seed=seed,model_kwargs=base.MODEL,fingerprint=fingerprint,head_limit=limit))
    reloaded=base.SincShallowNet(**base.MODEL).to(device).eval()
    reloaded.load_state_dict(torch.load(final,map_location='cpu',weights_only=True)['model'],strict=True)
    require(base.state_hash(reloaded)==base.state_hash(model),'Checkpoint reload differs.')
    shutil.copyfile(final,output/final.name)
    done=dict(seed=seed,epoch=epochs,head_limit=limit,fingerprint=fingerprint,checkpoint=str(final),
              weights_sha256=base.digest_file(final),initial_state_sha256=initial,
              final_state_sha256=base.state_hash(model),training_windows=len(y),optimizer_steps=epochs*len(loader),
              training_seconds=seconds,training_loss=history[-1]['train_loss'],head_norm_max=history[-1]['head_norm_max'])
    base.write_json(done_path,done)
    del model,reloaded,optimizer,loader
    gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return done


def summarize(base,metric,output,records,current_score,best_seen):
    split_rows,pair_rows,cell_rows,decisions,controls=[],[],[],[],[]
    for name in PROTOCOL['candidates']:
        pooled_old,pooled_new,pairs=[],[],[]
        for split in (1,2,3):
            r=records[split];a,b,c=r['short'],r['long'],r['new']
            previous=(a.mean(0)+b.mean(0))*.5
            proposed=(c.mean(0)+b.mean(0))*.5 if name=='replace_short10' else (a.mean(0)+b.mean(0)+c.mean(0))/3
            av=base.cells(metric,r['y'],previous,r['groups']);bv=base.cells(metric,r['y'],proposed,r['groups'])
            pooled_old.extend(av.tolist());pooled_new.extend(bv.tolist())
            split_rows.append(dict(candidate=name,split=split,cells=len(av),current=float(av.mean()),
                                   proposed=float(bv.mean()),gain_pp=float(100*(bv-av).mean())))
            for key,old,new in zip(np.unique(r['groups'],axis=0),av,bv):
                cell_rows.append(dict(candidate=name,split=split,subject=key[0],session=key[1],interface=key[2],
                                      current=float(old),proposed=float(new),gain_pp=float(100*(new-old))))
            for seed,pi,pj,pk in zip(SEEDS,a,b,c):
                old=base.cells(metric,r['y'],(pi+pj)*.5,r['groups'])
                newp=(pk+pj)*.5 if name=='replace_short10' else (pi+pj+pk)/3
                new=base.cells(metric,r['y'],newp,r['groups'])
                pairs.extend((100*(new-old)).tolist())
                pair_rows.append(dict(candidate=name,split=split,seed=seed,current=float(old.mean()),
                                      proposed=float(new.mean()),gain_pp=float(100*(new-old).mean())))
        require(abs(np.mean(pooled_old)-current_score)<1e-10,'Current baseline no longer reproduces.')
        rows=[v for v in split_rows if v['candidate']==name]
        score=float(np.mean(pooled_new));gain=100*(score-current_score)
        wins=sum(r['gain_pp']>0 for r in rows);worst=min(r['gain_pp'] for r in rows);paired=float(np.mean(pairs))
        decisions.append(dict(candidate=name,validation=score,current=current_score,gain_pp=gain,
                              best_other_observed=best_seen,gain_vs_best_observed_pp=100*(score-best_seen),
                              improved_splits=wins,worst_split_gain_pp=worst,paired_cell_weighted_gain_pp=paired,
                              positive_pairs=sum(v['gain_pp']>0 for v in pair_rows if v['candidate']==name),
                              passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0 and score>best_seen)))
    for split in (1,2,3):
        r=records[split]
        for seed,a,b in zip(SEEDS,r['short'],r['new']):
            av=base.cells(metric,r['y'],a,r['groups']);bv=base.cells(metric,r['y'],b,r['groups'])
            controls.append(dict(split=split,seed=seed,original=float(av.mean()),constrained=float(bv.mean()),
                                 gain_pp=float(100*(bv-av).mean())))
    eligible=[d for d in decisions if d['passes_gate']]
    decision=dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_CURRENT_MULTISCALE',
                  preferred=max(eligible,key=lambda d:d['validation'])['candidate'] if eligible else 'current_multiscale10',
                  candidates=decisions,new_training_runs=15,reference_runs=30,sealed_score=None,uploaded=False,
                  limitations=PROTOCOL['limitations'])
    for name,rows in [('split_summary.csv',split_rows),('paired_runs.csv',pair_rows),
                      ('cell_scores.csv',cell_rows),('regularization_control_pairs.csv',controls)]:
        pd.DataFrame(rows).to_csv(output/name,index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(split_rows).to_string(index=False));print(json.dumps(decision,indent=2))
    return decision


def run(root):
    refs,helper,base,trainer=dependencies(root)
    require(torch.cuda.is_available(),'Use the existing CUDA-enabled Ubuntu environment.')
    base.configure_torch()
    expected=base.read_json(root/'sinc-confirm-v1/environment.json')
    env=dict(torch=str(torch.__version__),numpy=np.__version__,braindecode=importlib.metadata.version('braindecode'),
             model_source_sha256=base.digest_file(Path(inspect.getfile(base.SincShallowNet))))
    for key,value in env.items():require(value==expected[key],f'Training environment changed: {key}')
    metric=base.official_metrics(root)
    require(base.digest_file(root/'official-competition/benchmark_utils/metrics.py')==expected['metric_sha256'],'Official metric changed.')
    current_file=root/'sinc-multiscale-check-v1/decision.json'
    logvar_file=root/'sinc-logvariance-v1/decision.json'
    current=base.read_json(current_file)['multiscale']
    best_seen=max(current,max(x['validation'] for x in base.read_json(logvar_file)['candidates']))
    home=Path.home()/'neuroai-track2';work=home/NAME;output=root/NAME
    work.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    script_sha=base.digest_file(Path(__file__))
    base.lock_json(output/'protocol.json',PROTOCOL);base.lock_json(output/'environment.json',env)
    base.lock_json(output/'source_identity.json',dict(script_sha256=script_sha,helper_sha256=HELPER_SHA,
                   current_reference_sha256=base.digest_file(current_file),logvar_reference_sha256=base.digest_file(logvar_file)))
    if Path(__file__).resolve()!=(output/Path(__file__).name).resolve():shutil.copyfile(__file__,output/Path(__file__).name)
    records={}
    for split in (1,2,3):
        data,_,groups,_,data_digest=base.prepare_split(root,home/'sinc-screen-v1',output,split)
        short,long,new=[],[],[]
        for seed in SEEDS:
            oldp,longp,initial=refs.previous_predictions(helper,base,root,split,seed,data,groups,data_digest)
            short.append(oldp);long.append(longp)
            tag=f'split{split}_seed{seed}';report=output/tag
            config=dict(protocol=PROTOCOL,split=split,seed=seed,data_digest=data_digest,
                        model_kwargs=base.MODEL,environment=env,script_sha256=script_sha)
            base.lock_json(report/'config.json',config)
            done=fit_seed(base,trainer,data['train_x'],data['train_y'].astype(np.int64),seed,
                          work/tag,report,base.digest_json(config),expected_initial=initial)
            model=base.SincShallowNet(**base.MODEL).to('cuda').eval()
            saved=torch.load(done['checkpoint'],map_location='cpu',weights_only=True)
            require(saved['epoch']==50 and saved['head_limit']==HEAD_LIMIT,'Wrong checkpoint recipe.')
            model.load_state_dict(saved['model'],strict=True)
            before=base.state_hash(model)
            probability=base.predict(model,data['val_x'],'cuda',1)
            require(base.state_hash(model)==before,'Validation changed model state.')
            new.append(probability)
            file=report/'validation_predictions.npz'
            base.save_npz(file,probability=probability,target=data['val_y'],groups=groups,
                          stream=data['val_stream'],subject=data['val_subject'])
            score=float(base.cells(metric,data['val_y'],probability,groups).mean())
            reference=float(base.cells(metric,data['val_y'],oldp,groups).mean())
            base.write_json(report/'score.json',dict(validation=score,paired_original=reference,
                            gain_vs_original_pp=100*(score-reference),checkpoint=done['checkpoint'],epoch=50,
                            predictions_sha256=base.digest_file(file),head_limit=HEAD_LIMIT,
                            final_head_norm_max=done['head_norm_max'],model_state_unchanged=True))
            print(f'HEADNORM split{split} seed{seed}: original={reference:.3%}, constrained={score:.3%}',flush=True)
            del model,saved;gc.collect();torch.cuda.empty_cache()
        records[split]=dict(y=data['val_y'],groups=groups,short=np.stack(short),long=np.stack(long),new=np.stack(new))
        del data;gc.collect()
    summarize(base,metric,output,records,current,best_seen)
    print('\nALL 15 SINC HEADNORM RUNS COMPLETE')
    print(f'REPORTS: {output}')
    print('No upload performed. Previous experiments and submissions were preserved.')


def self_test(root):
    refs,helper,base,trainer=dependencies(root);base.configure_torch()
    model=base.SincShallowNet(**base.MODEL)
    with torch.no_grad():model.final_layer.weight.mul_(100)
    before={k:v.clone() for k,v in model.state_dict().items()}
    project_head(model,1.)
    require(float(model.final_layer.weight.detach().norm(dim=1).max())<=1.+2e-6,'Head constraint failed.')
    for key,value in model.state_dict().items():
        if key!='final_layer.weight':require(torch.equal(value,before[key]),f'Unintended parameter change: {key}')
    rng=np.random.default_rng(18);x=rng.normal(0,10,(67,41,480)).astype(np.float32);y=(np.arange(67)%3).astype(np.int64)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        old=trainer.fit_seed(x,y,33,p/'old',p/'old-report','test',device=device,epochs=2)
        control=fit_seed(base,trainer,x,y,33,p/'control',p/'control-report','test',limit=None,device=device,epochs=2)
        require(old['final_state_sha256']==control['final_state_sha256'],'Unconstrained training differs from original trainer.')
        # Lower limit in this synthetic test guarantees an active projection.
        a=fit_seed(base,trainer,x,y,33,p/'full',p/'full-report','test',limit=.5,device=device,epochs=2)
        fit_seed(base,trainer,x,y,33,p/'resume',p/'resume-report','test',limit=.5,device=device,epochs=2,stop_after=1)
        b=fit_seed(base,trainer,x,y,33,p/'resume',p/'resume-report','test',limit=.5,device=device,epochs=2)
        require(a['final_state_sha256']==b['final_state_sha256'],'Resume differs from continuous constrained training.')
        require(a['initial_state_sha256']==old['initial_state_sha256'],'Paired initial state differs.')
        require(a['final_state_sha256']!=old['final_state_sha256'],'Active constraint did not change weights.')
        for runtime in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            net=base.SincShallowNet(**base.MODEL).to(runtime).eval()
            net.load_state_dict(torch.load(a['checkpoint'],map_location='cpu',weights_only=True)['model'])
            state=base.state_hash(net);result=base.predict(net,x[:3],runtime,1)
            require(result.shape==(3,3) and np.isfinite(result).all(),'Reloaded inference failed.')
            require(base.state_hash(net)==state,'Inference changed state.')
    print('SINC HEADNORM SELF-TEST PASSED (synthetic inputs; not an experiment score)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test(args.root)
    else:run(args.root)


if __name__=='__main__':main()
