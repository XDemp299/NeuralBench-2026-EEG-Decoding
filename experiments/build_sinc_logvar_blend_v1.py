#!/usr/bin/env python3
"""Verify and package the fixed 75% current-Sinc + 25% LogVar candidate.

No training, new weight search, download, or upload. Keeps the original ZIP.
Technical packaging success DOES NOT mean the +0.5 pp advancement gate passed.
Run in the existing Ubuntu environment; --self-test also works on Windows.
"""
import argparse
import ast
import contextlib
import copy
import csv
import gc
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

NAME = 'sinc-logvar-blend-package-v1'
SEEDS = [33, 34, 35, 36, 37]
KINDS = ['headnorm33', 'kernel65', 'logvar33']
WEIGHTS = [0.375, 0.375, 0.25]
CURRENT_SCORE = 0.6089151551541083
CANDIDATE_SCORE = 0.6133597454902429
HN_BUILDER_SHA = '6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
LOGVAR_SHA = 'c3744e12bd9172258215c6708bbdb76831e865a4e771a8838c14f03d233e7a4c'
BASE_SOLVER_SHA = '0067ec208ae8e659fad8bd615c14f1b97f967bb8a17388bda870440f0c64ae40'
STREAMING_SHA = '790c74fcd572218533ded9deebc79740448c5eb30780d3a2d618051c5e40a0c5'

SUBMISSION = '''"""Fixed 15-member, stateless Sinc/LogVar candidate; no inference-time fitting."""
from pathlib import Path
import numpy as np
import torch
from braindecode.models import SincShallowNet
from benchmark_utils.base_solver import CompetSolver

MODEL_KWARGS = __MODEL_KWARGS__
SEEDS = [33,34,35,36,37]
KINDS = ['headnorm33','kernel65','logvar33']
GROUP_WEIGHTS = [0.375,0.375,0.25]

class LogVariancePool2d(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x.unfold(-1,55,12).var(dim=-1,correction=0).clamp_min(1e-6).log()

class SincEnsemble(torch.nn.Module):
    def __init__(self, payload, device):
        super().__init__()
        if (payload['format'] != 'sinc-logvar-blend-v1' or
            payload['seeds'] != SEEDS or payload['kinds'] != KINDS or
            payload['group_weights'] != GROUP_WEIGHTS or len(payload['members']) != 15):
            raise ValueError('Unexpected fixed ensemble recipe.')
        self.models = torch.nn.ModuleList()
        order = [(kind,seed) for kind in KINDS for seed in SEEDS]
        for member,(kind,seed) in zip(payload['members'],order):
            kwargs = dict(MODEL_KWARGS,time_filter_len=65 if kind=='kernel65' else 33)
            if member['kind'] != kind or member['seed'] != seed or member['model_kwargs'] != kwargs:
                raise ValueError('Member identity or architecture differs.')
            net = SincShallowNet(**kwargs)
            if kind == 'logvar33':
                block = net.temporal_aggregation
                if not isinstance(block[1],torch.nn.ELU) or not isinstance(block[2],torch.nn.AvgPool2d):
                    raise ValueError('Unexpected Sinc aggregation implementation.')
                block[1] = torch.nn.Identity()
                block[2] = LogVariancePool2d()
            for layer in net.modules():
                if isinstance(layer,torch.nn.BatchNorm2d):
                    layer.momentum = .99
            net.load_state_dict(member['state_dict'],strict=True)
            self.models.append(net)
        self.to(device).eval()

    def reset_state(self):
        self.eval()

    @torch.inference_mode()
    def predict_components(self, X):
        X = torch.as_tensor(X,dtype=torch.float32,device=next(self.parameters()).device)
        if X.ndim != 3 or tuple(X.shape[1:]) != (41,480) or len(X)==0:
            raise ValueError('Expected nonempty (B,41,480) input.')
        if not bool(torch.isfinite(X).all()):
            raise ValueError('Nonfinite EEG input.')
        self.eval()
        rows=[]
        for row in X.split(1):
            rows.append(np.concatenate([net(row).softmax(1).cpu().numpy() for net in self.models],axis=0))
        return np.stack(rows)

    @staticmethod
    def combine(components):
        # Keep the reviewed float32 arithmetic and the fixed group weights.
        return np.stack([.375*row[:5].mean(0)+.375*row[5:10].mean(0)+.25*row[10:15].mean(0)
                         for row in components])

    def predict_proba(self, X):
        p = self.combine(self.predict_components(X))
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite output.')
        return p

    def predict(self, X):
        return self.predict_proba(X).argmax(1).astype(np.int64)

class Solver(CompetSolver):
    name = 'Sinc15-HN33-K65-LogVar-375-375-250-split1-v1'
    requirements = ['pip::braindecode==2.0.0']
    def load_model(self, meta):
        if int(meta['n_chans'])!=41 or int(meta['n_times'])!=480 or abs(float(meta['sfreq'])-120.)>1e-6:
            raise ValueError('Expected official 41-channel, 4-second, 120-Hz windows.')
        if int(meta.get('n_classes',meta.get('n_outputs',3)))!=3:
            raise ValueError('Expected MI/subtraction/word classes.')
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        payload=torch.load(Path(meta['submission_dir'])/'weights.pt',map_location='cpu',weights_only=True)
        return SincEnsemble(payload,meta.get('device','cpu'))
'''


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def load_checked(name, path, digest):
    require(sha(path) == digest, f'Archived implementation changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies(root):
    hn = load_checked('blend_hn_reference', root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py', HN_BUILDER_SHA)
    builder, experiment, base = hn.dependencies(root)
    logvar = load_checked('blend_logvar_reference', root/'sinc-logvariance-v1/sinc_logvariance_v1.py', LOGVAR_SHA)
    return hn, builder, experiment, base, logvar


def source(builder):
    return SUBMISSION.replace('__MODEL_KWARGS__', repr(builder.MODEL))


def weights_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def audit(root, output, refs):
    hn, builder, experiment, base, logvar = refs
    # The original builder checks every stock checkpoint, config and prediction.
    with contextlib.redirect_stdout(io.StringIO()):
        _, records, receipt, _, _ = hn.audit(
            root, output/'current_reference_recheck', builder, experiment, base)
    print('Current Sinc checkpoint provenance verified. No training.',flush=True)
    payloads, provenance = {}, []
    for split in (1,2,3):
        split_receipt = read_json(root/'sinc-screen-v1'/f'split{split}_data.json')
        members, log_predictions = [], []
        for kind in KINDS:
            folder_name = {'headnorm33':'sinc-headnorm-v1', 'kernel65':'sinc-targeted-tuning-v1/kernel65',
                           'logvar33':'sinc-logvariance-v1'}[kind]
            for seed in SEEDS:
                folder = root/folder_name/f'split{split}_seed{seed}'
                config, done, score = [read_json(folder/f'{n}.json') for n in ('config','DONE','score')]
                require(config['split']==split and config['seed']==seed, 'Wrong member identity.')
                require(config['data_digest']==base.digest_json(split_receipt), 'Training receipt mismatch.')
                require(done['fingerprint']==base.digest_json(config), 'Training configuration mismatch.')
                checkpoint = folder/'epoch_050.pt'
                require(sha(checkpoint)==done['weights_sha256'], 'Checkpoint hash mismatch.')
                saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
                require(saved['seed']==seed and saved['epoch']==50 and score['epoch']==50, 'Wrong checkpoint seed/epoch.')
                require(saved['fingerprint']==done['fingerprint'], 'Wrong checkpoint fingerprint.')
                require(saved['model_kwargs']==config['model_kwargs'], 'Wrong checkpoint architecture.')
                if kind == 'logvar33':
                    require(config['protocol']==logvar.PROTOCOL and config['architecture']==logvar.ARCHITECTURE,
                            'LogVar training recipe changed.')
                    require(config['script_sha256']==LOGVAR_SHA, 'Wrong LogVar implementation.')
                    require(config['model_kwargs']==builder.MODEL, 'Unexpected LogVar dimensions.')
                    require(done['training_windows']==split_receipt['train_windows'], 'Wrong training cohort size.')
                    deploy = folder/'deploy_weights.pt'
                    require(sha(deploy)==score['deploy_sha256'], 'LogVar export changed.')
                    bundle = torch.load(deploy,map_location='cpu',weights_only=True)
                    require(bundle['model_kind']==logvar.MODEL_KIND and bundle['architecture']==logvar.ARCHITECTURE,
                            'LogVar weights must use the LogVar function, not stock Sinc.')
                    require(bundle['fingerprint']==done['fingerprint'] and bundle['split']==split and bundle['seed']==seed,
                            'LogVar export identity differs.')
                    require(weights_equal(bundle['state_dict'],saved['model']), 'LogVar export tensors differ.')
                    prediction = folder/'validation_predictions.npz'
                    require(sha(prediction)==score['predictions_sha256'], 'LogVar predictions changed.')
                    p = base.load_npz(prediction)
                    for key, reference in [('target',records[split]['y']),('groups',records[split]['groups']),
                                           ('subject',records[split]['subject']),('stream',records[split]['stream'])]:
                        np.testing.assert_array_equal(p[key],reference)
                    require(p['probability'].shape==(len(records[split]['y']),3), 'Wrong probability dimensions.')
                    require(np.isfinite(p['probability']).all() and (p['probability']>=0).all(), 'Invalid probabilities.')
                    np.testing.assert_allclose(p['probability'].sum(1),1.,atol=1e-6)
                    log_predictions.append(p['probability'])
                members.append(dict(kind=kind,seed=seed,model_kwargs=config['model_kwargs'],state_dict=saved['model']))
                provenance.append(dict(split=split,kind=kind,seed=seed,checkpoint_sha256=sha(checkpoint),
                    prediction_sha256=sha(folder/'validation_predictions.npz'),training_config=config,
                    training_seconds=done.get('training_seconds')))
        records[split]['logvar'] = np.stack(log_predictions)
        payloads[split] = dict(format='sinc-logvar-blend-v1',seeds=SEEDS,kinds=KINDS,group_weights=WEIGHTS,members=members)
    metric = base.official_metrics(root)
    pooled_current, pooled_candidate, split_rows, pair_rows, cell_rows = [], [], [], [], []
    for split,r in records.items():
        short, long, lv = r['new'], r['long'], r['logvar']
        current = (short.mean(0)+long.mean(0))*.5
        proposed = .375*short.mean(0)+.375*long.mean(0)+.25*lv.mean(0)
        r['candidate'] = proposed
        r['components'] = np.concatenate([short,long,lv],axis=0).transpose(1,0,2)
        old = base.cells(metric,r['y'],current,r['groups'])
        new = base.cells(metric,r['y'],proposed,r['groups'])
        pooled_current.extend(old); pooled_candidate.extend(new)
        split_rows.append(dict(split=split,cells=len(old),current=float(old.mean()),candidate=float(new.mean()),
                               gain_pp=float(100*(new-old).mean())))
        for key,a,b in zip(np.unique(r['groups'],axis=0),old,new):
            cell_rows.append(dict(split=split,subject=key[0],session=key[1],interface=key[2],
                                  current=float(a),candidate=float(b),gain_pp=float(100*(b-a))))
        for seed,a,b,c in zip(SEEDS,short,long,lv):
            old_pair = base.cells(metric,r['y'],(a+b)*.5,r['groups'])
            new_pair = base.cells(metric,r['y'],.375*a+.375*b+.25*c,r['groups'])
            pair_rows.append(dict(split=split,seed=seed,current=float(old_pair.mean()),candidate=float(new_pair.mean()),
                                  gain_pp=float(100*(new_pair-old_pair).mean())))
    a,b = float(np.mean(pooled_current)),float(np.mean(pooled_candidate))
    require(abs(a-CURRENT_SCORE)<1e-12 and abs(b-CANDIDATE_SCORE)<1e-12, 'Previously reviewed scores do not reproduce.')
    gain = 100*(b-a)
    gate_passed = gain>=.5 and sum(r['gain_pp']>0 for r in split_rows)>=2 and min(r['gain_pp'] for r in split_rows)>=-2
    decision = dict(status='EXPLORATORY_CANDIDATE_BELOW_ADVANCEMENT_THRESHOLD',current=a,candidate=b,gain_pp=gain,
        group_weights=dict(zip(KINDS,WEIGHTS)),splits=split_rows,performance_gate_passed=gate_passed,
        required_gain_pp=.5,current_default_unchanged=True,weight_search_in_builder=False,new_training_runs=0,
        previously_checked_candidates=['short25_long75','short75_long25','current75_logvar25'],
        selection_context='Chosen for technical review after three fixed combinations on reused development participants.',
        limitations='Exploratory local validation only. Related splits/seeds are not independent cohorts. '
                    'This technical package check cannot establish hidden-test improvement.',
        sealed_score=None,uploaded=False)
    for filename,rows in [('split_summary.csv',split_rows),('paired_runs.csv',pair_rows),('cell_scores.csv',cell_rows)]:
        with (output/filename).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(output/'decision.json',decision)
    write_json(output/'verified_inputs.json',provenance)
    return payloads,records,receipt,decision,provenance


def class_namespace(builder):
    tree = ast.parse(source(builder))
    tree.body = [n for n in tree.body if not (
        isinstance(n,ast.ImportFrom) and n.module=='benchmark_utils.base_solver'
        or isinstance(n,ast.ClassDef) and n.name=='Solver')]
    ns={};exec(compile(tree,'sinc_logvar_export','exec'),ns)
    return ns


def self_test(payload, refs):
    _,builder,_,_,logvar=refs
    ns=class_namespace(builder)
    x=np.random.default_rng(91).normal(0,10,(3,41,480)).astype(np.float32)
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        model=ns['SincEnsemble'](payload,device)
        require(sum(p.numel() for p in model.parameters())==146925,'Wrong total parameter count.')
        reference=[]
        for member in payload['members']:
            net=(logvar.make_model(**member['model_kwargs']) if member['kind']=='logvar33'
                 else builder.SincShallowNet(**member['model_kwargs']))
            net.load_state_dict(member['state_dict'],strict=True);net.to(device).eval()
            with torch.inference_mode():
                reference.append(np.concatenate([net(torch.as_tensor(row[None],device=device)).softmax(1).cpu().numpy() for row in x]))
            del net
        reference=np.stack(reference).transpose(1,0,2)
        before=builder.state_hash(model)
        actual=model.predict_components(x)
        np.testing.assert_allclose(actual,reference,rtol=0,atol=0)
        expected=.375*reference[:,:5].mean(1)+.375*reference[:,5:10].mean(1)+.25*reference[:,10:15].mean(1)
        np.testing.assert_array_equal(model.predict_proba(x),expected)
        clone=copy.deepcopy(model);clone.reset_state()
        np.testing.assert_array_equal(clone.predict(x),expected.argmax(1))
        np.testing.assert_array_equal(model.predict_proba(x[[2,0,1]]),expected[[2,0,1]])
        require(builder.state_hash(model)==before,'Model state changed during inference.')
        bad=copy.copy(payload);bad['group_weights']=[1/3]*3
        try:
            ns['SincEnsemble'](bad,device)
        except ValueError:
            pass
        else:
            raise RuntimeError('Incorrect group weights were accepted.')
        print(f'{device}: 15 actual checkpoints match independent original factories; fixed fusion/reset/order checks passed.',flush=True)
        del model,clone;gc.collect()
    print('SINC LOGVAR BLEND SELF-TEST PASSED (synthetic inputs; real-data replay still required).')


def load_raw(work, root, split, records, base):
    receipt=read_json(root/'sinc-screen-v1'/f'split{split}_data.json')
    file=work/'sinc-screen-v1/data'/f'split{split}_raw.npz'
    require(file.is_file(),f'Run inside your existing Ubuntu project; raw cache missing: {file}')
    require(sha(file)==receipt['cache_sha256'],'Raw window cache changed.')
    # Read validation arrays only; training/test arrays are not evaluated.
    with np.load(file,allow_pickle=False) as saved:
        data={k:saved[k] for k in ['val_x','val_y','val_subject','val_stream']}
    for k in ['y','subject','stream']:
        np.testing.assert_array_equal(data['val_'+k],records[k])
    require(data['val_x'].shape==(receipt['validation_windows'],41,480),'Unexpected validation data.')
    return data


def verify_streams(root, model, data, records, split):
    import pandas as pd
    from benchmark_utils.streaming import predict_streams,fresh_model
    from benchmark_utils.metrics import balanced_accuracy,group_scores
    meta=pd.read_csv(root/'online-ea-v1'/f'split{split}/val_metadata.csv')
    official_meta=pd.read_csv(root/'official-metric-check'/f'split{split}_window_metadata.csv')
    x=data['val_x'];groups=records['groups']
    require(len(meta)==len(x) and len(official_meta)==len(x),'Stream metadata length differs.')
    np.testing.assert_array_equal(meta.original_index.to_numpy(),np.arange(len(x)))
    for frame in (meta,official_meta):
        np.testing.assert_array_equal(frame.stream_id.to_numpy(),data['val_stream'])
        np.testing.assert_array_equal(frame.subject_id.to_numpy(),data['val_subject'])
        np.testing.assert_array_equal(frame.subject.astype(str).to_numpy(),groups[:,0])
        np.testing.assert_array_equal(frame.session.astype(str).to_numpy(),groups[:,1])
    np.testing.assert_array_equal(official_meta.interface.astype(str).to_numpy(),groups[:,2])
    keys=np.asarray(meta[['subject','session','run','task']].astype(str),dtype=str)
    _,record_ids=np.unique(keys,axis=0,return_inverse=True)
    _,contexts=np.unique(groups[:,2],return_inverse=True)
    order=np.lexsort((meta.onset.to_numpy(),record_ids,data['val_stream']))
    def loader():
        for start in range(0,len(order),64):
            idx=order[start:start+64]
            yield (torch.from_numpy(x[idx]).to('cuda'),torch.from_numpy(data['val_y'][idx]),
                   dict(stream_id=data['val_stream'][idx],record_id=record_ids[idx],
                        onset=meta.onset.to_numpy()[idx],context_id=contexts[idx]))
    y,pred,info=predict_streams(model,loader())
    np.testing.assert_array_equal(y,data['val_y'][order])
    np.testing.assert_array_equal(pred,records['candidate'].argmax(1)[order])
    score=float(group_scores(balanced_accuracy,y,pred,np.stack([info['stream_id'],info['context_id']],axis=1)).mean())
    reference=float(group_scores(balanced_accuracy,data['val_y'],records['candidate'].argmax(1),groups).mean())
    require(abs(score-reference)<1e-12,'Official stream score differs.')
    clone=fresh_model(model)
    np.testing.assert_array_equal(clone.predict(x[:2]),records['candidate'][:2].argmax(1))
    return score


def build(root, work, output, refs, payloads, records, receipt, decision, provenance):
    _,builder,_,base,_=refs
    require(torch.cuda.is_available(),'Run the final replay inside your existing CUDA-enabled Ubuntu environment.')
    official=root/'official-competition'
    require(sha(official/'benchmark_utils/base_solver.py')==BASE_SOLVER_SHA,'Local solver contract changed.')
    require(sha(official/'benchmark_utils/streaming.py')==STREAMING_SHA,'Local streaming implementation changed.')
    sys.path.insert(0,str(official))
    try:
        import benchopt
    except ImportError as error:
        raise RuntimeError('Use the existing Ubuntu environment where the submission load check passed; benchopt is required.') from error
    checks=[]
    old_report=read_json(root/'sinc-headnorm-package-v1/package_check.json')
    old_zip=root/'submissions'/Path(old_report['zip']).name
    require(sha(old_zip)==old_report['zip_sha256'],'Original submission archive differs.')
    with tempfile.TemporaryDirectory(prefix='sinc-logvar-blend-') as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        (stage/'submission.py').write_text(source(builder),encoding='utf-8')
        code=builder.import_file('fixed_logvar_candidate_submission',stage/'submission.py')
        for split in (1,2,3):
            torch.save(payloads[split],stage/'weights.pt')
            model=code.Solver().load_model(dict(submission_dir=stage,device='cuda',n_chans=41,n_times=480,sfreq=120.,n_classes=3))
            require(sum(p.numel() for p in model.parameters())==146925,'Wrong exported model count.')
            data=load_raw(work,root,split,records[split],base)
            before=builder.state_hash(model)
            start=time.perf_counter()
            components=np.concatenate([model.predict_components(data['val_x'][i:i+1]) for i in range(len(data['val_x']))])
            elapsed=time.perf_counter()-start
            np.testing.assert_allclose(components,records[split]['components'],rtol=1e-5,atol=1e-6)
            np.testing.assert_array_equal(components.argmax(2),records[split]['components'].argmax(2))
            p=model.combine(components)
            np.testing.assert_allclose(p,records[split]['candidate'],rtol=1e-5,atol=1e-6)
            np.testing.assert_array_equal(p.argmax(1),records[split]['candidate'].argmax(1))
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
            official_score=verify_streams(root,model,data,records[split],split)
            chosen=np.linspace(0,len(p)-1,9,dtype=int)
            np.testing.assert_allclose(model.predict_proba(data['val_x'][chosen[::-1]]),p[chosen[::-1]],rtol=0,atol=0)
            require(builder.state_hash(model)==before,'Model changed while predicting.')
            check=dict(split=split,validation_score=official_score,windows=len(p),members=15,
                       component_class_mismatches=0,ensemble_class_mismatches=0,
                       max_component_probability_difference=float(np.max(np.abs(components-records[split]['components']))),
                       official_stream_check_passed=True,copy_reset_check_passed=True,order_independent=True,
                       state_unchanged=True,local_inference_seconds=round(elapsed,3),total_parameters=146925)
            checks.append(check)
            print(f'Split {split}: {official_score:.4%}; all 15 members and official stream replay match.',flush=True)
            del model,data,components,p;gc.collect();torch.cuda.empty_cache()
        # Deployment is fixed to split 1. Never combine models across outer splits.
        torch.save(payloads[1],stage/'weights.pt')
        protocol=dict(version=NAME,deployment_split=1,members=15,parameters=146925,seeds=SEEDS,
            group_weights=dict(zip(KINDS,WEIGHTS)),data_receipt=receipt,
            input='current 4-second, 41-channel, 120-Hz microvolt window',class_order=['MI','subtraction','word'],
            checkpoint_selection='fixed epoch50 for all members',epochs=50,batch_size=64,optimizer='Adam',
            learning_rate=.001,weight_decay=0.,loss='unweighted CrossEntropyLoss',gradient_clip=1.,
            branches=dict(headnorm33='Sinc k33 ELU/average-pool; final classifier row norm <=1 during training',
                          kernel65='original Sinc k65 ELU/average-pool; no head projection',
                          logvar33='Sinc k33; Identity activation and log population-variance pool (55,12,epsilon1e-6)'),
            checkpoints=[p for p in provenance if p['split']==1],decision=decision,
            training_environment=read_json(root/'sinc-headnorm-v1/environment.json'),
            training_gpu='NVIDIA GeForce RTX 5070 Laptop GPU',
            selected_checkpoint_training_seconds=sum(p['training_seconds'] or 0. for p in provenance if p['split']==1),
            compute_note='Sum of recorded durations for the 15 selected training runs; excludes data preparation and earlier discarded research.',
            external_data=False,external_pretrained_weights=False,adaptation=False,retraining=False,
            raw_training_code_sources_included=True,uploaded=False,sealed_score=None)
        write_json(stage/'training_protocol.json',protocol)
        (stage/'method.md').write_text(
            '# Fixed Sinc + LogVar candidate\n\n'
            'Track 2 PROTEUS EEG-to-BCI. Public source: Dreyer et al., NEMAR nm000290, CC BY 4.0, '
            'via NeuralBench 0.4.0. This ZIP contains only split-1 models, trained on P01/P02/P03/P05/P06/P07. '
            'P08/P10 were development validation participants. P04/P09 were used in earlier unselected '
            'development experiments and are not claimed to be untouched holdouts. '
            'No hidden test data, external corpus, or pretrained weights are used by these models.\n\n'
            'Fifteen members: seeds 33-37 in each of head-constrained Sinc33, original Sinc65, and LogVar Sinc33. '
            'Within each branch take the mean softmax; combine with weights 0.375/0.375/0.25. '
            'LogVar replaces ELU with Identity and average pooling with log population variance: '
            'window55, stride12, correction0, epsilon1e-6. It is essential to use this function with those weights. '
            'All members trained for 50 fixed epochs, Adam0.001, batch64, plain CE, gradient clip1. '
            'Only the head-constrained branch projects final classifier rows to norm<=1. '
            'Details, per-member configs, hashes and recorded training time are in training_protocol.json.\n\n'
            'Inference is independent for every supplied (41,480) window; no future windows, labels, '
            'subject/session identities or test-time fitting. deepcopy/reset_state are supported. '
            'Three-class output order: MI, subtraction, word. No online downloads are required.\n\n'
            'Local aggregate 0.6133597454902429 versus current 0.6089151551541083 (+0.444459 pp), '
            'over three related development splits; only split1 is deployed. '
            'This is below the predeclared +0.5 pp advancement threshold. Technical packaging success is '
            'NOT evidence that this threshold passed or that hidden-test performance improves. '
            'The candidate was chosen after checking three fixed blends on reused validation participants. '
            'Other exploratory experiments predate it. No independent-test or significance claim is made.\n\n'
            'Training-source snapshots are included for reproducibility; they use public data and the '
            'archived configurations. Original development paths are provenance, not runtime dependencies. '
            'The existing submission is preserved and this builder never uploads a submission.\n',encoding='utf-8')
        sources=stage/'training_sources';sources.mkdir()
        for rel in ['sinc-screen-v1/sinc_screen_v1.py','sinc-confirm-v1/sinc_confirm_v1.py',
                    'sinc-full-public-v1/sinc_full_public_v1.py','sinc-data-expansion-check-v1/sinc_data_expansion_check_v1.py',
                    'sinc-targeted-tuning-v1/sinc_targeted_tuning_v1.py','sinc-logvariance-v1/sinc_logvariance_v1.py',
                    'sinc-headnorm-v1/sinc_headnorm_v1.py']:
            p=root/rel
            (sources/p.name).write_bytes(p.read_bytes())
        (sources/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        draft=Path(tmp)/'candidate.zip'
        with zipfile.ZipFile(draft,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob('*')):
                if p.is_file(): z.write(p,arcname=p.relative_to(stage).as_posix())
        extracted=Path(tmp)/'extracted'
        with zipfile.ZipFile(draft) as z:
            require(z.testzip() is None,'ZIP integrity failed.')
            require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist()),'Unsafe archive path.')
            require({'submission.py','weights.pt','training_protocol.json','method.md'}<=set(z.namelist()),'Missing package root files.')
            z.extractall(extracted)
        # Load the actual extracted archive and replay the same deployment rows.
        archive_code=builder.import_file('extracted_logvar_candidate_submission',extracted/'submission.py')
        archived=archive_code.Solver().load_model(dict(submission_dir=extracted,device='cuda',n_chans=41,n_times=480,sfreq=120.,n_classes=3))
        data=load_raw(work,root,1,records[1],base)
        replay=archived.predict_proba(data['val_x'])
        np.testing.assert_allclose(replay,records[1]['candidate'],rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(replay.argmax(1),records[1]['candidate'].argmax(1))
        require(sha(old_zip)==old_report['zip_sha256'],'Original submission was changed.')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        archive=root/'submissions'/f'sinc15-hn33-k65-logvar25-split1-{stamp}.zip'
        with archive.open('xb') as stream: stream.write(draft.read_bytes())
        report=dict(status='SINC_LOGVAR_BLEND_PACKAGE_CHECK_PASSED',zip=str(archive),zip_sha256=sha(archive),
            zip_bytes=archive.stat().st_size,split_checks=checks,extracted_archive_replay_passed=True,
            development_score=decision['candidate'],previous_development_score=decision['current'],
            gain_pp=decision['gain_pp'],performance_gate_passed=decision['performance_gate_passed'],
            required_gain_pp=.5,default_candidate_unchanged=True,previous_zip=str(old_zip),previous_zip_preserved=True,
            deployment_split=1,members=15,group_weights=WEIGHTS,retraining=False,uploaded=False,sealed_score=None)
        write_json(output/'package_check.json',report)
        write_json(archive.with_name(archive.stem+'-check.json'),report)
    print(json.dumps(report,indent=2),flush=True)
    print('\nSINC LOGVAR BLEND PACKAGE CHECK PASSED')
    print(f'ZIP TO UPLOAD IF SELECTED: {archive}')
    print(f'REPORTS: {output}')
    print('EXPLORATORY: +0.444459 pp is below the +0.5 pp gate. Original default preserved. No upload performed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--work',type=Path,default=Path.home()/'neuroai-track2')
    parser.add_argument('--report-dir',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    refs=dependencies(args.root)
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix='sinc-logvar-blend-audit-') as tmp:
            payloads,_,_,decision,_=audit(args.root,Path(tmp),refs)
            self_test(payloads[1],refs)
            print(json.dumps(decision,indent=2))
        return
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    output=args.report_dir or args.root/NAME/stamp
    output.mkdir(parents=True,exist_ok=False)
    (output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    payloads,records,receipt,decision,provenance=audit(args.root,output,refs)
    print(f'FIXED LOCAL BLEND: {decision["current"]:.4%} -> {decision["candidate"]:.4%}; gate passed: {decision["performance_gate_passed"]}',flush=True)
    build(args.root,args.work,output,refs,payloads,records,receipt,decision,provenance)


if __name__=='__main__':
    main()
