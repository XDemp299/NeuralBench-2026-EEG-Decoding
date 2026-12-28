#!/usr/bin/env python3
"""One new Sinc feature aggregation, 3 participant splits x 5 paired seeds.

Reuse verified raw 41x480 windows and existing Sinc references. Replace ELU
and mean pooling with identity and log population variance (55 samples,
stride 12). Same trainable tensors, initialization, data, optimizer and epochs.
Compare both the five-model candidate and one fixed 15-model combination
against the current ten-model ensemble. No upload, download or test scoring.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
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
from braindecode.models import SincShallowNet

NAME = 'sinc-logvariance-v1'
SEEDS = (33, 34, 35, 36, 37)
HELPER_SHA = 'd193cd2370a9b96ca925ff64fdc5234a550e23788fcee7fbaa08e4e57a35d128'
MODEL_KIND = 'SincLogVarianceV1'
ARCHITECTURE = dict(kind=MODEL_KIND, activation='identity', pooling='log_population_variance',
                    pool_size=55, pool_stride=12, variance_correction=0, epsilon=1e-6)
PROTOCOL = dict(
    version=NAME, architecture=ARCHITECTURE, splits=[1, 2, 3], seeds=list(SEEDS),
    epochs=50, optimizer='Adam', learning_rate=.001, weight_decay=0., batch_size=64,
    loss='CrossEntropyLoss', class_weights=False, label_smoothing=0., gradient_clip=1.,
    checkpoint_selection='fixed final epoch 50', early_stopping=False,
    initialization='exact paired Sinc-33 initial state and RNG', trainable_parameters=9795,
    primary_reference='current kernel33_5 + kernel65_5, fixed 50:50 probability mean',
    architecture_control='new individual model versus original kernel33 at the same split/seed',
    deployment_candidates=['logvar5_only', 'equal_three_groups_15'],
    combined_weights=dict(kernel33=1/3, kernel65=1/3, logvar=1/3), weight_search=False,
    gate=dict(min_gain_pp=.5, min_positive_splits=2, min_worst_split_pp=-2.,
              paired_cell_weighted_gain_positive=True),
    input='official raw 4-second, 41-channel, 120-Hz microvolt windows; original six-person training splits',
    external_data=False, pretraining=False, public_test_scoring=False, sealed_data_access=False,
    interpretation='Development screening on repeatedly used participants, not an independent test. '
                   '15 pairs are related. The combined candidate uses 15 members versus 10.',
    provenance='Variance aggregation inspired by FBCNet, https://arxiv.org/abs/2104.01233; '
               'this is a Sinc modification, not a reproduction of FBCNet.',
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class LogVariancePool2d(torch.nn.Module):
    """Stable local population variance along time; no learned state or labels."""
    def __init__(self, size=55, stride=12, epsilon=1e-6):
        super().__init__()
        require(size >= 2 and stride > 0 and epsilon > 0, 'Invalid variance pooling parameters.')
        self.size, self.stride, self.epsilon = int(size), int(stride), float(epsilon)

    def forward(self, x):
        windows = x.unfold(-1, self.size, self.stride)
        variance = windows.var(dim=-1, correction=0)
        return variance.clamp_min(self.epsilon).log()

    def extra_repr(self):
        return f'size={self.size}, stride={self.stride}, epsilon={self.epsilon}, correction=0'


def make_model(**kwargs):
    require(kwargs['time_filter_len'] == 33, 'This experiment fixes the Sinc kernel to 33.')
    require(kwargs['pool_size'] == 55 and kwargs['pool_stride'] == 12, 'Pooling support changed.')
    model = SincShallowNet(**kwargs)
    block = model.temporal_aggregation
    require(isinstance(block[1], torch.nn.ELU) and isinstance(block[2], torch.nn.AvgPool2d),
            'Installed Sinc aggregation architecture differs.')
    # These two operations have no trainable weights or buffers. All learned
    # parameters, their initial values, feature dimensions and RNG draws match.
    block[1] = torch.nn.Identity()
    block[2] = LogVariancePool2d(**dict(size=55, stride=12, epsilon=1e-6))
    require(sum(p.numel() for p in model.parameters()) == 9795, 'Unexpected parameter count.')
    return model


def model_from_bundle(bundle, device='cpu'):
    require(bundle['model_kind'] == MODEL_KIND and bundle['architecture'] == ARCHITECTURE,
            'Wrong model format: stock Sinc would load these tensors but implement a different function.')
    model = make_model(**bundle['model_kwargs']).to(device).eval()
    model.load_state_dict(bundle['state_dict'], strict=True)
    return model


def dependencies(root):
    path = root/'sinc-data-expansion-check-v1/sinc_data_expansion_check_v1.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_SHA, 'Archived helper changed.')
    spec = importlib.util.spec_from_file_location('logvar_verified_helpers', path)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    base = helper.load_module('logvar_original', root/'sinc-screen-v1/sinc_screen_v1.py', helper.SCREEN_SHA)
    trainer = helper.load_module('logvar_trainer', root/'sinc-full-public-v1/sinc_full_public_v1.py', helper.FULL_SHA)
    require(base.MODEL == trainer.MODEL, 'Archived model configurations differ.')
    trainer.SincShallowNet = make_model
    return helper, base, trainer


def initialization_check(base, seed, expected=None):
    base.seed_all(seed)
    old = base.SincShallowNet(**base.MODEL)
    old_hash = base.state_hash(old)
    rng = torch.get_rng_state().clone()
    if expected is not None:
        require(old_hash == expected, 'Original paired initialization changed.')
    base.seed_all(seed)
    new = make_model(**base.MODEL)
    require(base.state_hash(new) == old_hash, 'Candidate initial parameters or buffers differ.')
    require(torch.equal(rng, torch.get_rng_state()), 'Candidate consumes extra random draws.')
    return dict(seed=seed, state_sha256=old_hash, parameters=9795,
                identical_initial_state=True, identical_initial_rng=True)


def previous_predictions(helper, base, root, split, seed, data, groups, receipt):
    old, initial = helper.old_prediction(base, root, split, seed, data, groups)
    folder = root/'sinc-targeted-tuning-v1/kernel65'/f'split{split}_seed{seed}'
    cfg, done, score = [base.read_json(folder/f'{n}.json') for n in ('config', 'DONE', 'score')]
    require(cfg['split'] == split and cfg['seed'] == seed and cfg['candidate'] == 'kernel65', 'Wrong reference member.')
    require(cfg['data_digest'] == receipt and cfg['bn_momentum'] == .99, 'Reference data or BN differs.')
    require(cfg['model_kwargs'] == dict(base.MODEL, time_filter_len=65), 'Reference architecture differs.')
    require(done['fingerprint'] == base.digest_json(cfg), 'Reference configuration changed.')
    require(base.digest_file(Path(score['checkpoint'])) == done['weights_sha256'], 'Reference checkpoint changed.')
    require(score['epoch'] == 50, 'Reference is not final epoch 50.')
    p = base.load_npz(folder/'validation_predictions.npz')
    for key, value in [('target', data['val_y']), ('groups', groups),
                       ('subject', data['val_subject']), ('stream', data['val_stream'])]:
        np.testing.assert_array_equal(p[key], value)
    audit = base.read_json(root/'sinc-multiscale-check-v1/decision.json')
    refs = [v for v in audit['prediction_inputs'] if v['split'] == split and v['seed'] == seed]
    require(len(refs) == 1, 'Missing reviewed reference.')
    require(base.digest_file(folder/'validation_predictions.npz') == refs[0]['kernel65_sha256'],
            'Long-kernel reference predictions differ from the reviewed package.')
    return old, p['probability'], initial


def summarize(base, metric, output, records, expected_current):
    split_rows, pair_rows, cell_rows, decisions = [], [], [], []
    for name in ('logvar5_only', 'equal_three_groups_15'):
        old_cells, new_cells, weighted_pairs = [], [], []
        for split in (1, 2, 3):
            r = records[split]
            a, b, v = r['short'], r['long'], r['new']
            current_probability = (a.mean(0)+b.mean(0))*.5
            candidate_probability = v.mean(0) if name == 'logvar5_only' else (a.mean(0)+b.mean(0)+v.mean(0))/3
            current = base.cells(metric, r['y'], current_probability, r['groups'])
            candidate = base.cells(metric, r['y'], candidate_probability, r['groups'])
            old_cells.extend(current.tolist()); new_cells.extend(candidate.tolist())
            split_rows.append(dict(candidate=name, split=split, cells=len(current),
                                   current=float(current.mean()), proposed=float(candidate.mean()),
                                   gain_pp=float(100*(candidate-current).mean())))
            for key, old, new in zip(np.unique(r['groups'], axis=0), current, candidate):
                cell_rows.append(dict(candidate=name, split=split, subject=key[0], session=key[1],
                                      interface=key[2], current=float(old), proposed=float(new),
                                      gain_pp=float(100*(new-old))))
            for seed, pi, pj, pv in zip(SEEDS, a, b, v):
                old = base.cells(metric, r['y'], (pi+pj)*.5, r['groups'])
                newp = pv if name == 'logvar5_only' else (pi+pj+pv)/3
                new = base.cells(metric, r['y'], newp, r['groups'])
                weighted_pairs.extend((100*(new-old)).tolist())
                pair_rows.append(dict(candidate=name, split=split, seed=seed,
                                      current=float(old.mean()), proposed=float(new.mean()),
                                      gain_pp=float(100*(new-old).mean())))
        require(abs(float(np.mean(old_cells))-expected_current) < 1e-10, 'Current baseline failed reproduction.')
        rows = [r for r in split_rows if r['candidate'] == name]
        gain = float(100*(np.mean(new_cells)-np.mean(old_cells)))
        wins = sum(r['gain_pp'] > 0 for r in rows)
        worst = min(r['gain_pp'] for r in rows)
        paired = float(np.mean(weighted_pairs))
        decisions.append(dict(candidate=name, current=float(np.mean(old_cells)),
                              validation=float(np.mean(new_cells)), gain_pp=gain,
                              improved_splits=wins, worst_split_gain_pp=worst,
                              paired_cell_weighted_gain_pp=paired,
                              positive_pairs=sum(r['gain_pp']>0 for r in pair_rows if r['candidate']==name),
                              passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0)))
    # Same-size control answers whether the new aggregation helped its matched
    # original single model. It is not the deployment-selection criterion.
    control = []
    for split in (1,2,3):
        r = records[split]
        for seed, oldp, newp in zip(SEEDS,r['short'],r['new']):
            old = base.cells(metric,r['y'],oldp,r['groups'])
            new = base.cells(metric,r['y'],newp,r['groups'])
            control.append(dict(split=split,seed=seed,original=float(old.mean()),
                                logvar=float(new.mean()),gain_pp=float(100*(new-old).mean())))
    eligible = [d for d in decisions if d['passes_gate']]
    decision = dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_CURRENT_MULTISCALE',
                    preferred=max(eligible,key=lambda d:d['validation'])['candidate'] if eligible else 'current_multiscale10',
                    candidates=decisions, new_training_runs=15, reused_reference_runs=30,
                    limitations=PROTOCOL['interpretation'], sealed_score=None, uploaded=False)
    for file, rows in [('split_summary.csv',split_rows),('paired_runs.csv',pair_rows),
                       ('cell_scores.csv',cell_rows),('architecture_control_pairs.csv',control)]:
        pd.DataFrame(rows).to_csv(output/file,index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(split_rows).to_string(index=False),flush=True)
    print(json.dumps(decision,indent=2),flush=True)
    return decision


def run(root):
    helper, base, trainer = dependencies(root)
    require(torch.cuda.is_available(), 'Activate the existing CUDA-enabled Ubuntu environment.')
    base.configure_torch()
    expected = base.read_json(root/'sinc-confirm-v1/environment.json')
    environment = dict(torch=str(torch.__version__), numpy=np.__version__,
                       braindecode=importlib.metadata.version('braindecode'),
                       model_source_sha256=base.digest_file(Path(inspect.getfile(SincShallowNet))))
    for key, value in environment.items():
        require(value == expected[key], f'Training environment changed: {key}')
    metric = base.official_metrics(root)
    require(base.digest_file(root/'official-competition/benchmark_utils/metrics.py') == expected['metric_sha256'],
            'Official metric changed.')
    reference_decision = base.read_json(root/'sinc-multiscale-check-v1/decision.json')
    current_score = reference_decision['multiscale']
    home = Path.home()/'neuroai-track2'
    work, output = home/NAME, root/NAME
    work.mkdir(parents=True,exist_ok=True); output.mkdir(parents=True,exist_ok=True)
    script_sha = base.digest_file(Path(__file__))
    base.lock_json(output/'protocol.json',PROTOCOL)
    base.lock_json(output/'environment.json',environment)
    base.lock_json(output/'source_identity.json',dict(script_sha256=script_sha,
                   helper_sha256=HELPER_SHA, trainer_sha256=helper.FULL_SHA,
                   current_reference_sha256=base.digest_file(root/'sinc-multiscale-check-v1/decision.json')))
    if Path(__file__).resolve() != (output/Path(__file__).name).resolve():
        shutil.copyfile(__file__,output/Path(__file__).name)
    records = {}
    for split in (1,2,3):
        data, _, groups, _, data_digest = base.prepare_split(root,home/'sinc-screen-v1',output,split)
        short, long, new = [], [], []
        for seed in SEEDS:
            oldp, longp, initial = previous_predictions(helper,base,root,split,seed,data,groups,data_digest)
            short.append(oldp); long.append(longp)
            check = initialization_check(base,seed,initial)
            base.lock_json(output/f'initialization_seed{seed}.json',check)
            tag = f'split{split}_seed{seed}'
            report, folder = output/tag, work/tag
            config = dict(protocol=PROTOCOL, split=split, seed=seed, data_digest=data_digest,
                          model_kwargs=base.MODEL, architecture=ARCHITECTURE, environment=environment,
                          script_sha256=script_sha, trainer_sha256=helper.FULL_SHA)
            base.lock_json(report/'config.json',config)
            fit = trainer.fit_seed(data['train_x'],data['train_y'].astype(np.int64),seed,
                                   folder,report,base.digest_json(config),
                                   expected_initial_hash=check['state_sha256'])
            saved = torch.load(fit['checkpoint'],map_location='cpu',weights_only=True)
            require(saved['epoch']==50 and saved['fingerprint']==base.digest_json(config),'Wrong trained checkpoint.')
            bundle = dict(model_kind=MODEL_KIND,architecture=ARCHITECTURE,model_kwargs=base.MODEL,
                          state_dict=saved['model'],epoch=50,seed=seed,split=split,
                          fingerprint=saved['fingerprint'],implementation_sha256=script_sha)
            # A custom-format export prevents accidentally treating these weights
            # as stock Sinc: the changed pooling has no tensors in state_dict.
            trainer.save_torch(report/'deploy_weights.pt',bundle)
            model = model_from_bundle(torch.load(report/'deploy_weights.pt',map_location='cpu',weights_only=True),'cuda')
            before = base.state_hash(model)
            probability = base.predict(model,data['val_x'],'cuda',1)
            require(base.state_hash(model)==before,'Validation changed model state.')
            pred_path = report/'validation_predictions.npz'
            base.save_npz(pred_path,probability=probability,target=data['val_y'],groups=groups,
                          stream=data['val_stream'],subject=data['val_subject'])
            new.append(probability)
            score = float(base.cells(metric,data['val_y'],probability,groups).mean())
            old_score = float(base.cells(metric,data['val_y'],oldp,groups).mean())
            base.write_json(report/'score.json',dict(validation=score,paired_original=old_score,
                            gain_vs_original_pp=100*(score-old_score),epoch=50,checkpoint=fit['checkpoint'],
                            deploy_weights=str(report/'deploy_weights.pt'),
                            deploy_sha256=base.digest_file(report/'deploy_weights.pt'),
                            predictions_sha256=base.digest_file(pred_path),model_state_unchanged=True))
            print(f'LOGVAR split{split} seed{seed}: original={old_score:.3%}, new={score:.3%}',flush=True)
            del model,saved,bundle
            gc.collect(); torch.cuda.empty_cache()
        records[split] = dict(y=data['val_y'],groups=groups,short=np.stack(short),long=np.stack(long),new=np.stack(new))
        del data
        gc.collect()
    summarize(base,metric,output,records,current_score)
    print('\nALL 15 SINC LOGVAR RUNS COMPLETE')
    print(f'REPORTS: {output}')
    print('Existing checkpoints and submission ZIPs preserved. No upload performed.')


def self_test(root):
    helper,base,trainer = dependencies(root)
    base.configure_torch()
    x = torch.randn(2,3,1,17,dtype=torch.float64,requires_grad=True)
    pool = LogVariancePool2d(size=5,stride=3)
    actual = pool(x)
    reference = torch.stack([(x[...,i:i+5]-x[...,i:i+5].mean(-1,keepdim=True)).square().mean(-1)
                             for i in range(0,13,3)],dim=-1).clamp_min(1e-6).log()
    torch.testing.assert_close(actual,reference)
    torch.testing.assert_close(pool(x+7),actual)
    torch.testing.assert_close(pool(2*x),actual+np.log(4))
    require(torch.autograd.gradcheck(pool,(x,)),'Variance gradient check failed.')
    require(torch.isfinite(pool(torch.zeros_like(x))).all(),'Constant input caused nonfinite output.')
    for seed in SEEDS: initialization_check(base,seed)
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        base.seed_all(33)
        model=make_model(**base.MODEL).to(device).eval()
        sample=torch.randn(3,41,480,device=device)*10
        with torch.inference_mode(): expected=model(sample)
        require(expected.shape==(3,3) and torch.isfinite(expected).all(),'Invalid model output.')
        before=base.state_hash(model)
        bundle=dict(model_kind=MODEL_KIND,architecture=ARCHITECTURE,model_kwargs=base.MODEL,state_dict=model.state_dict())
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'deploy.pt';torch.save(bundle,file)
            restored=model_from_bundle(torch.load(file,map_location='cpu',weights_only=True),device)
            with torch.inference_mode(): torch.testing.assert_close(restored(sample),expected,rtol=0,atol=0)
        require(base.state_hash(model)==before,'Inference changed state.')
        model.train(); model(sample).square().mean().backward()
        require(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),'Invalid gradient.')
        print(f'{device}: forward/backward, custom export and identical state checks passed')
    # Verify exact resumability with the new operation, on synthetic EEG only.
    rng=np.random.default_rng(18)
    tx=rng.normal(0,10,(67,41,480)).astype(np.float32)
    ty=(np.arange(67)%3).astype(np.int64)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        full=trainer.fit_seed(tx,ty,33,folder/'full',folder/'full-report','self-test',device=device,epochs=2)
        trainer.fit_seed(tx,ty,33,folder/'resume',folder/'resume-report','self-test',device=device,epochs=2,stop_after=1)
        resumed=trainer.fit_seed(tx,ty,33,folder/'resume',folder/'resume-report','self-test',device=device,epochs=2)
        require(full['final_state_sha256']==resumed['final_state_sha256'],'Interrupted training did not reproduce the continuous run.')
    print('SINC LOGVAR SELF-TEST PASSED (synthetic data, not an experimental score)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test(args.root)
    else: run(args.root)


if __name__=='__main__':
    main()
