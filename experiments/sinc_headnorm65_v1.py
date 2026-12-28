#!/usr/bin/env python3
"""Complete a paired 2x2 classifier-constraint experiment with 15 new Sinc-65 runs.

Train only the missing constrained kernel65 members. Reuse all original and
constrained kernel33 controls. Every evaluated ensemble has ten members,
equal weights and the same validation windows. No test scoring or upload.
"""
import argparse
import contextlib
import gc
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

NAME = 'sinc-headnorm65-v1'
PACKAGE_HELPER_SHA = '6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
SEEDS = (33, 34, 35, 36, 37)
COMBINATIONS = {
    'no_constraint': ('short', 'long'),
    'short_only_current': ('hn_short', 'long'),
    'long_only': ('short', 'hn_long'),
    'both': ('hn_short', 'hn_long'),
}
NEW_CANDIDATES = ('long_only', 'both')
PROTOCOL = dict(
    version=NAME, seeds=list(SEEDS), splits=[1, 2, 3], epochs=50, batch_size=64,
    model='stock SincShallowNet kernel65; ELU and average pooling', parameters_per_member=9795,
    optimizer='Adam', learning_rate=.001, weight_decay=0., loss='CrossEntropyLoss',
    gradient_clip=1., classifier_row_l2_max=1.,
    projection='after optimizer step, final_layer.weight only; bias and other layers unchanged',
    initialization='same as original kernel65 seed; no initial projection',
    checkpoint_selection='fixed epoch50', early_stopping=False, normalization_change=False,
    data_change=False, test_scoring=False, external_data=False, pretraining=False,
    ensemble_members=10, aggregation='mean of five within each length, then 50:50',
    combinations={k:list(v) for k,v in COMBINATIONS.items()}, weight_search=False,
    new_training_runs=15, reused_control_runs=45,
    primary_comparison='both versus short_only_current: add long-branch constraint',
    secondary_comparison='long_only versus no_constraint: isolate long-branch constraint',
    deployment_reference='short_only_current, verified current best',
    gate=dict(min_gain_over_current_pp=.5, min_improved_splits=2, min_worst_split_gain_pp=-2.,
              paired_cell_weighted_gain_positive=True),
    limitations='Previously used development participants; related pairs, not 15 independent cohorts. '
                'Gate is a screening convention, not a significance test. No sealed-score guarantee.',
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dependencies(root):
    import hashlib
    file = root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py'
    require(hashlib.sha256(file.read_bytes()).hexdigest() == PACKAGE_HELPER_SHA, 'Archived package helper changed.')
    spec = importlib.util.spec_from_file_location('hn65_verified_package', file)
    package = importlib.util.module_from_spec(spec); sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    builder, head, _ = package.dependencies(root)
    _, _, base, trainer = head.dependencies(root)
    return package, builder, head, base, trainer


def long_view(base):
    # The original data/reference module remains unchanged.
    view = SimpleNamespace(**vars(base))
    view.MODEL = dict(base.MODEL, time_filter_len=65)
    def factory(**kwargs):
        net = base.SincShallowNet(**kwargs)
        layers = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        require(len(layers) == 2 and all(m.momentum == .99 for m in layers), 'Original BatchNorm recipe changed.')
        return net
    view.SincShallowNet = factory
    return view


def load_controls(root, report, package, builder, head, base):
    payload, records, _, selected, _ = package.audit(root, report, builder, head, base)
    del payload
    checked = base.read_json(root/'sinc-headnorm-package-v1/package_check.json')
    require(checked['status'] == 'SINC_HEADNORM_PACKAGE_CHECK_PASSED', 'Current package was not checked.')
    require(checked['official_stream_check_passed'] and checked['predicted_class_mismatches'] == 0,
            'Current package failed streaming equivalence.')
    require(abs(checked['development_score']-selected['validation']) < 1e-12, 'Current score differs.')
    require(base.digest_file(root/'submissions'/Path(checked['zip']).name) == checked['zip_sha256'],
            'Current verified ZIP changed.')
    for r in records.values():
        r['hn_short'] = r.pop('new')
    return records, selected['validation']


def summarize(base, metric, report, records, current_score):
    rows, cells_rows, pairs_rows, control_rows, effects = [], [], [], [], []
    totals = {k:[] for k in COMBINATIONS}
    paired_totals = {k:[] for k in COMBINATIONS}
    for split in (1, 2, 3):
        r = records[split]
        evaluated = {}
        for name, (a, b) in COMBINATIONS.items():
            probability = (r[a].mean(0)+r[b].mean(0))*.5
            evaluated[name] = base.cells(metric, r['y'], probability, r['groups'])
        current = evaluated['short_only_current']
        for name, values in evaluated.items():
            totals[name].extend(values.tolist())
            rows.append(dict(combination=name, split=split, cells=len(values), validation=float(values.mean()),
                             current=float(current.mean()), gain_vs_current_pp=float(100*(values-current).mean())))
            for key, old, new in zip(np.unique(r['groups'], axis=0), current, values):
                cells_rows.append(dict(combination=name, split=split, subject=key[0], session=key[1],
                                       interface=key[2], current=float(old), validation=float(new),
                                       gain_vs_current_pp=float(100*(new-old))))
            a, b = COMBINATIONS[name]
            for i, seed in enumerate(SEEDS):
                before = base.cells(metric, r['y'], (r['hn_short'][i]+r['long'][i])*.5, r['groups'])
                after = base.cells(metric, r['y'], (r[a][i]+r[b][i])*.5, r['groups'])
                changes = 100*(after-before)
                paired_totals[name].extend(changes.tolist())
                pairs_rows.append(dict(combination=name, split=split, seed=seed,
                                       current=float(before.mean()), validation=float(after.mean()),
                                       gain_vs_current_pp=float(changes.mean())))
        for i, seed in enumerate(SEEDS):
            old = base.cells(metric, r['y'], r['long'][i], r['groups'])
            new = base.cells(metric, r['y'], r['hn_long'][i], r['groups'])
            control_rows.append(dict(split=split, seed=seed, original_kernel65=float(old.mean()),
                                     constrained_kernel65=float(new.mean()), gain_pp=float(100*(new-old).mean())))
        a,b,c,d = (evaluated[k] for k in COMBINATIONS)
        effects.append(dict(split=split, cells=len(a), short_constraint_when_long_unconstrained_pp=float(100*(b-a).mean()),
                            long_constraint_when_short_unconstrained_pp=float(100*(c-a).mean()),
                            long_constraint_when_short_constrained_pp=float(100*(d-b).mean()),
                            short_constraint_when_long_constrained_pp=float(100*(d-c).mean()),
                            descriptive_interaction_pp=float(100*(d-b-c+a).mean())))
    means = {k:float(np.mean(v)) for k,v in totals.items()}
    require(abs(means['short_only_current']-current_score) < 1e-12, 'Current best did not reproduce.')
    candidates = []
    for name in NEW_CANDIDATES:
        subset = [r for r in rows if r['combination'] == name]
        gain = 100*(means[name]-current_score)
        wins = sum(r['gain_vs_current_pp'] > 0 for r in subset)
        worst = min(r['gain_vs_current_pp'] for r in subset)
        paired = float(np.mean(paired_totals[name]))
        candidates.append(dict(candidate=name, validation=means[name], current=current_score, gain_pp=gain,
                               improved_splits=wins, worst_split_gain_pp=worst, paired_cell_weighted_gain_pp=paired,
                               positive_pairs=sum(r['gain_vs_current_pp']>0 for r in pairs_rows if r['combination']==name),
                               passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2 and paired>0)))
    eligible = [r for r in candidates if r['passes_gate']]
    decision = dict(status='CANDIDATE_FOR_REVIEW' if eligible else 'KEEP_VERIFIED_HEADNORM33',
                    preferred=max(eligible,key=lambda v:v['validation'])['candidate'] if eligible else 'short_only_current',
                    highest_observed=max(means,key=means.get), combination_scores=means, candidates=candidates,
                    completed_new_runs=15, reused_control_runs=45, members_per_ensemble=10,
                    sealed_score=None, uploaded=False, limitations=PROTOCOL['limitations'])
    report.mkdir(parents=True, exist_ok=True)
    for filename, values in [('split_summary.csv',rows), ('paired_runs.csv',pairs_rows), ('cell_scores.csv',cells_rows),
                             ('kernel65_control_pairs.csv',control_rows), ('factor_effects.csv',effects)]:
        pd.DataFrame(values).to_csv(report/filename, index=False)
    base.write_json(report/'decision.json', decision)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def run(root):
    package,builder,head,base,trainer = dependencies(root)
    require(torch.cuda.is_available(), 'Use your existing Ubuntu CUDA environment.')
    base.configure_torch()
    env = dict(torch=str(torch.__version__),numpy=np.__version__,braindecode=importlib.metadata.version('braindecode'),
               model_source_sha256=base.digest_file(Path(inspect.getfile(base.SincShallowNet))))
    require(env == base.read_json(root/'sinc-headnorm-v1/environment.json'), 'Training environment changed.')
    home = Path.home()/'neuroai-track2'; work = home/NAME; report = root/NAME
    work.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    script_sha = base.digest_file(Path(__file__))
    base.lock_json(report/'protocol.json', PROTOCOL); base.lock_json(report/'environment.json', env)
    base.lock_json(report/'source_identity.json', dict(script_sha256=script_sha, package_helper_sha256=PACKAGE_HELPER_SHA,
                   headnorm_helper_sha256=package.TRAINER_SHA,
                   current_decision_sha256=base.digest_file(root/'sinc-headnorm-v1/decision.json')))
    if Path(__file__).resolve() != (report/Path(__file__).name).resolve():
        shutil.copyfile(__file__, report/Path(__file__).name)
    records,current = load_controls(root, report/'reference-audit', package,builder,head,base)
    view = long_view(base); metric = base.official_metrics(root)
    for split in (1,2,3):
        data,_,groups,_,data_digest = base.prepare_split(root, home/'sinc-screen-v1', report, split)
        r = records[split]
        for key in ('y','stream','subject'):
            np.testing.assert_array_equal(data[f'val_{key}'], r[key])
        np.testing.assert_array_equal(groups.astype(str), r['groups'])
        new = []
        for seed in SEEDS:
            tag = f'split{split}_seed{seed}'; output = report/tag
            reference_folder = root/'sinc-targeted-tuning-v1/kernel65'/tag
            old = base.read_json(reference_folder/'DONE.json')
            config = dict(protocol=PROTOCOL,split=split,seed=seed,model_kwargs=view.MODEL,data_digest=data_digest,
                          environment=env,script_sha256=script_sha,
                          paired_reference_weights_sha256=old['weights_sha256'],
                          paired_initial_state_sha256=old['initial_state_sha256'])
            base.lock_json(output/'config.json', config)
            done = head.fit_seed(view,trainer,data['train_x'],data['train_y'].astype(np.int64),seed,
                                 work/tag,output,base.digest_json(config),expected_initial=old['initial_state_sha256'])
            model = view.SincShallowNet(**view.MODEL).to('cuda').eval()
            saved = torch.load(done['checkpoint'], map_location='cpu', weights_only=True)
            require(saved['model_kwargs'] == view.MODEL and saved['epoch'] == 50 and saved['head_limit'] == 1.,
                    'Wrong candidate checkpoint.')
            model.load_state_dict(saved['model'], strict=True)
            before = base.state_hash(model)
            probability = base.predict(model, data['val_x'], 'cuda', 1)
            require(base.state_hash(model) == before, 'Validation changed model state.')
            new.append(probability)
            file = output/'validation_predictions.npz'
            base.save_npz(file, probability=probability,target=r['y'],groups=r['groups'],stream=r['stream'],subject=r['subject'])
            validation = float(base.cells(metric,r['y'],probability,r['groups']).mean())
            base.write_json(output/'score.json', dict(validation=validation,epoch=50,checkpoint=done['checkpoint'],
                            predictions_sha256=base.digest_file(file),head_limit=1.,time_filter_len=65,
                            model_state_unchanged=True))
            print(f'HEADNORM65 split{split} seed{seed}: validation={validation:.3%}', flush=True)
            del model,saved; gc.collect(); torch.cuda.empty_cache()
        r['hn_long'] = np.stack(new)
        del data; gc.collect()
    summarize(base,metric,report,records,current)
    print('\nALL 15 SINC HEADNORM65 RUNS COMPLETE')
    print(f'REPORTS: {report}')
    print('No upload performed. Existing experiments and verified submission packages were preserved.')


def self_test(root):
    package,builder,head,base,trainer = dependencies(root)
    base.configure_torch(); view = long_view(base)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)
        with contextlib.redirect_stdout(io.StringIO()):
            records,current = load_controls(root,p/'references',package,builder,head,base)
        for r in records.values():
            r['hn_long'] = r['long'].copy()
        with contextlib.redirect_stdout(io.StringIO()):
            result = summarize(base,base.official_metrics(root),p/'summary',records,current)
        require(result['combination_scores']['both'] == current, 'Identical long branch falsely changes the current score.')
        expected_old = base.read_json(root/'sinc-multiscale-check-v1/decision.json')['multiscale']
        require(result['combination_scores']['long_only'] == expected_old, 'Unchanged control does not reproduce.')
        require(not any(v['passes_gate'] for v in result['candidates']), 'Unchanged controls pass improvement gate.')
        for seed in SEEDS:
            base.seed_all(seed)
            original = base.SincShallowNet(**view.MODEL)
            for layer in original.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.momentum = .99
            original_hash = base.state_hash(original)
            original_rng = torch.get_rng_state().clone()
            base.seed_all(seed)
            net = view.SincShallowNet(**view.MODEL)
            require(base.state_hash(net) == original_hash, 'Factory changes the original kernel65 initialization.')
            require(torch.equal(torch.get_rng_state(), original_rng), 'Factory consumes extra random draws.')
            expected = base.read_json(root/'sinc-targeted-tuning-v1/kernel65'/f'split1_seed{seed}/DONE.json')
            # Historical runs used Ubuntu. The local Windows self-test checks
            # equivalence within its runtime; real training below always checks
            # the full historical state hash, including every fixed buffer.
            if os.name != 'nt':
                require(base.state_hash(net) == expected['initial_state_sha256'], 'Historical initialization differs.')
        rng = np.random.default_rng(19)
        x = rng.normal(0,10,(67,41,480)).astype(np.float32); y = (np.arange(67)%3).astype(np.int64)
        trainer.MODEL = view.MODEL; trainer.SincShallowNet = view.SincShallowNet
        old = trainer.fit_seed(x,y,33,p/'old',p/'old-report','test',device=device,epochs=2)
        control = head.fit_seed(view,trainer,x,y,33,p/'control',p/'control-report','test',limit=None,device=device,epochs=2)
        require(old['final_state_sha256'] == control['final_state_sha256'], 'Disabled constraint changes original long-kernel training.')
        a = head.fit_seed(view,trainer,x,y,33,p/'continuous',p/'continuous-report','test',limit=.5,device=device,epochs=2)
        head.fit_seed(view,trainer,x,y,33,p/'resumed',p/'resumed-report','test',limit=.5,device=device,epochs=2,stop_after=1)
        b = head.fit_seed(view,trainer,x,y,33,p/'resumed',p/'resumed-report','test',limit=.5,device=device,epochs=2)
        require(a['final_state_sha256'] == b['final_state_sha256'], 'Resume differs from continuous training.')
        require(a['final_state_sha256'] != old['final_state_sha256'], 'Active projection has no effect in synthetic check.')
    print('HEADNORM65 SELF-TEST PASSED: 2x2 scoring, paired initialization, original training equivalence and exact resume.')
    print('Synthetic training only; no new experiment score or upload.')
    if os.name == 'nt':
        print('Windows factory equivalence checked. Historical Ubuntu state hashes remain mandatory in the actual training run.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(args.root)
    else:
        run(args.root)


if __name__ == '__main__':
    main()
