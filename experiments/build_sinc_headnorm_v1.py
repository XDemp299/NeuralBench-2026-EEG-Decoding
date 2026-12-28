#!/usr/bin/env python3
"""Verify and package the winning 10-member Sinc head-norm ensemble.

Uses existing split-1 checkpoints only: five constrained kernel33 members and
five original kernel65 members. No training, weight search, or online upload.
Creates a ZIP only after validation predictions and official streaming agree.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch

NAME = 'sinc-headnorm-package-v1'
BUILDER_SHA = '6ac6373be988aef1b148a9a742e4137b2d9136767f1dcb6e0e7c7d72e1a093db'
TRAINER_SHA = 'bc90509c2ee59b9d5bfce816e1a4d833fffce73275162a55a009933b74f1d577'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path, expected):
    require(sha(path) == expected, f'Reference source changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies(root):
    builder = load_module('hn_package_reference', root/'sinc-multiscale-check-v1/build_sinc_multiscale_v1.py', BUILDER_SHA)
    experiment = load_module('hn_training_reference', root/'sinc-headnorm-v1/sinc_headnorm_v1.py', TRAINER_SHA)
    _, _, base, _ = experiment.dependencies(root)
    builder.configure()
    require(base.MODEL == builder.MODEL, 'Model recipes disagree.')
    require(sha(inspect.getfile(builder.SincShallowNet)) ==
            base.read_json(root/'sinc-headnorm-v1/environment.json')['model_source_sha256'],
            'Installed model implementation changed.')
    return builder, experiment, base


def source(builder):
    old = "name = 'Sinc-33-65-equal-10seed-split1-v1'"
    text = builder.source()
    require(text.count(old) == 1, 'Unexpected submission template.')
    return text.replace(old, "name = 'Sinc-HN1-k33-k65-10-split1-v1'")


def audit(root, output, builder, experiment, base):
    require(sha(root/'official-competition/benchmark_utils/metrics.py') == builder.METRIC_SHA,
            'Official scoring implementation changed.')
    metric = base.official_metrics(root)
    current = base.read_json(root/'sinc-multiscale-check-v1/decision.json')
    earlier = base.read_json(root/'sinc-logvariance-v1/decision.json')
    recorded = base.read_json(root/'sinc-headnorm-v1/decision.json')
    best_seen = max(current['multiscale'], max(v['validation'] for v in earlier['candidates']))
    records, provenance, members = {}, [], []
    split1_receipt = None
    for split in (1, 2, 3):
        receipt = base.read_json(root/'sinc-screen-v1'/f'split{split}_data.json')
        if split == 1:
            split1_receipt = receipt
        short, long, new, reference = [], [], [], None
        for seed in experiment.SEEDS:
            original = builder.original_folder(root, split, seed)
            old_file = original/'validation_predictions.npz'
            require(sha(old_file) == base.read_json(original/'DONE.json')['predictions_sha256'],
                    'Original reference predictions changed.')
            p = base.load_npz(old_file)
            pair = next(v for v in current['prediction_inputs'] if v['split'] == split and v['seed'] == seed)
            require(sha(old_file) == pair['baseline_sha256'], 'Reviewed original predictions changed.')
            arrays = {}
            for kind, length in (('headnorm', 33), ('kernel65', 65)):
                stage = 'sinc-headnorm-v1' if kind == 'headnorm' else 'sinc-targeted-tuning-v1/kernel65'
                folder = root/stage/f'split{split}_seed{seed}'
                config, done, score = [base.read_json(folder/f'{n}.json') for n in ('config', 'DONE', 'score')]
                require(config['split'] == split and config['seed'] == seed, 'Wrong run identity.')
                require(config['data_digest'] == base.digest_json(receipt), 'Training data identity changed.')
                require(config['model_kwargs'] == dict(base.MODEL, time_filter_len=length), 'Wrong model architecture.')
                require(done['fingerprint'] == base.digest_json(config), 'Run configuration changed.')
                require(score['epoch'] == 50, 'Unexpected checkpoint epoch.')
                if kind == 'headnorm':
                    require(config['protocol'] == experiment.PROTOCOL and config['script_sha256'] == TRAINER_SHA,
                            'Head constraint training recipe changed.')
                    require(done['head_limit'] == 1.0 and done['epoch'] == 50, 'Wrong head constraint.')
                    require(done['training_windows'] == receipt['train_windows'], 'Training window count changed.')
                    expected_prediction_hash = score['predictions_sha256']
                else:
                    require(config['candidate'] == 'kernel65' and config['bn_momentum'] == .99,
                            'Long-kernel reference changed.')
                    expected_prediction_hash = pair['kernel65_sha256']
                prediction = folder/'validation_predictions.npz'
                require(sha(prediction) == expected_prediction_hash, 'Prediction file changed.')
                q = base.load_npz(prediction)
                for key in ('target', 'groups', 'subject', 'stream'):
                    np.testing.assert_array_equal(p[key], q[key])
                    if reference is not None:
                        np.testing.assert_array_equal(p[key], reference[key])
                checkpoint = folder/'epoch_050.pt'
                require(sha(checkpoint) == done['weights_sha256'], 'Exported checkpoint changed.')
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                require(saved['epoch'] == 50 and saved['seed'] == seed, 'Checkpoint belongs to another run.')
                require(saved['fingerprint'] == done['fingerprint'] and saved['model_kwargs'] == config['model_kwargs'],
                        'Checkpoint provenance mismatch.')
                if kind == 'headnorm':
                    require(saved['head_limit'] == 1.0, 'Checkpoint has no expected head constraint.')
                    norms = saved['model']['final_layer.weight'].norm(dim=1)
                    require(float(norms.max()) <= 1.000002, 'Constrained head norm exceeds its bound.')
                if split == 1:
                    members.append(dict(seed=seed, model_kwargs=config['model_kwargs'], state_dict=saved['model']))
                arrays[kind] = q['probability']
                provenance.append(dict(split=split, seed=seed, kind=kind, checkpoint_sha256=sha(checkpoint),
                                       prediction_sha256=sha(prediction), training_config=config))
            reference = p
            short.append(p['probability']); long.append(arrays['kernel65']); new.append(arrays['headnorm'])
        records[split] = dict(y=reference['target'], groups=reference['groups'].astype(str),
                              short=np.stack(short), long=np.stack(long), new=np.stack(new),
                              stream=reference['stream'], subject=reference['subject'])
    output.mkdir(parents=True, exist_ok=True)
    decision = experiment.summarize(base, metric, output, records, current['multiscale'], best_seen)
    require(decision == recorded, 'Recomputed results differ from the training report.')
    selected = next(v for v in decision['candidates'] if v['candidate'] == 'replace_short10')
    require(decision['preferred'] == 'replace_short10' and selected['passes_gate'], 'Expected candidate was not selected.')
    members.sort(key=lambda v: (v['model_kwargs']['time_filter_len'], v['seed']))
    require(len(members) == 10, 'Expected exactly ten split-1 members.')
    payload = dict(seeds=list(experiment.SEEDS), lengths=[33, 65], members=members)
    base.write_json(output/'verified_inputs.json', provenance)
    return payload, records, split1_receipt, selected, provenance


def build(root, work, output, builder, experiment, base, payload, records, receipt, selected, provenance):
    require(torch.cuda.is_available(), 'Use the existing Ubuntu CUDA environment for the final prediction check.')
    cache = work/'sinc-screen-v1/data/split1_raw.npz'
    require(sha(cache) == receipt['cache_sha256'], 'Raw validation cache differs from training.')
    data = base.load_npz(cache)
    r = records[1]
    for key in ('y', 'stream', 'subject'):
        np.testing.assert_array_equal(data[f'val_{key}'], r[key])
    require(data['val_x'].shape == (receipt['validation_windows'], 41, 480), 'Unexpected validation shape.')
    expected = (r['new'].mean(0) + r['long'].mean(0))*.5
    metric = base.official_metrics(root)
    split1_score = float(base.cells(metric, r['y'], expected, r['groups']).mean())
    print('Ten split-1 checkpoints verified; checking exported predictions. No training.', flush=True)
    with tempfile.TemporaryDirectory(prefix='sinc-headnorm-package-') as temp:
        package = Path(temp)/'package'; package.mkdir()
        (package/'submission.py').write_text(source(builder), encoding='utf-8')
        torch.save(payload, package/'weights.pt')
        protocol = dict(model='Braindecode SincShallowNet', seeds=list(experiment.SEEDS), lengths=[33, 65],
                        deployment_split=1, members=10, total_parameters=97950,
                        train_participants=receipt['train_participants'], validation_participants=receipt['validation_participants'],
                        train_windows=receipt['train_windows'], epochs=50, batch_size=64, optimizer='Adam',
                        learning_rate=.001, weight_decay=0., loss='unweighted CrossEntropyLoss', gradient_norm_clip=1.,
                        classifier_constraint=dict(kernel33='L2 norm <=1 for each weight row after every optimizer step; bias unchanged',
                                                   kernel65='Original unconstrained training'),
                        aggregation='50% mean of five constrained kernel33 softmax vectors + 50% mean of five original kernel65 vectors',
                        data_receipt=receipt, checkpoints=[p for p in provenance if p['split'] == 1],
                        checkpoint_selection='fixed epoch 50', preprocessing='official 41x480 microvolt windows',
                        development_score=selected['validation'], split1_validation_score=split1_score,
                        development_is_sealed_score=False, sealed_score=None, external_data=False,
                        pretraining=False, test_time_adaptation=False, retraining=False,
                        training_environment=base.read_json(root/'sinc-headnorm-v1/environment.json'))
        base.write_json(package/'training_protocol.json', protocol)
        (package/'method.md').write_text(
            '# Sinc classifier max-norm ensemble\n\n'
            'Track 2 EEG-to-BCI. Data: Dreyer et al., PROTEUS, NEMAR nm000290, CC BY 4.0, '
            'provided through NeuralBench 0.4.0. Only the six split-1 training participants listed '
            'in training_protocol.json trained these ten members. P08/P10 were validation. '
            'P04/P09 were used in earlier unselected development experiments and are not claimed '
            'to be an untouched holdout. No sealed data, external weights or extra datasets were used.\n\n'
            'Five seeds (33-37), 50 fixed epochs, for each of two temporal filter lengths (33 and 65). '
            'Adam 0.001, batch 64, plain cross-entropy, gradient clipping 1.0. For kernel33 only, '
            'each final classifier weight row was projected to L2 norm <=1 after every optimizer '
            'step; the bias and other layers were not projected, and initialization was unchanged. '
            'Kernel65 members retain their original training. No projection occurs during inference. '
            'Each stock Sinc network has 9,795 parameters, ELU and average pooling, and frozen '
            'BatchNorm inference statistics (training momentum 0.99).\n\n'
            'Inference averages softmax vectors within each five-member group, then combines '
            'the groups 50:50. Argmax follows the official order: MI, subtraction, word. '
            'Only the current four-second window is used. No labels, future windows, participant '
            'identifiers, calibration, normalization fitting or session state are model inputs. '
            'The exported model supports deepcopy and reset_state.\n\n'
            'The reported development aggregate covers separate models trained on three splits. '
            'This package contains only the ten split-1 members, not all 30. Repeated development '
            'subjects and related seed pairs limit generalization claims. Local validation gains '
            'are exploratory and do not guarantee a sealed-score improvement. No upload is performed '
            'by the builder.\n', encoding='utf-8')
        draft = Path(temp)/'candidate.zip'
        with zipfile.ZipFile(draft, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(package.iterdir()):
                z.write(f, arcname=f.name)
        extracted = Path(temp)/'extracted'
        with zipfile.ZipFile(draft) as z:
            require(z.testzip() is None, 'ZIP integrity check failed.')
            require(set(z.namelist()) == {'submission.py', 'weights.pt', 'training_protocol.json', 'method.md'}, 'Invalid ZIP layout.')
            z.extractall(extracted)
        check = builder.check_export(root, extracted, data, expected, r['groups'])
        require(abs(check['validation_score']-split1_score) < 1e-12, 'Exported validation score differs.')
        parent = root/'submissions'; parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        archive = parent/f'sinc10-hn1-k33-k65-split1-{stamp}.zip'
        with archive.open('xb') as f:
            f.write(draft.read_bytes())
        check.update(status='SINC_HEADNORM_PACKAGE_CHECK_PASSED', zip=str(archive), zip_sha256=sha(archive),
                     zip_bytes=archive.stat().st_size, development_score=selected['validation'],
                     gain_vs_original_multiscale_pp=selected['gain_pp'], deployment_split=1,
                     members=10, retraining=False, uploaded=False, sealed_score=None)
        base.write_json(output/'package_check.json', check)
        base.write_json(archive.with_name(archive.stem+'-check.json'), check)
    print(json.dumps(check, indent=2), flush=True)
    print('\nSINC HEADNORM PACKAGE CHECK PASSED')
    print(f'ZIP TO UPLOAD: {archive}')
    print(f'REPORTS: {output}')
    print('No upload performed. Existing experiments and submissions were preserved.')


def self_test(builder, payload):
    # Test the real checkpoint composition on synthetic inputs without Benchopt.
    tree = ast.parse(source(builder))
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module == 'benchmark_utils.base_solver'
        or isinstance(n, ast.ClassDef) and n.name == 'Solver')]
    ns = {}; exec(compile(tree, 'headnorm_export_self_test', 'exec'), ns)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'weights.pt'; torch.save(payload, path)
        payload = torch.load(path, map_location='cpu', weights_only=True)
    for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
        model = ns['SincEnsemble'](payload, device)
        require(sum(p.numel() for p in model.parameters()) == 97950, 'Wrong model count or architecture.')
        x = np.random.default_rng(19).normal(0, 10, (3, 41, 480)).astype(np.float32)
        before = builder.state_hash(model)
        with torch.inference_mode():
            raw = [np.concatenate([net(torch.from_numpy(row[None]).to(device)).softmax(1).cpu().numpy()
                                   for row in x]) for net in model.models]
        expected = (np.mean(raw[:5], axis=0)+np.mean(raw[5:], axis=0))*.5
        np.testing.assert_array_equal(model.predict_proba(x), expected)
        clone = copy.deepcopy(model); clone.reset_state()
        np.testing.assert_array_equal(clone.predict(x), expected.argmax(1))
        require(builder.state_hash(model) == before, 'Inference changed model state.')
        print(f'{device}: actual checkpoints, serialization, fixed fusion, batching and deepcopy passed')
    print('HEADNORM PACKAGE SELF-TEST PASSED (synthetic inputs; not a competition score)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--work', type=Path, default=Path.home()/'neuroai-track2')
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    builder, experiment, base = dependencies(args.root)
    if args.self_test:
        with tempfile.TemporaryDirectory() as temp:
            payload, *_ = audit(args.root, Path(temp), builder, experiment, base)
            self_test(builder, payload)
        return
    output = args.report_dir or args.root/NAME
    payload, records, receipt, selected, provenance = audit(args.root, output, builder, experiment, base)
    (output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    build(args.root, args.work, output, builder, experiment, base, payload, records, receipt, selected, provenance)


if __name__ == '__main__':
    main()
