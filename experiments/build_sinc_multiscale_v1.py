#!/usr/bin/env python3
"""Check and package a fixed 50:50 ensemble of kernel-33 and kernel-65 Sinc models.

Run in the existing Ubuntu/WSL virtual environment. The ZIP is created only
after weight, prediction, deepcopy/reset, and official streamed-metric checks.
No held-out public-test data or sealed data are read. No upload is performed.
"""
import argparse
import ast
import copy
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from braindecode.models import SincShallowNet

SEEDS = [33, 34, 35, 36, 37]
MODEL = dict(
    n_chans=41, n_outputs=3, n_times=480, sfreq=120.0,
    num_time_filters=32, time_filter_len=33, depth_multiplier=2,
    drop_prob=0.5, first_freq=5.0, min_freq=1.0, freq_stride=1.0,
    bandwidth=4.0, padding="same", pool_size=55, pool_stride=12,
)

SUBMISSION = '''"""Fixed, stateless Track-2 Sinc ensemble: five seeds at each of two filter lengths."""
from pathlib import Path
import numpy as np
import torch
from braindecode.models import SincShallowNet
from benchmark_utils.base_solver import CompetSolver

MODEL_KWARGS = __MODEL_KWARGS__
SEEDS = [33, 34, 35, 36, 37]


class SincEnsemble(torch.nn.Module):
    def __init__(self, payload, device):
        super().__init__()
        if payload['seeds'] != SEEDS or payload['lengths'] != [33, 65]:
            raise ValueError('Unexpected ensemble recipe.')
        if len(payload['members']) != 10:
            raise ValueError('Exactly ten members are required.')
        self.models = torch.nn.ModuleList()
        for member, (length, seed) in zip(payload['members'], [(k,s) for k in (33,65) for s in SEEDS]):
            kwargs = dict(MODEL_KWARGS, time_filter_len=length)
            if member['model_kwargs'] != kwargs or member['seed'] != seed:
                raise ValueError('Member configuration/order mismatch.')
            net = SincShallowNet(**kwargs)
            for layer in net.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.momentum = .99
            net.load_state_dict(member['state_dict'], strict=True)
            self.models.append(net)
        self.to(device).eval()

    def reset_state(self):
        self.eval()

    @torch.inference_mode()
    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=next(self.parameters()).device)
        if X.ndim != 3 or tuple(X.shape[1:]) != (41,480) or len(X) == 0:
            raise ValueError('Expected a nonempty (batch,41,480) tensor.')
        if not bool(torch.isfinite(X).all()):
            raise ValueError('Nonfinite input.')
        self.eval()
        # Every window is evaluated separately, including when given a larger batch.
        # Match the reviewed arithmetic exactly: mean of each five, then 50:50.
        output = []
        for row in X.split(1):
            p = [net(row).softmax(1).cpu().numpy() for net in self.models]
            output.append((np.mean(p[:5],axis=0)+np.mean(p[5:],axis=0))*.5)
        probability = np.concatenate(output)
        if not np.isfinite(probability).all():
            raise ValueError('Nonfinite predictions.')
        return probability

    def predict(self, X):
        return self.predict_proba(X).argmax(1).astype(np.int64)


class Solver(CompetSolver):
    name = 'Sinc-33-65-equal-10seed-split1-v1'
    requirements = ['pip::braindecode']

    def load_model(self, meta):
        if int(meta['n_chans']) != 41 or int(meta['n_times']) != 480:
            raise ValueError('Expected Track-2 PROTEUS input shape.')
        if abs(float(meta['sfreq'])-120.) > 1e-6:
            raise ValueError('Expected 120 Hz.')
        if int(meta.get('n_classes',meta.get('n_outputs',3))) != 3:
            raise ValueError('Expected three classes.')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        payload = torch.load(Path(meta['submission_dir'])/'weights.pt', map_location='cpu', weights_only=True)
        return SincEnsemble(payload, meta.get('device','cpu'))
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)



def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))



def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")



def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()



def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}



def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module



def source():
    return SUBMISSION.replace("__MODEL_KWARGS__", repr(MODEL))



def state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()



def configure():
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False



def collect_original(root, work):
    confirmation = root / "sinc-confirm-v1"
    decision = read_json(confirmation / "decision.json")
    require(decision["status"] == "CONFIRMED_FOR_PACKAGING", "Confirmation gate did not pass.")
    require(decision["primary_method"] == "sinc5" and decision["seeds"] == SEEDS,
            "Confirmation selected a different method.")
    require(decision["epochs"] == 50 and decision["learning_rate"] == .001,
            "Training recipe changed.")
    environment = read_json(root / "sinc-screen-v1/environment.json")
    require(importlib.metadata.version("braindecode") == environment["braindecode"],
            "Use the original training virtual environment for packaging.")
    require(sha(inspect.getfile(SincShallowNet)) == environment["model_source_sha256"],
            "Installed Sinc implementation differs from the trained version.")
    receipt = read_json(root / "sinc-screen-v1/split1_data.json")
    cache = work / "sinc-screen-v1/data/split1_raw.npz"
    require(sha(cache) == receipt["cache_sha256"], "Raw-window cache differs from training.")
    data = load_npz(cache)
    locations = read_json(confirmation / "model_locations.json")
    states, probabilities, records = [], [], []
    expected_groups = None
    for seed in SEEDS:
        tag = "sinc-screen-v1" if seed in (33, 34) else "sinc-confirm-v1"
        name = f"split1_seed{seed}_lr1e-03"
        folder = root / tag / name
        config, done, score = [read_json(folder / f"{key}.json")
                               for key in ("config", "DONE", "score")]
        require(config["split"] == 1 and config["seed"] == seed, "Wrong split or seed.")
        require(config["data_digest"] == json_hash(receipt), "Training data receipt changed.")
        require(config["protocol"]["model"] == MODEL, "Model configuration changed.")
        require(config["learning_rate"] == .001 and score["epoch"] == 50, "Wrong recipe.")
        require(done["fingerprint"] == json_hash(config), "Training fingerprint changed.")
        location = [r for r in locations if r["split"] == 1 and r["seed"] == seed]
        require(len(location) == 1, "Missing or duplicated checkpoint location.")
        checkpoint = Path(location[0]["checkpoint"])
        require(str(checkpoint) == score["checkpoint"], "Checkpoint paths disagree.")
        require(sha(checkpoint) == done["weights_sha256"], "Trained checkpoint changed.")
        prediction = folder / "validation_predictions.npz"
        require(sha(prediction) == done["predictions_sha256"], "Saved predictions changed.")
        p = load_npz(prediction)
        for key in ("target", "stream", "subject"):
            raw = "y" if key == "target" else key
            np.testing.assert_array_equal(p[key], data[f"val_{raw}"])
        if expected_groups is None:
            expected_groups = p["groups"]
        np.testing.assert_array_equal(p["groups"], expected_groups)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(saved["epoch"] == 50 and saved["model_kwargs"] == MODEL, "Bad checkpoint.")
        require(saved["fingerprint"] == done["fingerprint"], "Checkpoint identity mismatch.")
        states.append(saved["model"])
        probabilities.append(p["probability"])
        records.append(dict(seed=seed, checkpoint_sha256=sha(checkpoint),
                            training_config=config, score=score))
    require(data["val_x"].shape == (766, 41, 480), "Unexpected validation window set.")
    payload = dict(model_kwargs=MODEL, seeds=SEEDS, state_dicts=states)
    return payload, data, np.mean(probabilities, axis=0), expected_groups, records, receipt, decision



def check_export(root, extracted, data, expected, groups):
    official = root / "official-competition"
    sys.path.insert(0, str(official))
    from benchmark_utils.streaming import predict_streams, fresh_model
    from benchmark_utils.metrics import balanced_accuracy, group_scores

    code = import_file("sinc_submission_export_check", extracted / "submission.py")
    solver = code.Solver()
    model = solver.load_model(dict(submission_dir=extracted, device="cuda", n_chans=41,
                                   n_times=480, sfreq=120.0, n_classes=3))
    require(not model.training, "Exported model was not placed in evaluation mode.")
    require(sum(p.numel() for p in model.parameters()) == 10 * 9795, "Wrong model size.")
    before = state_hash(model)
    x = data["val_x"]
    started = time.perf_counter()
    probability = np.concatenate([model.predict_proba(x[i:i + 1]) for i in range(len(x))])
    elapsed = time.perf_counter() - started
    np.testing.assert_allclose(probability, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(probability.argmax(1), expected.argmax(1))
    np.testing.assert_allclose(probability.sum(1), 1.0, atol=1e-6)

    # Use real recording identities/onsets, verified against saved row identities.
    meta = pd.read_csv(root / "online-ea-v1/split1/val_metadata.csv")
    official_meta = pd.read_csv(root / "official-metric-check/split1_window_metadata.csv")
    require(len(meta) == len(x) and len(official_meta) == len(x), "Metadata length mismatch.")
    np.testing.assert_array_equal(meta.original_index.to_numpy(), np.arange(len(x)))
    for frame in (meta, official_meta):
        np.testing.assert_array_equal(frame.stream_id.to_numpy(), data["val_stream"])
        np.testing.assert_array_equal(frame.subject_id.to_numpy(), data["val_subject"])
        np.testing.assert_array_equal(frame.subject.astype(str).to_numpy(), groups[:, 0])
        np.testing.assert_array_equal(frame.session.astype(str).to_numpy(), groups[:, 1])
    np.testing.assert_array_equal(official_meta.interface.astype(str).to_numpy(), groups[:, 2])
    record_keys = np.asarray(meta[["subject", "session", "run", "task"]].astype(str), dtype=str)
    _, records = np.unique(record_keys, axis=0, return_inverse=True)
    _, contexts = np.unique(groups[:, 2], return_inverse=True)
    order = np.lexsort((meta.onset.to_numpy(), records, data["val_stream"]))
    def loader():
        for start in range(0, len(order), 64):
            idx = order[start:start + 64]
            yield (torch.from_numpy(x[idx]).to("cuda"),
                   torch.from_numpy(data["val_y"][idx]),
                   dict(stream_id=data["val_stream"][idx], record_id=records[idx],
                        onset=meta.onset.to_numpy()[idx], context_id=contexts[idx]))

    y, pred, info = predict_streams(model, loader())
    np.testing.assert_array_equal(y, data["val_y"][order])
    np.testing.assert_array_equal(pred, expected.argmax(1)[order])
    official_cells = np.stack([info["stream_id"], info["context_id"]], axis=1)
    actual_score = float(group_scores(balanced_accuracy, y, pred, official_cells).mean())
    reference_score = float(group_scores(balanced_accuracy, data["val_y"],
                                         expected.argmax(1), groups).mean())
    require(abs(actual_score - reference_score) < 1e-12, "Official streamed score differs.")
    require(state_hash(model) == before, "Prediction changed model state.")
    clone = fresh_model(model)
    np.testing.assert_array_equal(clone.predict(x[:1]), expected[:1].argmax(1))
    return dict(validation_score=actual_score, validation_windows=len(x),
                validation_cells=len(np.unique(official_cells, axis=0)),
                predicted_class_mismatches=0, official_stream_check_passed=True,
                copy_reset_check_passed=True, state_unchanged=True,
                max_probability_difference=float(np.max(np.abs(probability - expected))),
                local_inference_seconds=round(elapsed, 3),
                total_parameters=sum(p.numel() for p in model.parameters()))




METRIC_SHA = 'fcc739400806a74259f248618501376a4fe53f2b5a40ccdc20db6a9e2369787d'
NAME = 'sinc-multiscale-check-v1'


def original_folder(root, split, seed):
    stage = 'sinc-screen-v1' if seed < 35 else 'sinc-confirm-v1'
    return root/stage/f'split{split}_seed{seed}_lr1e-03'


def audit(root, output):
    metric_path = root/'official-competition/benchmark_utils/metrics.py'
    require(sha(metric_path) == METRIC_SHA, 'Official metric has changed.')
    metric = import_file('multiscale_official_metric', metric_path)
    pooled_old, pooled_new, paired_cells = [], [], []
    split_rows, pair_rows, cell_rows, inputs = [], [], [], []
    for split in (1,2,3):
        old, new, reference = [], [], None
        for seed in SEEDS:
            a = original_folder(root,split,seed)/'validation_predictions.npz'
            b = root/'sinc-targeted-tuning-v1/kernel65'/f'split{split}_seed{seed}/validation_predictions.npz'
            require(sha(a) == read_json(a.parent/'DONE.json')['predictions_sha256'], 'Original predictions changed.')
            pa, pb = load_npz(a), load_npz(b)
            for key in ('target','groups','stream','subject'):
                np.testing.assert_array_equal(pa[key],pb[key])
                if reference is not None:
                    np.testing.assert_array_equal(reference[key],pa[key])
            if reference is None:
                reference = pa
            for p in (pa['probability'],pb['probability']):
                require(p.shape == (len(pa['target']),3) and np.isfinite(p).all(), 'Bad probabilities.')
                require(np.all(p >= 0), 'Negative probability.')
                np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
            old.append(pa['probability']); new.append(pb['probability'])
            inputs.append(dict(split=split,seed=seed,baseline_sha256=sha(a),kernel65_sha256=sha(b)))
        old, new = np.stack(old), np.stack(new)
        y, groups = reference['target'], reference['groups'].astype(str)
        def cells(p):
            return metric.group_scores(metric.balanced_accuracy,y,p.argmax(1),groups)
        ca = cells(old.mean(0)); cb = cells((old.mean(0)+new.mean(0))*.5)
        pooled_old.extend(ca.tolist()); pooled_new.extend(cb.tolist())
        split_rows.append(dict(split=split,cells=len(ca),baseline=float(ca.mean()),
                               multiscale=float(cb.mean()),gain_pp=float(100*(cb-ca).mean())))
        for key, av, bv in zip(np.unique(groups,axis=0),ca,cb):
            cell_rows.append(dict(split=split,subject=key[0],session=key[1],interface=key[2],
                                  baseline=float(av),multiscale=float(bv),gain_pp=float(100*(bv-av))))
        for seed, a, b in zip(SEEDS,old,new):
            av, bv = cells(a), cells((a+b)*.5)
            paired_cells.extend((100*(bv-av)).tolist())
            pair_rows.append(dict(split=split,seed=seed,baseline=float(av.mean()),
                                  multiscale=float(bv.mean()),gain_pp=float(100*(bv-av).mean())))
    gain = float(100*(np.mean(pooled_new)-np.mean(pooled_old)))
    passing = (gain >= .5 and sum(r['gain_pp']>0 for r in split_rows)>=2
               and min(r['gain_pp'] for r in split_rows)>=-2 and np.mean(paired_cells)>0)
    result = dict(status='CANDIDATE_FOR_PACKAGE_CHECK' if passing else 'KEEP_CURRENT_SINC',
                  baseline=float(np.mean(pooled_old)),multiscale=float(np.mean(pooled_new)),
                  gain_pp=gain,paired_cell_weighted_gain_pp=float(np.mean(paired_cells)),
                  positive_pairs=sum(r['gain_pp']>0 for r in pair_rows),pairs=15,
                  splits=split_rows,recipe='50% kernel33 five-seed mean + 50% kernel65 five-seed mean',
                  seeds=SEEDS,epochs=50,exploratory=True,weight_search=False,
                  limitations='Repeated development subjects; related pairs, not 15 independent cohorts. '
                              'Ten models versus five; this does not isolate filter-length diversity from ensemble size. '
                              'No claim about the sealed score.',
                  prediction_inputs=inputs,uploaded=False)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'decision.json',result)
    pd.DataFrame(split_rows).to_csv(output/'split_summary.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(output/'paired_runs.csv',index=False)
    pd.DataFrame(cell_rows).to_csv(output/'cell_scores.csv',index=False)
    print(pd.DataFrame(split_rows).to_string(index=False),flush=True)
    print(f'LOCAL MULTISCALE: {result["baseline"]:.4%} -> {result["multiscale"]:.4%} ({gain:+.3f} pp)',flush=True)
    return result


def collect(root, work):
    original, data, p33, groups, records, receipt, _ = collect_original(root,work)
    members = [dict(seed=s,model_kwargs=MODEL,state_dict=w)
               for s,w in zip(SEEDS,original['state_dicts'])]
    p65 = []
    kwargs = dict(MODEL,time_filter_len=65)
    for seed in SEEDS:
        folder = root/'sinc-targeted-tuning-v1/kernel65'/f'split1_seed{seed}'
        config, done = [read_json(folder/f'{name}.json') for name in ('config','DONE')]
        require(config['split']==1 and config['seed']==seed and config['candidate']=='kernel65','Wrong candidate.')
        require(config['model_kwargs']==kwargs and config['bn_momentum']==.99,'Wrong kernel65 recipe.')
        require(config['data_digest']==json_hash(receipt),'Training data differ from baseline.')
        require(done['fingerprint']==json_hash(config),'Configuration identity differs.')
        checkpoint = work/'sinc-targeted-tuning-v1/kernel65'/f'split1_seed{seed}/epoch_050.pt'
        require(sha(checkpoint)==done['weights_sha256'],'Kernel65 checkpoint changed.')
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        require(saved['epoch']==50 and saved['model_kwargs']==kwargs,'Invalid checkpoint.')
        require(saved['fingerprint']==done['fingerprint'],'Checkpoint identity differs.')
        p = load_npz(folder/'validation_predictions.npz')
        for key, raw in [('target','y'),('stream','stream'),('subject','subject')]:
            np.testing.assert_array_equal(p[key],data[f'val_{raw}'])
        np.testing.assert_array_equal(p['groups'],groups)
        p65.append(p['probability'])
        members.append(dict(seed=seed,model_kwargs=kwargs,state_dict=saved['model']))
        records.append(dict(seed=seed,checkpoint_sha256=sha(checkpoint),training_config=config,
                            score=read_json(folder/'score.json')))
    payload = dict(seeds=SEEDS,lengths=[33,65],members=members)
    expected = (p33+np.mean(p65,axis=0))*.5
    return payload,data,expected,groups,records,receipt


def build(root, work, output, decision):
    require(decision['status']=='CANDIDATE_FOR_PACKAGE_CHECK','Local screening gate did not pass.')
    require(torch.cuda.is_available(),'Use the existing CUDA-enabled Ubuntu virtual environment.')
    payload,data,expected,groups,records,receipt = collect(root,work)
    print('Ten fixed split-1 checkpoints verified; no training started.',flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    parent = root/'submissions'; parent.mkdir(parents=True,exist_ok=True)
    archive = parent/f'sinc10-k33-k65-split1-{stamp}.zip'
    with tempfile.TemporaryDirectory(prefix='sinc-multiscale-') as temp:
        package = Path(temp)/'package'; package.mkdir()
        (package/'submission.py').write_text(source(),encoding='utf-8')
        torch.save(payload,package/'weights.pt')
        protocol = dict(model='Braindecode SincShallowNet',lengths=[33,65],seeds=SEEDS,
                        model_kwargs=[dict(MODEL,time_filter_len=k) for k in (33,65)],
                        batchnorm_momentum=.99,parameters_per_member=9795,total_parameters=97950,
                        deployment_split=1,train_participants=receipt['train_participants'],
                        validation_participants=receipt['validation_participants'],
                        train_windows=receipt['train_windows'],epochs=50,learning_rate=.001,
                        batch_size=64,optimizer='Adam',weight_decay=0.,loss='unweighted CrossEntropyLoss',
                        gradient_norm_clip=1.,checkpoint_selection='fixed epoch 50 for every member',
                        aggregation=decision['recipe'],preprocessing='official 41x480 microvolt windows only',
                        external_data=False,pretraining=False,test_time_adaptation=False,
                        data_receipt=receipt,checkpoints=records,
                        development_score=decision['multiscale'],development_is_sealed_score=False,
                        baseline_environment=read_json(root/'sinc-screen-v1/environment.json'))
        write_json(package/'training_protocol.json',protocol)
        (package/'method.md').write_text(
            '# Two-length Sinc ensemble, split 1\n\n'
            'Track 2 EEG-to-BCI. Data: Dreyer et al., PROTEUS, NEMAR nm000290 (CC BY 4.0), '
            'provided through NeuralBench 0.4.0. Only the six split-1 training participants '
            'listed in training_protocol.json trained these ten models. P08/P10 were validation. '
            'P04/P09 did not train these members, but were used in earlier, unselected development '
            'experiments; they are not claimed to be an untouched holdout. No sealed data were used.\n\n'
            'Five seeds (33-37) for each filter length (33 and 65 samples), 50 fixed epochs, '
            'Adam 0.001, batch 64, plain cross-entropy, gradient clipping 1.0. These are existing '
            'trained checkpoints; packaging performs no retraining. Each member has 9,795 parameters. '
            'Both BatchNorm layers retain training momentum 0.99 and frozen inference statistics. '
            'No extra normalization, calibration, external weights or data are used.\n\n'
            'Inference averages five softmax vectors within each length and averages the two '
            'results 50:50, then returns argmax in the official class order (MI, subtraction, word). '
            'Only the current four-second window is used; no labels, future windows or session state. '
            'The model supports deepcopy and reset_state.\n\n'
            'This equal-weight blend is an exploratory development follow-up, with no weight search. '
            'The three-split development score compares separate split-specific ensembles, not a '
            'single 30-member model. This package contains only ten split-1 members. Repeated '
            'development participants and ten members versus five limit causal conclusions. '
            'Local validation does not predict a guaranteed sealed-score improvement.\n',encoding='utf-8')
        tmp_zip = Path(temp)/'candidate.zip'
        with zipfile.ZipFile(tmp_zip,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(package.iterdir()): z.write(f,arcname=f.name)
        extracted = Path(temp)/'extracted'
        with zipfile.ZipFile(tmp_zip) as z:
            require(z.testzip() is None,'ZIP integrity failed.')
            require(set(z.namelist())=={'submission.py','weights.pt','method.md','training_protocol.json'},'ZIP layout failed.')
            z.extractall(extracted)
        check = check_export(root,extracted,data,expected,groups)
        require(abs(check['validation_score']-decision['splits'][0]['multiscale'])<1e-12,'Audit/export score differs.')
        with archive.open('xb') as f: f.write(tmp_zip.read_bytes())
        check.update(status='SINC_MULTISCALE_PACKAGE_CHECK_PASSED',zip=str(archive),
                     zip_sha256=sha(archive),zip_bytes=archive.stat().st_size,
                     development_score=decision['multiscale'],development_gain_pp=decision['gain_pp'],
                     deployment_split=1,lengths=[33,65],seeds=SEEDS,retraining=False,uploaded=False)
        write_json(output/'package_check.json',check)
        write_json(archive.with_name(archive.stem+'-check.json'),check)
    print(json.dumps(check,indent=2),flush=True)
    print('\nSINC MULTISCALE PACKAGE CHECK PASSED')
    print(f'ZIP TO UPLOAD: {archive}')
    print(f'REPORTS: {output}')
    print('No upload performed. Previous experiments and submissions were preserved.')


def self_test():
    tree = ast.parse(source())
    tree.body = [n for n in tree.body if not (
        isinstance(n,ast.ImportFrom) and n.module=='benchmark_utils.base_solver'
        or isinstance(n,ast.ClassDef) and n.name=='Solver')]
    ns = {}; exec(compile(tree,'multiscale_self_test','exec'),ns)
    members = []
    for length in (33,65):
        for seed in SEEDS:
            torch.manual_seed(seed)
            kwargs = dict(MODEL,time_filter_len=length)
            net = SincShallowNet(**kwargs).eval()
            require(sum(p.numel() for p in net.parameters())==9795,'Unexpected member size.')
            members.append(dict(seed=seed,model_kwargs=kwargs,state_dict=net.state_dict()))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'weights.pt'
        torch.save(dict(seeds=SEEDS,lengths=[33,65],members=members),path)
        payload=torch.load(path,map_location='cpu',weights_only=True)
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        model=ns['SincEnsemble'](payload,device)
        x=torch.randn(3,41,480,device=device)*10
        before=state_hash(model)
        with torch.inference_mode():
            raw=[np.concatenate([net(row).softmax(1).cpu().numpy() for row in x.split(1)]) for net in model.models]
        expected=(np.mean(raw[:5],axis=0)+np.mean(raw[5:],axis=0))*.5
        np.testing.assert_array_equal(model.predict_proba(x),expected)
        clone=copy.deepcopy(model);clone.reset_state()
        np.testing.assert_array_equal(clone.predict(x),expected.argmax(1))
        require(state_hash(model)==before,'Inference changed state.')
        try: model.predict(x[:,:40])
        except ValueError: pass
        else: raise AssertionError('Bad shape accepted.')
        print(device+': serialization, fixed 50:50 math, batch invariance and deepcopy passed')
    print('MULTISCALE SELF-TEST PASSED (synthetic inputs; not a competition score)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--work',type=Path,default=Path.home()/'neuroai-track2')
    parser.add_argument('--report-dir',type=Path)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args(); configure()
    if args.self_test:
        self_test();return
    output=args.report_dir or args.root/NAME
    decision=audit(args.root,output)
    (output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.audit_only:
        print('SINC MULTISCALE AUDIT COMPLETE');return
    build(args.root,args.work,output,decision)


if __name__=='__main__':
    main()
