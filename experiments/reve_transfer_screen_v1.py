#!/usr/bin/env python3
"""Bounded REVE transfer screen: three participant splits x two adaptation arms.

Official pretrained REVE, frozen first 20 blocks; either frozen last two blocks
or trainable last two blocks. Same per-channel/per-window input normalization,
head, seed, window order, 30 epochs, and effective batch size. No test scoring.
Run in the existing Ubuntu environment: python reve_transfer_screen_v1.py
--check-model validates the real pretrained checkpoint with synthetic signals.
--self-test checks training/resume with a small synthetic model, without weights.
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
from torch import nn
from torch.nn import functional as F

NAME = 'reve-transfer-screen-v1'
MODEL_REPO = 'brain-bzh/reve-base'
MODEL_REV = '33841986f6cc1438d9dcdbca5a2137d60f6007d9'
POSITION_REPO = 'brain-bzh/reve-positions'
POSITION_REV = 'befa5b57a455b77cf302daf610c2e9ed8140bace'
BASE_SHA = '67b1e94f7027114718d53bd857013e59844bc9721ad3b3c8399f4fb5df1c27b1'
SEED = 33
EPOCHS = 30
ARMS = ('linear_probe', 'last2_finetune')
PROTOCOL = dict(
    experiment=NAME, splits=[1, 2, 3], seed=SEED, arms=list(ARMS), epochs=EPOCHS,
    effective_batch_size=64, micro_batch_size=8, optimizer='AdamW',
    head_lr=.001, tail_lr=.00001, weight_decay=.01, gradient_clip=1.,
    head='time-mean, flatten channel x feature, LayerNorm, dropout .25, Linear(3)',
    pretrained=dict(repo=MODEL_REPO, revision=MODEL_REV,
                    positions_repo=POSITION_REPO, positions_revision=POSITION_REV),
    preprocessing='official 41x480 microvolt window -> linear 120-to-200Hz resampling; '
                  'per-channel window z-score, population SD floor 1e-6, clip +/-15',
    patches='200 samples, overlap20, crop trailing60 as upstream; 4 tokens/channel',
    training='unweighted cross entropy; first20 blocks always frozen; no warm start',
    checkpoint_selection='fixed final epoch30, not selected by validation',
    inference='one current window only; stateless; no participant/session IDs',
    external_data='official REVE pretrained weights; no external raw data downloaded',
    test_scoring=False, upload=False, blend_weight_search=False,
    candidates=['each arm alone', 'each arm 50:50 with fixed current Sinc10'],
    screen_gate=dict(min_gain_pp=.5, min_improved_splits=2, min_worst_split_pp=-2.),
    limits='Six screening runs, not a causal architecture ablation or significance test. '
           'Repeated development subjects; promising candidates need further seeds. '
           'This does not prove sealed-score improvement.'
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def lock(path, obj):
    if path.exists():
        require(read_json(path) == obj, f'Configuration changed; preserving existing results: {path}')
    else:
        write_json(path, obj)


def save_torch(path, obj):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(k.encode()); h.update(str((a.shape, a.dtype)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure():
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def download_assets(folder):
    """Pin weights and positions. Never execute downloaded Python code."""
    import requests
    folder.mkdir(parents=True, exist_ok=True)
    sources = [(MODEL_REPO, MODEL_REV, ['config.json', 'LICENSE', 'README.md', 'model.safetensors']),
                (POSITION_REPO, POSITION_REV, ['positions.json', 'README.md'])]
    receipt = []
    for repo, revision, files in sources:
        dest = folder / repo.split('/')[-1]
        dest.mkdir(parents=True, exist_ok=True)
        meta = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true',
                            timeout=(15, 90))
        meta.raise_for_status()
        meta = meta.json()
        require(meta['sha'] == revision, 'Hugging Face returned an unexpected revision.')
        siblings = {s['rfilename']:s for s in meta['siblings']}
        for filename in files:
            print(f'UPSTREAM: {repo}/{filename}', flush=True)
            try:
                file = dest/filename
                info = siblings[filename]
                expected = info.get('lfs', {}).get('sha256')
                def matches(p):
                    if not p.is_file() or p.stat().st_size != info['size']:
                        return False
                    if expected:
                        return sha(p) == expected
                    b = p.read_bytes()
                    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() == info['blobId']
                if not matches(file):
                    temp = file.with_suffix(file.suffix+'.download')
                    with requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{filename}',
                                      stream=True, timeout=(15, 90)) as response:
                        response.raise_for_status()
                        with temp.open('wb') as f:
                            last, downloaded = time.monotonic(), 0
                            for chunk in response.iter_content(2**20):
                                f.write(chunk); downloaded += len(chunk)
                                if time.monotonic()-last > 15:
                                    print(f'DOWNLOAD {filename}: {downloaded/2**20:.1f}/{info["size"]/2**20:.1f} MiB', flush=True)
                                    last = time.monotonic()
                    require(matches(temp), f'Upstream download checksum failed: {filename}')
                    temp.replace(file)
            except Exception as e:
                raise RuntimeError('Official REVE download failed. Existing experiments are preserved. '
                                   'Check network or Hugging Face access; no random-weight fallback.') from e
            receipt.append(dict(repo=repo, revision=revision, file=filename,
                                bytes=file.stat().st_size, sha256=sha(file)))
    lock(folder/'upstream_receipt.json', receipt)
    return receipt


def verified_assets(folder):
    """An explicitly supplied asset directory must have a verified receipt."""
    p = folder/'upstream_receipt.json'
    if not p.exists():
        return download_assets(folder)
    receipt = read_json(p)
    expected = {(MODEL_REPO, MODEL_REV, f) for f in
                ('config.json', 'LICENSE', 'README.md', 'model.safetensors')}
    expected |= {(POSITION_REPO, POSITION_REV, f) for f in ('positions.json', 'README.md')}
    require({(r['repo'], r['revision'], r['file']) for r in receipt} == expected,
            'Asset manifest does not identify the pinned upstream revisions.')
    for r in receipt:
        f = folder/r['repo'].split('/')[-1]/r['file']
        require(f.is_file() and sha(f) == r['sha256'], f'Upstream asset changed: {f}')
    return receipt


def load_encoder(assets, cache, names, device):
    from braindecode.models import REVE
    from safetensors.torch import load_file
    cache.mkdir(parents=True, exist_ok=True)
    posfile = assets/'reve-positions/positions.json'
    shutil.copyfile(posfile, cache/'reve_positions.json')
    os.environ['REVE_POSITIONS_PATH'] = str(cache.resolve())
    cfg = read_json(assets/'reve-base/config.json')
    keys = ('embed_dim', 'depth', 'heads', 'head_dim', 'mlp_dim_ratio',
            'use_geglu', 'freqs', 'patch_size', 'patch_overlap')
    require(cfg['depth'] == 22 and cfg['embed_dim'] == 512, 'Unexpected REVE checkpoint architecture.')
    encoder = REVE(**{k: cfg[k] for k in keys}, n_chans=41, n_times=800,
                   n_outputs=3, sfreq=200., chs_info=None, on_non_divisible='crop',
                   attention_pooling=True)
    # Upstream is an encoder checkpoint. Removing the unused random head makes
    # strict=True require EVERY encoder tensor, with no random-weight fallback.
    encoder.final_layer = nn.Identity()
    weights = load_file(str(assets/'reve-base/model.safetensors'), device='cpu')
    encoder.load_state_dict(weights, strict=True)
    del weights
    names = [str(n).removeprefix('EEG ').split('-', 1)[0] for n in names]
    require(len(names) == len(set(names)) == 41, 'Need 41 distinct ordered EEG electrode names.')
    known = encoder._position_bank.mapping
    require(all(n in known for n in names), f'Unmapped REVE electrodes: {[n for n in names if n not in known]}')
    encoder.default_pos = encoder.get_positions(names).clone()
    encoder.requires_grad_(False).eval().to(device)
    return encoder


def preprocess(x):
    require(x.ndim == 3 and tuple(x.shape[1:]) == (41, 480), 'Expected raw 41x480 windows.')
    x = F.interpolate(x.float(), size=800, mode='linear', align_corners=False)
    std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return ((x-x.mean(dim=-1, keepdim=True))/std).clamp(-15., 15.)


def frozen_prefix(encoder, raw):
    """Exact Braindecode encoder operations through the frozen first20 blocks."""
    x = preprocess(raw)
    patches = x.unfold(2, encoder.patch_size, encoder.patch_size-encoder.patch_overlap)
    positions = type(encoder.fourier4d).add_time_patch(
        encoder.default_pos.unsqueeze(0).to(x.device), patches.shape[2])
    pe = encoder.ln(encoder.fourier4d(positions) + encoder.mlp4d(positions))
    x = encoder.to_patch_embedding(patches).flatten(1, 2) + pe
    for attn, ff in encoder.transformer.layers[:-2]:
        x = x + attn(x); x = x + ff(x)
    return x


class TailHead(nn.Module):
    def __init__(self, encoder, arm, channels=41, patches=4, dim=512):
        super().__init__()
        require(arm in ARMS, 'Unknown adaptation arm.')
        self.arm, self.channels, self.patches, self.dim = arm, channels, patches, dim
        self.tail = copy.deepcopy(encoder.transformer.layers[-2:])
        self.tail.requires_grad_(arm == 'last2_finetune')
        self.head = nn.Sequential(nn.LayerNorm(channels*dim), nn.Dropout(.25), nn.Linear(channels*dim, 3))

    def embedding(self, x):
        for attn, ff in self.tail:
            x = x + attn(x); x = x + ff(x)
        return x.reshape(len(x), self.channels, self.patches, self.dim).mean(2).flatten(1)

    def forward(self, x):
        return self.head(self.embedding(x))


def load_base(root):
    path = root/'sinc-screen-v1/sinc_screen_v1.py'
    require(path.is_file() and sha(path) == BASE_SHA, 'Original data/metric helper changed or is missing.')
    spec = importlib.util.spec_from_file_location('reve_checked_data_helper', path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ordered_channels(root, data, split, base, report):
    """Read the prepared TRAIN extractor's order and match cached training rows."""
    from neuralbench.data import Data
    from torch.utils.data import DataLoader
    cfg = base.read_json(base.input_sources(root, split)['config'])['data']
    cfg.update(num_workers=0, persistent_workers=False, prefetch_factor=None)
    loaders = Data(**cfg).prepare()
    original = loaders['train']
    mapping = original.dataset.extractors['neuro']._channels
    names = [k for k, v in sorted(mapping.items(), key=lambda kv: kv[1])]
    require(len(names) == 41 and sorted(mapping.values()) == list(range(41)), 'Unexpected electrode map.')
    for part in ('train', 'val'):
        loader = loaders[part]
        order = loader.dataset.extractors['neuro']._channels
        require(order == mapping, 'Training/validation electrode orders disagree.')
    loader = DataLoader(original.dataset, batch_size=4, shuffle=False, num_workers=0,
                        collate_fn=original.collate_fn, generator=torch.Generator().manual_seed(0))
    first = next(iter(loader))
    np.testing.assert_array_equal(first.data['neuro'].cpu().numpy(), data['train_x'][:4])
    np.testing.assert_array_equal(first.data['target'].argmax(1).cpu().numpy(), data['train_y'][:4])
    lock(report/f'split{split}_channel_order.json', dict(names=names, first_four_training_windows_match=True))
    del loaders, loader, original, first
    return names


def reference_predictions(root, split, data, groups, base):
    short, long = [], []
    earlier = read_json(root/'sinc-multiscale-check-v1/decision.json')['prediction_inputs']
    for seed in (33, 34, 35, 36, 37):
        for stage, values in [('sinc-headnorm-v1', short), ('sinc-targeted-tuning-v1/kernel65', long)]:
            folder = root/stage/f'split{split}_seed{seed}'
            path = folder/'validation_predictions.npz'
            expected = (read_json(folder/'score.json')['predictions_sha256'] if stage == 'sinc-headnorm-v1'
                        else next(v['kernel65_sha256'] for v in earlier if v['split'] == split and v['seed'] == seed))
            require(sha(path) == expected, 'Reviewed Sinc prediction file changed.')
            p = base.load_npz(path)
            for key, expected_array in [('target', data['val_y']), ('groups', groups),
                                         ('stream', data['val_stream']), ('subject', data['val_subject'])]:
                np.testing.assert_array_equal(p[key], expected_array)
            values.append(p['probability'])
    return (np.mean(short, axis=0)+np.mean(long, axis=0))*.5


def cached_prefix(encoder, x, folder, part, fingerprint, device):
    path, done = folder/f'{part}_prefix.npy', folder/f'{part}_prefix.json'
    cfg = dict(fingerprint=fingerprint, part=part, shape=[len(x), 164, 512], dtype='float32',
               batch=1 if part == 'val' else 8)
    if path.exists() and done.exists():
        saved = read_json(done)
        require(saved['config'] == cfg and saved['sha256'] == sha(path), 'Prefix cache changed.')
        return np.load(path, mmap_mode='r', allow_pickle=False)
    temp = path.with_suffix('.partial.npy')
    folder.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32, shape=tuple(cfg['shape']))
    begin, last_print = time.monotonic(), 0.
    encoder.eval()
    with torch.inference_mode():
        for i in range(0, len(x), cfg['batch']):
            raw = torch.as_tensor(np.array(x[i:i+cfg['batch']], copy=True), device=device)
            z = frozen_prefix(encoder, raw).cpu().numpy()
            require(np.isfinite(z).all(), 'Nonfinite pretrained features.')
            output[i:i+len(z)] = z
            if time.monotonic()-last_print > 15 or i+len(z) == len(x):
                print(f'EXTRACT {part}: {i+len(z)}/{len(x)} ({time.monotonic()-begin:.0f}s)', flush=True)
                last_print = time.monotonic()
    output.flush(); del output
    temp.replace(path)
    write_json(done, dict(config=cfg, sha256=sha(path), seconds=time.monotonic()-begin))
    return np.load(path, mmap_mode='r', allow_pickle=False)


def training_snapshot(model, optimizer, generator, epoch, history, fingerprint):
    return dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                optimizer=copy.deepcopy(optimizer.state_dict()), epoch=epoch, history=history,
                fingerprint=fingerprint, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy_rng=np.random.get_state(), python_rng=random.getstate(), loader_rng=generator.get_state())


def fit(model, x, y, folder, fingerprint, device, epochs=EPOCHS, stop_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    last, final = folder/'last.pt', folder/'final.pt'
    optimizer = torch.optim.AdamW([
        {'params': model.head.parameters(), 'lr': .001},
        {'params': [p for p in model.tail.parameters() if p.requires_grad], 'lr': .00001}], weight_decay=.01)
    generator = torch.Generator().manual_seed(SEED)
    start, history = 0, []
    if final.exists():
        saved = torch.load(final, map_location='cpu', weights_only=True)
        require(saved['fingerprint'] == fingerprint and saved['epoch'] == epochs, 'Final checkpoint identity differs.')
        model.load_state_dict(saved['model'], strict=True)
        return saved['history']
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        require(saved['fingerprint'] == fingerprint, 'Resume recipe differs.')
        model.load_state_dict(saved['model'], strict=True); optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng']: torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng'])
        generator.set_state(saved['loader_rng'].cpu())
        start, history = saved['epoch'], saved['history']
        del saved
    trainable = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(start, epochs):
        model.train()
        order = torch.randperm(len(y), generator=generator).numpy()
        loss_total, begin = 0., time.monotonic()
        for i in range(0, len(y), 64):
            indices = order[i:i+64]
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(indices), 8):
                idx = indices[j:j+8]
                xb = torch.from_numpy(np.array(x[idx], dtype=np.float32, copy=True)).to(device)
                yb = torch.as_tensor(np.array(y[idx], dtype=np.int64), device=device)
                loss = F.cross_entropy(model(xb), yb, reduction='sum')/len(indices)
                require(bool(torch.isfinite(loss)), 'Nonfinite loss; experiment stopped.')
                loss.backward(); loss_total += float(loss.detach())*len(indices)
            nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
        row = dict(epoch=epoch+1, training_loss=loss_total/len(y), seconds=time.monotonic()-begin)
        history.append(row)
        print(f'{folder.name}: epoch {epoch+1}/{epochs}, train CE={row["training_loss"]:.5f}, '
              f'{row["seconds"]:.1f}s', flush=True)
        save_torch(last, training_snapshot(model, optimizer, generator, epoch+1, history, fingerprint))
        if stop_after is not None and epoch+1 == stop_after:
            return history
    save_torch(final, dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                          epoch=epochs, history=history, fingerprint=fingerprint))
    return history


def predict_prefix(model, x, device):
    model.eval(); result = []
    with torch.inference_mode():
        for i in range(len(x)):
            z = torch.from_numpy(np.array(x[i:i+1], dtype=np.float32, copy=True)).to(device)
            result.append(model(z).softmax(1).cpu().numpy())
    return np.concatenate(result)


def verify_encoder(encoder, device):
    """Verify the computational cut against real full-encoder outputs."""
    seed_all(73)
    x = torch.randn(2, 41, 480, device=device)*13
    tail = TailHead(encoder, 'linear_probe').to(device).eval()
    with torch.inference_mode():
        full = encoder(preprocess(x), return_features=True)['features'].mean(2).flatten(1)
        cut = tail.embedding(frozen_prefix(encoder, x))
    torch.testing.assert_close(full, cut, rtol=2e-5, atol=2e-5)
    require(full.shape == (2, 41*512), 'Wrong pretrained representation shape.')
    # Only each current window is used by preprocessing: another window cannot change it.
    torch.testing.assert_close(preprocess(x[:1]), preprocess(x)[:1], rtol=0., atol=0.)
    before = state_hash(encoder)
    with torch.inference_mode(): encoder(preprocess(x[:1]), return_features=True)
    require(state_hash(encoder) == before, 'Pretrained encoder changed during inference.')
    result = dict(full_vs_cut_max_difference=float((full-cut).abs().max()), strict_weight_load=True,
                  pretrained_parameters=sum(p.numel() for p in encoder.parameters()),
                  preprocessing_window_independent=True, inference_state_unchanged=True)
    del tail, full, cut, x
    return result


def summarize(records, base, metric, report):
    rows, cell_rows, decisions = [], [], []
    for arm in ARMS:
        for kind in ('standalone', 'blend50'):
            old_all, new_all, gains = [], [], []
            for split, r in records.items():
                old = base.cells(metric, r['y'], r['reference'], r['groups'])
                probability = r[arm] if kind == 'standalone' else (r[arm]+r['reference'])*.5
                new = base.cells(metric, r['y'], probability, r['groups'])
                gain = float(100*(new-old).mean()); gains.append(gain)
                rows.append(dict(arm=arm, candidate=kind, split=split, cells=len(old),
                                 reference=float(old.mean()), validation=float(new.mean()), gain_pp=gain))
                for key, a, b in zip(np.unique(r['groups'], axis=0), old, new):
                    cell_rows.append(dict(arm=arm, candidate=kind, split=split, subject=key[0],
                                          session=key[1], interface=key[2], reference=float(a), validation=float(b)))
                old_all.extend(old); new_all.extend(new)
            reference, proposed = float(np.mean(old_all)), float(np.mean(new_all))
            require(abs(reference-.6089151551541083) < 1e-10, 'Current 60.89% reference does not reproduce.')
            gain = 100*(proposed-reference)
            decisions.append(dict(arm=arm, candidate=kind, reference=reference, validation=proposed,
                                  gain_pp=gain, improved_splits=sum(g>0 for g in gains),
                                  worst_split_gain_pp=min(gains),
                                  warrants_confirmation=bool(gain>=.5 and sum(g>0 for g in gains)>=2 and min(gains)>=-2)))
    eligible = [d for d in decisions if d['warrants_confirmation']]
    decision = dict(status='CONFIRM_PROMISING_ARM' if eligible else 'KEEP_CURRENT_SINC',
                    preferred=max(eligible, key=lambda d:d['validation']) if eligible else None,
                    candidates=decisions, new_runs=6, sealed_score=None, uploaded=False,
                    interpretation=PROTOCOL['limits'])
    pd.DataFrame(rows).to_csv(report/'split_summary.csv', index=False)
    pd.DataFrame(cell_rows).to_csv(report/'cell_scores.csv', index=False)
    write_json(report/'decision.json', decision)
    print(pd.DataFrame(decisions).to_string(index=False), flush=True)
    print('ALL 6 REVE TRANSFER SCREEN RUNS COMPLETE', flush=True)
    print('REPORTS:', report, flush=True)


def run(args):
    require(sys.platform.startswith('linux'), 'Run the experiment inside the existing Ubuntu/WSL environment.')
    require(torch.cuda.is_available(), 'CUDA is unavailable in this Python environment.')
    base = load_base(args.root)
    configure()
    expected_env = read_json(args.root/'sinc-confirm-v1/environment.json')
    require(sha(args.root/'official-competition/benchmark_utils/metrics.py') == expected_env['metric_sha256'],
            'Official scoring implementation changed since the baseline.')
    for package in ('torch', 'numpy', 'braindecode', 'neuralbench'):
        require(importlib.metadata.version(package) == expected_env[package],
                f'Training environment changed: {package}; retain the existing experiment environment.')
    home = Path.home()/'neuroai-track2'
    work, report = home/NAME, args.root/NAME
    work.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    assets = args.assets or work/'assets'
    upstream = verified_assets(assets)
    env = {k:importlib.metadata.version(k) for k in ('torch','numpy','braindecode','neuralbench','safetensors')}
    from braindecode.models import REVE
    env['reve_source_sha256'] = sha(Path(inspect.getfile(REVE)))
    identity = dict(script_sha256=sha(Path(__file__)), base_sha256=BASE_SHA,
                    metric_sha256=sha(args.root/'official-competition/benchmark_utils/metrics.py'),
                    upstream=upstream)
    lock(report/'protocol.json', PROTOCOL); lock(report/'environment.json', env)
    lock(report/'source_identity.json', identity)
    if Path(__file__).resolve() != (report/Path(__file__).name).resolve():
        shutil.copyfile(__file__, report/Path(__file__).name)
    shutil.copyfile(assets/'reve-base/LICENSE', report/'REVE_LICENSE.txt')
    shutil.copyfile(assets/'reve-base/README.md', report/'REVE_MODEL_CARD.md')
    write_json(report/'external_model_provenance.json', dict(
        model=MODEL_REPO, revision=MODEL_REV, author='BRAIN / IMT Atlantique and collaborators',
        paper='https://arxiv.org/abs/2510.21585', license='REVE Responsible Use License v1.0',
        original_training='Authors report >60,000 hours, 92 datasets, 25,000 subjects; see paper corpus listing.',
        our_additional_raw_data='None; existing permitted public PROTEUS training participants only.',
        modified=True, modifications='Train classification head; optional last-two-block fine-tuning.',
        original_model_endorsement=False, inference='Current 4-second EEG window only',
        final_submission_disclosure='Include upstream notices/corpus references and measured training compute.'))
    metric = base.official_metrics(args.root)
    records = {}
    for split in (1,2,3):
        print(f'\n===== REVE SCREEN SPLIT {split}/3 =====', flush=True)
        data, _, groups, _, data_digest = base.prepare_split(args.root, home/'sinc-screen-v1', report, split)
        reference = reference_predictions(args.root, split, data, groups, base)
        names = ordered_channels(args.root, data, split, base, report)
        encoder = load_encoder(assets, work/'position_cache', names, 'cuda')
        check = verify_encoder(encoder, 'cuda')
        write_json(report/f'split{split}_encoder_check.json', check)
        cache_config = dict(data_digest=data_digest, names=names, upstream=upstream,
                            protocol=PROTOCOL, environment=env, source_identity=identity)
        fingerprint = digest(cache_config)
        cache = work/f'split{split}_cache'
        train = cached_prefix(encoder, data['train_x'], cache, 'train', fingerprint, 'cuda')
        val = cached_prefix(encoder, data['val_x'], cache, 'val', fingerprint, 'cuda')
        r = dict(y=data['val_y'], groups=groups, reference=reference)
        initial_states = []
        for arm in ARMS:
            tag = f'split{split}_seed{SEED}_{arm}'
            output, folder = report/tag, work/tag
            output.mkdir(parents=True, exist_ok=True)
            seed_all(SEED)
            model = TailHead(encoder, arm).to('cuda')
            initial = state_hash(model); initial_states.append(initial)
            require(len(set(initial_states)) == 1, 'Adaptation arms did not start from identical weights.')
            initial_tail = state_hash(model.tail)
            lock(output/'initialization.json', dict(state_sha256=initial,
                 parameters=sum(p.numel() for p in model.parameters()),
                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            cfg = dict(protocol=PROTOCOL, split=split, arm=arm, cache_fingerprint=fingerprint,
                       initial_state_sha256=initial, environment=env)
            lock(output/'config.json', cfg)
            begin = time.monotonic()
            history = fit(model, train, data['train_y'], folder, digest(cfg), 'cuda')
            tail_changed = state_hash(model.tail) != initial_tail
            require(tail_changed == (arm == 'last2_finetune'), 'Frozen/trainable tail check failed.')
            model.eval(); before = state_hash(model)
            probability = predict_prefix(model, val, 'cuda')
            # Independently recompute raw-window prefixes for a deterministic subset.
            with torch.inference_mode():
                for idx in np.unique(np.linspace(0, len(val)-1, 5, dtype=int)):
                    raw = torch.as_tensor(data['val_x'][idx:idx+1], device='cuda')
                    actual = model(frozen_prefix(encoder, raw)).softmax(1).cpu().numpy()[0]
                    np.testing.assert_allclose(actual, probability[idx], rtol=1e-5, atol=1e-6)
                    require(int(actual.argmax()) == int(probability[idx].argmax()), 'Raw/cache prediction mismatch.')
            require(state_hash(model) == before, 'Inference modified trained weights.')
            values = base.cells(metric, data['val_y'], probability, groups)
            base.save_npz(output/'validation_predictions.npz', probability=probability,
                          target=data['val_y'], groups=groups, stream=data['val_stream'], subject=data['val_subject'])
            pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
            write_json(output/'score.json', dict(validation=float(values.mean()),
                official_cells=len(values), completed_epochs=EPOCHS, checkpoint=str(folder/'final.pt'),
                checkpoint_sha256=sha(folder/'final.pt'), final_state_sha256=before,
                tail_changed=tail_changed, raw_cache_subset_check_passed=True, inference_state_unchanged=True,
                elapsed_this_invocation_seconds=time.monotonic()-begin,
                training_seconds=sum(h['seconds'] for h in history),
                predictions_sha256=sha(output/'validation_predictions.npz')))
            r[arm] = probability
            print(f'{tag}: OFFICIAL VALIDATION {100*values.mean():.3f}%', flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        require(initial_states[0] == initial_states[1], 'Adaptation arms did not start from identical weights.')
        records[split] = r
        del encoder, train, val, data; gc.collect(); torch.cuda.empty_cache()
    summarize(records, base, metric, report)


def self_test():
    # Test freeze semantics, training effect, and exact continuation without network.
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.layers = nn.ModuleList([nn.ModuleList([
                nn.Linear(6,6), nn.Sequential(nn.Linear(6,12), nn.GELU(), nn.Linear(12,6))]) for _ in range(3)])
    configure(); seed_all(33)
    encoder = Encoder()
    rng = np.random.default_rng(8)
    x, y = rng.normal(size=(13,6,6)).astype(np.float32), np.arange(13)%3
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ARMS:
            seed_all(SEED); full = TailHead(encoder, arm, 3,2,6).to(device)
            initial = state_hash(full.tail)
            fit(full, x,y,Path(tmp)/arm/'full',arm,device,epochs=2)
            seed_all(SEED); resumed = TailHead(encoder, arm,3,2,6).to(device)
            fit(resumed,x,y,Path(tmp)/arm/'resume',arm,device,epochs=2,stop_after=1)
            fit(resumed,x,y,Path(tmp)/arm/'resume',arm,device,epochs=2)
            require(state_hash(full)==state_hash(resumed),'Synthetic resume does not reproduce uninterrupted training.')
            require((state_hash(full.tail)!=initial)==(arm=='last2_finetune'),'Wrong frozen parameters.')
            p=predict_prefix(full,x,device)
            require(p.shape==(13,3) and np.isfinite(p).all(),'Invalid predictions.')
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
    print('REVE TRAINING SELF-TEST PASSED (synthetic signals only)',flush=True)


def check_model(args):
    configure()
    assets = args.assets or Path(__file__).resolve().parent/'.reve-assets'
    receipt = verified_assets(assets)
    # Channel names for a synthetic layout; real training derives order from its extractor.
    bank = read_json(assets/'reve-positions/positions.json')
    names = list(bank)[:41]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cache=Path(__file__).resolve().parent/'.reve-model-check'
    encoder=load_encoder(assets,cache,names,device)
    result=verify_encoder(encoder,device)
    result.update(device=device,upstream=receipt)
    write_json(cache/'check.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='upstream'},indent=2))
    print('REVE PRETRAINED MODEL CHECK PASSED',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--assets',type=Path,help='Pinned upstream asset directory (optional).')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--check-model',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    elif args.check_model:check_model(args)
    else:run(args)


if __name__=='__main__':
    main()
