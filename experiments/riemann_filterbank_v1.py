#!/usr/bin/env python3
"""Train-only filter-bank covariance/tangent-space decoding on existing splits.

Three existing participant splits x five fixed L2 settings = 15 deterministic
logistic-regression fits, NOT 15 independent seed replications. Compare each
classifier alone and a fixed 25% blend with the verified 10-member Sinc model.
No new data, session adaptation, test scoring, model packaging or upload.
"""
import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

NAME='riemann-filterbank-v1'
HELPER_SHA='6e7687aff0433c485e4cf7743a09c87dab3b8d1c31f172f3d6994cc1d448b658'
BANDS=((4.,8.),(8.,13.),(13.,30.),(30.,45.))
C_VALUES=(.0001,.001,.01,.1,1.)
PROTOCOL=dict(
    version=NAME,splits=[1,2,3],inverse_l2_strength=list(C_VALUES),
    fits=15,interpretation='3 participant splits x 5 regularization settings; deterministic fits, not seed replications',
    bands=[list(b) for b in BANDS],sfreq=120.,input_shape=[41,480],
    filter='fourth-order Butterworth SOS; forward-backward inside each supplied window only',
    covariance='OAS per window/band, divide by mean diagonal, add 1e-6 identity',
    features='Riemann tangent vector plus log mean diagonal for each band; total 3448 features',
    tangent_reference='geometric mean of original training covariances only',tsupdate=False,
    scaling='StandardScaler fit on original training features only',
    classifier='multinomial logistic regression, L2, lbfgs, max_iter5000, tol1e-6, no class weighting',
    candidates=['riemann_only','sinc75_riemann25'],blend_weight=.25,weight_search=False,
    current_reference='verified constrained kernel33_5 + original kernel65_5, equal weights',
    data='same original six-person training groups',external_data=False,test_scoring=False,
    inference='stateless, one complete observed 4-second window at a time',
    gate=dict(min_gain_pp=.5,min_improved_splits=2,min_worst_split_gain_pp=-2.),
    limitations='Exploratory hyperparameter screening on previously used development participants. '
                'Five C values are not five replications, and folds share participants. '
                'The screening gate is not a significance test or a sealed-score guarantee.'
)


def require(ok,message):
    if not ok:raise RuntimeError(message)


def dependencies(root):
    path=root/'sinc-headnorm-package-v1/build_sinc_headnorm_v1.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_SHA,'Verified reference helper changed.')
    spec=importlib.util.spec_from_file_location('riemann_verified_package',path)
    package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    builder,head,base=package.dependencies(root)
    return package,builder,head,base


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


def array_hash(arrays):
    h=hashlib.sha256()
    for key,value in sorted(arrays.items()):
        a=np.ascontiguousarray(value)
        h.update(key.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()


def covariance_band(x,sos):
    require(x.ndim==3 and x.shape[1:]==(41,480) and np.isfinite(x).all(),'Expected finite N x 41 x 480 signals.')
    covariances=[];powers=[]
    for start in range(0,len(x),32):
        filtered=sosfiltfilt(sos,np.asarray(x[start:start+32],dtype=np.float64),axis=-1)
        cov=Covariances(estimator='oas').transform(filtered)
        power=np.maximum(np.trace(cov,axis1=1,axis2=2)/41.,1e-12)
        cov=cov/power[:,None,None]+np.eye(41)[None]*1e-6
        require(np.isfinite(cov).all(),'Nonfinite covariance.')
        covariances.append(cov);powers.append(np.log(power)[:,None])
    return np.concatenate(covariances),np.concatenate(powers)


def make_features(x,model=None):
    """With model=None, fit on supplied TRAIN X; otherwise frozen transform."""
    fit=model is None;state={} if fit else model
    vectors=[];fit_warnings=[]
    before=None if fit else array_hash(model)
    for i,band in enumerate(BANDS):
        sos=butter(4,band,btype='bandpass',fs=120.,output='sos') if fit else state[f'sos_{i}']
        cov,power=covariance_band(x,sos)
        ts=TangentSpace(metric='riemann',tsupdate=False)
        if fit:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                vector=ts.fit_transform(cov)
            fit_warnings.extend(str(w.message) for w in caught)
            state[f'sos_{i}']=sos.copy();state[f'reference_{i}']=ts.reference_.copy()
        else:
            ts.reference_=state[f'reference_{i}'].copy()
            vector=ts.transform(cov)
        require(vector.shape==(len(x),861) and np.isfinite(vector).all(),'Invalid tangent-space features.')
        vectors.extend([vector,power])
    features=np.concatenate(vectors,axis=1)
    require(features.shape==(len(x),3448) and np.isfinite(features).all(),'Unexpected feature dimensions.')
    if fit:
        scaler=StandardScaler().fit(features)
        state['feature_mean']=scaler.mean_.copy();state['feature_scale']=scaler.scale_.copy()
    features=(features-state['feature_mean'])/state['feature_scale']
    require(np.isfinite(features).all(),'Nonfinite scaled features.')
    if not fit:require(before==array_hash(model),'Inference modified fitted preprocessing.')
    return features,state,fit_warnings


def probability_from_features(features,model):
    require(np.array_equal(model['classes'],[0,1,2]),'Unexpected class order.')
    p=softmax(features@model['coef'].T+model['intercept'],axis=1)
    require(p.shape==(len(features),3) and np.isfinite(p).all(),'Invalid probabilities.')
    return p


def predict_windowwise(x,model):
    return np.concatenate([probability_from_features(make_features(x[i:i+1],model)[0],model) for i in range(len(x))])


def fit_classifier(features,y,c):
    require(np.array_equal(np.unique(y),[0,1,2]),'Training group must contain all three classes.')
    clf=LogisticRegression(C=c,solver='lbfgs',max_iter=5000,tol=1e-6,random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        clf.fit(features,y)
    require(not any(issubclass(w.category,ConvergenceWarning) for w in caught),'Logistic regression did not converge; do not compare an unfinished fit.')
    require(np.max(clf.n_iter_)<5000,'Optimizer reached its iteration limit.')
    return clf,[str(w.message) for w in caught]


def prepare_features(base,root,work,output,split,raw,identity):
    folder=output/f'split{split}_features';folder.mkdir(parents=True,exist_ok=True)
    cache=work/f'split{split}_features.npz';preprocessor=folder/'preprocessor.npz';done_file=folder/'DONE.json'
    base.lock_json(folder/'config.json',identity);fingerprint=base.digest_json(identity)
    if done_file.exists():
        done=base.read_json(done_file)
        require(done['fingerprint']==fingerprint and base.digest_file(cache)==done['cache_sha256'] and
                base.digest_file(preprocessor)==done['preprocessor_sha256'],'Feature cache changed.')
        feature=base.load_npz(cache);params=base.load_npz(preprocessor)
        require(done['stream_check_passed'],'Cached features have not passed streaming check.')
        print(f'split{split}: reusing verified features',flush=True)
        return feature,params,done
    print(f'split{split}: estimating four tangent references from TRAINING windows only',flush=True)
    train,params,fit_warnings=make_features(raw['train_x'])
    val,_,_=make_features(raw['val_x'],params)
    state=array_hash(params)
    streamed=[]
    for i in range(len(raw['val_x'])):
        streamed.append(make_features(raw['val_x'][i:i+1],params)[0])
        if (i+1)%200==0:print(f'split{split}: single-window check {i+1}/{len(raw["val_x"])}',flush=True)
    streamed=np.concatenate(streamed)
    np.testing.assert_allclose(val,streamed,rtol=1e-7,atol=1e-7)
    require(array_hash(params)==state,'Validation changed the preprocessor.')
    feature=dict(train=train,val=val,streamed_val=streamed)
    base.save_npz(cache,**feature);base.save_npz(preprocessor,**params)
    done=dict(fingerprint=fingerprint,cache_sha256=base.digest_file(cache),preprocessor_sha256=base.digest_file(preprocessor),
              training_windows=len(train),validation_windows=len(val),features=train.shape[1],stream_check_passed=True,
              max_stream_feature_difference=float(np.max(np.abs(val-streamed))),fitted_on_training_only=True,fit_warnings=fit_warnings)
    base.write_json(done_file,done)
    return feature,params,done


def summarize(base,metric,output,records,current):
    rows,cell_rows,decisions=[],[],[]
    for c in C_VALUES:
        for mode in PROTOCOL['candidates']:
            old_all,new_all=[],[]
            for split,r in records.items():
                oldp=(r['short'].mean(0)+r['long'].mean(0))*.5
                proposed=r['new'][c] if mode=='riemann_only' else .75*oldp+.25*r['new'][c]
                a=base.cells(metric,r['y'],oldp,r['groups']);b=base.cells(metric,r['y'],proposed,r['groups'])
                old_all.extend(a.tolist());new_all.extend(b.tolist())
                rows.append(dict(C=c,candidate=mode,split=split,cells=len(a),current=float(a.mean()),
                                 validation=float(b.mean()),gain_pp=float(100*(b-a).mean())))
                for key,old,new in zip(np.unique(r['groups'],axis=0),a,b):
                    cell_rows.append(dict(C=c,candidate=mode,split=split,subject=key[0],session=key[1],interface=key[2],
                                          current=float(old),validation=float(new),gain_pp=float(100*(new-old))))
            require(abs(float(np.mean(old_all))-current)<1e-12,'Current Sinc reference changed.')
            subset=[r for r in rows if r['C']==c and r['candidate']==mode]
            score=float(np.mean(new_all));gain=100*(score-current);wins=sum(r['gain_pp']>0 for r in subset)
            worst=min(r['gain_pp'] for r in subset)
            decisions.append(dict(C=c,candidate=mode,validation=score,current=current,gain_pp=gain,
                                  improved_splits=wins,worst_split_gain_pp=worst,
                                  passes_gate=bool(gain>=.5 and wins>=2 and worst>=-2)))
    eligible=[v for v in decisions if v['passes_gate']]
    highest=max(decisions,key=lambda v:v['validation'])
    selected=max(eligible,key=lambda v:v['validation']) if eligible else None
    decision=dict(status='CANDIDATE_FOR_REVIEW' if selected else 'KEEP_CURRENT_HEADNORM',current=current,
                  preferred=selected if selected else 'current',highest_new_observed=highest,candidates=decisions,
                  completed_fits=15,participant_splits=3,hyperparameter_values=5,random_seed_replications=0,
                  uploaded=False,sealed_score=None,limitations=PROTOCOL['limitations'])
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'split_summary.csv',index=False)
    pd.DataFrame(cell_rows).to_csv(output/'cell_scores.csv',index=False)
    base.write_json(output/'decision.json',decision)
    print(pd.DataFrame(decisions).to_string(index=False));print(json.dumps(decision,indent=2))
    return decision


def run(root):
    package,builder,head,base=dependencies(root)
    env={name:importlib.metadata.version(name) for name in ('numpy','scipy','scikit-learn','pyriemann')}
    home=Path.home()/'neuroai-track2';work=home/NAME;output=root/NAME
    work.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    script_sha=base.digest_file(Path(__file__))
    base.lock_json(output/'protocol.json',PROTOCOL);base.lock_json(output/'environment.json',env)
    base.lock_json(output/'source_identity.json',dict(script_sha256=script_sha,helper_sha256=HELPER_SHA,
                   reference_sha256=base.digest_file(root/'sinc-headnorm-v1/decision.json')))
    if Path(__file__).resolve()!=(output/Path(__file__).name).resolve():shutil.copyfile(__file__,output/Path(__file__).name)
    records,current=references(root,output/'reference-audit',package,builder,head,base)
    metric=base.official_metrics(root)
    print(f'CURRENT VERIFIED REFERENCE: {current:.6%}',flush=True)
    print('15 deterministic fits = 3 participant splits x 5 regularization settings, not 15 random-seed replications.',flush=True)
    for split in (1,2,3):
        raw,_,groups,_,data_digest=base.prepare_split(root,home/'sinc-screen-v1',output,split)
        r=records[split]
        for key in ('y','stream','subject'):np.testing.assert_array_equal(raw[f'val_{key}'],r[key])
        np.testing.assert_array_equal(groups.astype(str),r['groups'])
        require(base.read_json(root/'sinc-headnorm-v1'/f'split{split}_seed33/config.json')['data_digest']==data_digest,'Reference data changed.')
        identity=dict(protocol=PROTOCOL,split=split,data_digest=data_digest,environment=env,script_sha256=script_sha)
        features,params,feature_done=prepare_features(base,root,work,output,split,raw,identity)
        r['new']={}
        for c in C_VALUES:
            folder=output/f'split{split}_C{c:g}';folder.mkdir(parents=True,exist_ok=True)
            config=dict(identity,C=c,feature_cache_sha256=feature_done['cache_sha256'],preprocessor_sha256=feature_done['preprocessor_sha256'])
            base.lock_json(folder/'config.json',config);fingerprint=base.digest_json(config)
            model_file=folder/'model.npz';prediction_file=folder/'validation_predictions.npz';done_file=folder/'DONE.json'
            if done_file.exists():
                done=base.read_json(done_file)
                require(done['fingerprint']==fingerprint and base.digest_file(model_file)==done['model_sha256'] and
                        base.digest_file(prediction_file)==done['predictions_sha256'],'Completed model/predictions changed.')
                p=base.load_npz(prediction_file)
                for key,value in [('target',r['y']),('groups',r['groups']),('stream',r['stream']),('subject',r['subject'])]:
                    np.testing.assert_array_equal(p[key],value)
                probability=p['probability'];print(f'SKIP completed split{split} C={c:g}',flush=True)
            else:
                began=time.perf_counter();clf,fit_warnings=fit_classifier(features['train'],raw['train_y'].astype(np.int64),c)
                model=dict(params,coef=clf.coef_.copy(),intercept=clf.intercept_.copy(),classes=clf.classes_.copy())
                probability=probability_from_features(features['val'],model)
                np.testing.assert_allclose(probability,clf.predict_proba(features['val']),rtol=1e-10,atol=1e-10)
                stream_probability=probability_from_features(features['streamed_val'],model)
                np.testing.assert_allclose(probability,stream_probability,rtol=1e-7,atol=1e-7)
                require(np.array_equal(probability.argmax(1),stream_probability.argmax(1)),'Batch1 predictions disagree.')
                base.save_npz(model_file,**model);loaded=base.load_npz(model_file)
                np.testing.assert_array_equal(probability,probability_from_features(features['val'],loaded))
                np.testing.assert_allclose(predict_windowwise(raw['val_x'][:3],loaded),probability[:3],rtol=1e-7,atol=1e-7)
                base.save_npz(prediction_file,probability=probability,target=r['y'],groups=r['groups'],stream=r['stream'],subject=r['subject'])
                done=dict(fingerprint=fingerprint,model_sha256=base.digest_file(model_file),predictions_sha256=base.digest_file(prediction_file),
                          C=c,solver_iterations=clf.n_iter_.tolist(),training_windows=len(raw['train_y']),features=3448,
                          seconds=time.perf_counter()-began,stream_check_passed=True,serialization_check_passed=True,
                          fit_warnings=fit_warnings,validation=float(base.cells(metric,r['y'],probability,r['groups']).mean()))
                base.write_json(done_file,done)
                print(f'FIT split{split} C={c:g}: standalone {done["validation"]:.3%}, {done["seconds"]:.1f}s',flush=True)
            r['new'][c]=probability
        del raw,features,params;gc.collect()
    summarize(base,metric,output,records,current)
    print('\nRIEMANN FILTERBANK CHECK COMPLETE')
    print(f'REPORTS: {output}')
    print('No upload or test scoring. Existing checkpoints/submissions were preserved.')


def self_test(root):
    package,builder,head,base=dependencies(root)
    rng=np.random.default_rng(170)
    x=rng.normal(0,10,(18,41,480)).astype(np.float32);x[:,1]=x[:,0]*.7+x[:,1]*.3
    y=(np.arange(18)%3).astype(np.int64);validation=rng.normal(1,12,(5,41,480)).astype(np.float32)
    train,params,_=make_features(x);state=array_hash(params)
    feature,_,_=make_features(validation,params)
    streamed=np.concatenate([make_features(validation[i:i+1],params)[0] for i in range(5)])
    np.testing.assert_allclose(feature,streamed,rtol=1e-7,atol=1e-7)
    altered=validation.copy();altered[1:]*=100
    np.testing.assert_array_equal(feature[:1],make_features(altered,params)[0][:1])
    require(array_hash(params)==state,'Validation changed training-fitted statistics.')
    clf,_=fit_classifier(train,y,.01)
    model=dict(params,coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_)
    probability=probability_from_features(feature,model)
    np.testing.assert_allclose(probability,clf.predict_proba(feature),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(probability,predict_windowwise(validation,model),rtol=1e-7,atol=1e-7)
    with tempfile.TemporaryDirectory() as temporary:
        p=Path(temporary);base.save_npz(p/'model.npz',**model);loaded=base.load_npz(p/'model.npz')
        np.testing.assert_array_equal(probability,probability_from_features(feature,loaded))
        records,current=references(root,p/'reference',package,builder,head,base)
        for r in records.values():
            old=(r['short'].mean(0)+r['long'].mean(0))*.5;r['new']={c:old.copy() for c in C_VALUES}
        with contextlib.redirect_stdout(io.StringIO()):decision=summarize(base,base.official_metrics(root),p/'summary',records,current)
        require(all(abs(v['validation']-current)<1e-12 for v in decision['candidates']),'Null scorer changed reference.')
    print('RIEMANN FILTERBANK SELF-TEST PASSED: 3448 finite features, train-only statistics, batch1/future independence, classifier export and official score.')
    print('Synthetic training inputs only; not a new competition score.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/c/neuroai-track2'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.self_test:self_test(args.root)
        else:run(args.root)


if __name__=='__main__':main()
