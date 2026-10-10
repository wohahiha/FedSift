from __future__ import annotations

import copy
import json
import time
import numpy as np
from .common import OUT,ROOT,read,save,protocol,project,changed,digest,now,protect
from .prepare import initialize,REFERENCE
from .kernel import train,normals,calibrate,validate_data
from .space import roster,prior_quantiles
from .accounting import calibrate as stable_calibrate
from fedsift import reference_training as training, reference_training as legacy_run
from fedsift.reference_training import schedule_key

def run_validation():
    paths=initialize(); p=protocol(); p['noise_mode']='legacy_v1'
    reference=read(REFERENCE/'study_freeze.json')
    accounts=read(REFERENCE/'accounting.json')
    comparisons=[]; scaling=[]; elapsed=[]
    for ds in p['datasets']:
        for fold in range(5):
            job=next(j for j in reference['jobs'] if j['dataset']==ds and j['outer_fold']==fold and j['outputs'][0]['method']=='original')
            data=read(paths[f'dev/{ds}/0/{fold}/{job["inner_fold"]}'])
            cfg=job['config']; acc=accounts[schedule_key(cfg,8)]
            for rule in ('full','simple','sift'):
                config=project(cfg,rule)
                old=training.train(legacy_run.training_inputs(data),config,job['seed'],reference['protocol'],acc)
                new=train(data,config,job['seed'],p,acc,trace=True)
                fields=('parameters_before','aggregate_delta','proposal','first_after','second_after','parameters_after')
                maximum=0.
                for a,b in zip(old['round_trace'],new['round_trace']):
                    assert a['alpha']==b['alpha'],(ds,fold,rule,'alpha')
                    for key in fields:
                        error=float(np.max(np.abs(np.asarray(a[key])-b[key])))
                        maximum=max(maximum,error)
                        np.testing.assert_allclose(a[key],b[key],rtol=1e-11,atol=1e-12)
                assert old['threshold']['threshold']==new['threshold']
                comparisons.append(dict(dataset=ds,fold=fold,rule=rule,maximum_state_error=maximum))
                elapsed.append(new['elapsed_seconds'])
                if rule=='sift':
                    for factor in (.1,10.):
                        c=copy.deepcopy(config);c['local_optimizer']['learning_rate']*=factor;c['backend']['tau']*=factor
                        scaled=train(data,c,job['seed'],p,acc,trace=True)
                        for a,b in zip(new['round_trace'],scaled['round_trace']):
                            np.testing.assert_allclose(a['parameters_after'],b['parameters_after'],rtol=1e-9,atol=1e-11)
                            np.testing.assert_allclose(a['first_after'],np.asarray(b['first_after'])/factor,rtol=1e-9,atol=1e-11)
                            np.testing.assert_allclose(a['second_after'],np.asarray(b['second_after'])/factor**2,rtol=1e-9,atol=1e-11)
                        scaling.append(dict(dataset=ds,fold=fold,factor=factor,decisions_identical=
                            [r['alpha'] for r in new['round_trace']]==[r['alpha'] for r in scaled['round_trace']]))
            # A changed evaluation label must not alter fitting or threshold selection.
            altered=copy.deepcopy(data);er=altered['evaluation_role']
            altered['roles'][er]['labels']=[1-y for y in altered['roles'][er]['labels']]
            unchanged=train(altered,cfg,job['seed'],p,acc)
            np.testing.assert_array_equal(new['parameters'],unchanged['parameters'])
            assert new['threshold']==unchanged['threshold']
    # Null variants are exactly canonicalized to the same executable settings.
    assert changed(cfg,clip_norm=1.,l2=0.,gamma=0.,relative_floor=.1)==cfg
    z0=normals('pima',0,0,0,101,9,'study','scoped_v1')
    assert not np.array_equal(z0,normals('pima',1,0,0,101,9,'study','scoped_v1'))
    np.testing.assert_array_equal(z0,normals('pima',0,0,0,101,9,'study','scoped_v1'))
    # Known Gaussian variance with unequal fixed reference counts and phase change.
    rng=np.random.default_rng(98425);counts=np.array([20,31,45,62,80]);weights=counts/counts.sum()
    moments=np.zeros((40000,));expected=0.; beta=.9; gradient=.02
    variance_checks=[]
    for t in range(50):
        sigma=2. if t<20 else .7
        coeff=weights*.03*sigma/counts
        delta=gradient+rng.normal(size=(len(moments),5))@coeff
        moments=beta*moments+(1-beta)*delta**2
        expected=beta*expected+(1-beta)*(gradient**2+float(np.sum(coeff**2)))
        error=abs(moments.mean()-expected)
        assert error<6*moments.std(ddof=1)/np.sqrt(len(moments))+1e-12
        variance_checks.append(float(error))
    # Actual recalibration: common factor scaling is only approximately invariant.
    shape=copy.deepcopy(cfg['privacy_schedule']);schedule=[]
    base=stable_calibrate(p,8,shape)
    for factor in (.1,10.):
        s=copy.deepcopy(shape)
        s['saving_sigma_factor']*=factor;s['spending_sigma_factor']*=factor
        scaled=stable_calibrate(p,8,s)
        relative=float(np.max(np.abs(np.asarray(scaled['sigmas'])/base['sigmas']-1)))
        assert relative<.002
        schedule.append(dict(factor=factor,max_relative_sigma_difference=relative,byte_equal=scaled['sigmas']==base['sigmas']))
    qq=prior_quantiles();directory_checks=[]
    for catalog in range(3):
        for method in ('time_dpfedadam','public_argmin_time_dpfedadam','fedsift'):
            a=roster(method,catalog,'original',96,qq);b=roster(method,catalog,'effective',96,qq)
            assert a[:24]==b[:24]
            for space,values in (('original',a),('effective',b)):
                assert len({digest(v) for v in values})==96
                assert values[:48]==roster(method,catalog,space,48,qq)
            directory_checks.append(dict(catalog=catalog,method=method,count=96,common_prefix=24))
    cal=calibrate(data,new,.001)
    assert cal['slope']>0 and len(cal['probabilities'])==len(new['probabilities'])
    assert protect()==read(OUT/'protected_before.json')
    result=dict(at=now(),status='passed',legacy_trajectory_comparisons=comparisons,
        parameter_scaling=scaling,noise_schedule_scaling=schedule,directories=directory_checks,
        variance_max_error=max(variance_checks),evaluation_labels_do_not_change_training=True,
        legacy_calibration_extreme_scaling='Observed non-finite PRV bracket; isolated normalized calibration verified',
        scoped_repeat_noise_distinct=True,calibration_status=cal['status'],
        new_kernel_seconds=dict(min=min(elapsed),median=float(np.median(elapsed)),max=max(elapsed)),
        protected_files_unchanged=len(protect()))
    save(OUT/'validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('legacy_trajectory_comparisons','parameter_scaling','directories')},ensure_ascii=False),flush=True)

if __name__=='__main__':
    run_validation()
