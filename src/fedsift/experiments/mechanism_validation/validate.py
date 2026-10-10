from __future__ import annotations
from fedsift.paths import REFERENCE_ROOT
import copy
import numpy as np
from .spec import *
from fedsift.experiments.mechanism_study.kernel import train,normals,arrays
from fedsift.experiments.mechanism_study.engine import account_key
from fedsift.experiments.mechanism_study.space import local_grid,distinct

def validate(paths):
    if (OUT/'validation.json').exists():
        assert read(OUT/'validation.json')['status']=='passed';return
    p=protocol();d=read(paths['dev/pima/0/0/0']);subset=read(paths['subset0/pima/0/0/0'])
    mech,centers=c_pools();base=mech['pima/0/0/C_sift_00'][0]
    account=read(OLD/'accounting.json')[account_key(base,8)]
    result=train(d,base,DEV[0],p,account)
    identity=train(d,changed(base,gamma=0,l2=0,clip_norm=1),DEV[0],p,account)
    assert result['parameters']==identity['parameters'] and result['threshold']==identity['threshold']
    # Public evaluation labels must not affect fitted weights or V_sel threshold.
    permuted=copy.deepcopy(d);permuted['roles'][d['evaluation_role']]['labels'].reverse()
    altered=train(permuted,base,DEV[0],p,account)
    assert result['parameters']==altered['parameters'] and result['threshold']==altered['threshold']
    dim=len(d['initial_parameters'])
    call=lambda v: normals(v['dataset'],v['outer_repeat'],v['outer_fold'],v['inner_fold'],DEV[0],dim,v['study'],p['noise_mode'])
    np.testing.assert_array_equal(call(d),call(subset))
    old=read(read(OLD/'data_paths.json')['dev/pima/0/0/0'])
    assert not np.array_equal(call(d),call(old))
    for scope,values in mech.items():
        cell=scope.rsplit('_',1)[1];r=values[0].get('research',{})
        if cell[0]=='0':assert r.get('clip_norm',1)==1
        if cell[1]=='0':assert r.get('l2',0)==0
        assert r.get('gamma',0)==0
    for values in centers.values():
        configs=distinct([c for base in values for c in local_grid(base)])
        assert len(configs)<=32 and len({digest(c) for c in configs})==len(configs)
    # The full timing branch must not discover incompatible preprocessing only
    # after all scientific training has completed.
    import json,search
    from .benchmark import rebuild
    auth=json.loads((REFERENCE_ROOT / 'selection/launch_authorization.json').read_text())
    for ds in TASKS:
        raw=search._construction('retinopathy' if ds=='debrecen' else ds,auth).dataset_rows
        rebuild(ds,0,raw,read(OLD/'data_paths.json'),OUT/'validation_preprocessing'/ds)
    save(OUT/'validation.json',dict(at=now(),status='passed',checks=['120 fixed-role data objects checked during preparation',
        'zero-change identity','evaluation labels do not affect training/threshold','full/subset common standard normal stream',
        'new study differs from v1 stream','all C factorial toggles correct','two-center local bound and dedup','both tasks timing preprocessing reconstructs original features'],
        preflight_trainings=3,science_outcomes_used_for_selection=False))
