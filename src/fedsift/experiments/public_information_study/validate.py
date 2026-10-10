from __future__ import annotations
import argparse,math,tarfile,tempfile
import numpy as np
from scipy.special import expit
from .common import *
from .data import materialize
from .kernel import train,features_with_bias,normals,server_update
from .mechanisms import curvature,transform,line_search
from .ledger import Ledger

def compare(a,b,path=''):
    if any(path.endswith('/'+k) for k in ('elapsed_seconds',)):return 0.
    if isinstance(a,(str,bool,int)) or a is None:
        if a!=b:raise AssertionError((path,a,b))
        return 0.
    if isinstance(a,float):
        if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1e-12:raise AssertionError((path,a,b))
        return abs(a-b)
    if isinstance(a,dict):return max((compare(v,b[k],path+'/'+k) for k,v in a.items()),default=0.)
    if len(a)!=len(b):raise AssertionError('Length '+path)
    return max((compare(v,w,path+'/'+str(i)) for i,(v,w) in enumerate(zip(a,b))),default=0.)

def ledger_checks():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.sqlite';db=Ledger(path)
        jobs=[dict(uid='u1',binding={'x':1}),dict(uid='u2',binding={'x':2})];bid=db.add('fixture',dict(jobs=jobs));a=db.claim(bid,'local')
        records={j['uid']:dict(status='complete',binding=j['binding'],result={'metric':i}) for i,j in enumerate(jobs)}
        receipt=dict(block=bid,attempt=a['attempt'],hashes={u:digest(v) for u,v in records.items()})
        try:db.commit(receipt,{'u1':records['u1']})
        except ValueError:pass
        else:raise AssertionError('Partial admission')
        db.close();db=Ledger(path);assert len(db.active())==1
        db.requeue(bid,'test lease expiry');b=db.claim(bid,'edss')
        assert db.commit(receipt,records) is False
        receipt['attempt']=b['attempt'];corrupt=copy.deepcopy(receipt);corrupt['hashes']['u1']='bad'
        try:db.commit(corrupt,records)
        except ValueError:pass
        else:raise AssertionError('Hash admission')
        assert db.commit(receipt,records);assert db.commit(receipt,records) is False
        assert db.db.execute('SELECT count(*) FROM commits').fetchone()[0]==1
        db.close()
    return dict(restart=True,partial_transfer=True,hash_validation=True,lease_reassignment=True,late_result=True,duplicate_commit=True)

def run(remote=False):
    out=OUT/'validation';out.mkdir(parents=True,exist_ok=True);checks=[]
    fixture_path=out/'legacy_fixtures.json'
    if not fixture_path.exists():
        with tarfile.open(OLD/'remote_setup/project-bundle.tar.gz') as archive:
            member=next(m for m in archive.getmembers() if m.name.endswith('migration/replay_fixtures.json'))
            fixture=json.load(archive.extractfile(member))
        freeze(fixture_path,fixture)
    else:fixture=read(fixture_path)
    for i,case in enumerate(fixture):
        result=train(case['data'],case['config'],case['seed'],case['protocol'],case['account'])
        difference=compare(case['expected'],result)
        assert result['threshold']==case['expected']['threshold']
        assert [r[0] for r in result['diagnostics']]==[r[0] for r in case['expected']['diagnostics']]
        checks.append(dict(name='legacy_'+str(i),max_difference=difference))
    pp=read(OUT/'parents.json');paths=read(OUT/'data_paths.json');accounts=read(OUT/'accounting.json');newcases=[];synthetic=[]
    for ds in TASKS:
        original=read(ROOT/paths[f'dev/{ds}/0/0/0']);base=pp[f'{ds}/0/0/sift'];account=accounts[digest([base['privacy_schedule'],8])]
        ordinary=train(original,base,DEV[0],protocol(),account)
        normalized=materialize(original)
        same=train(normalized,base,DEV[0],protocol(),account)
        assert compare(ordinary['parameters'],same['parameters'])==0
        for partition in (0,1,2):
            for prep,ctrl in (('A','B'),('B','A'),('A','A')):
                data=materialize(original,dict(prep=prep,ctrl=ctrl),partition)
                assert set(data['public_views']['control_ids'])<=set(original['roles']['v_ctrl']['row_ids'])
                assert set(data['roles'][data['evaluation_role']]['row_ids']).isdisjoint(data['public_pool']['row_ids'])
        data=materialize(original,dict(prep='A',decomposition='scale'))
        for role in original['roles']:
            z=features_with_bias(original['roles'][role])@original['initial_parameters'];zz=features_with_bias(data['roles'][role])@data['initial_parameters']
            assert np.max(abs(z-zz))<1e-12
        w=np.asarray(original['initial_parameters']);ww=np.asarray(data['initial_parameters'])
        assert abs(np.sum(w[:-1]**2)-np.dot(np.asarray(data['l2_factors']),ww**2))<1e-12
        variants=[dict(public=dict(prep='A',ctrl='B')),dict(public=dict(prep='B',decomposition='scale')),
            dict(public=dict(prep='A',decomposition='imputation')),dict(public=dict(prep='B',robust=True)),
            dict(public=dict(initialization='warm',public_l2=.01)),
            dict(line=dict(search='bisection',upper=2,budget=9,selector='sift',reference=0,fallback=1,loss='stable')),
            dict(line=dict(search='grid',upper=2,budget=17,selector='argmin',reference=1,fallback=1,loss='stable')),
            dict(geometry=dict(kind='diagonal',zeta=.1,condition_bound=10,refresh=5,length='preserve')),
            dict(geometry=dict(kind='full',zeta=1.,condition_bound=10,refresh=1,length='raw'))]
        for index,psg in enumerate(variants):
            cfg=recipe(base,**psg);data=materialize(original,psg.get('public'));result=train(data,cfg,DEV[0],protocol(),account)
            newcases.append(dict(dataset=ds,index=index,data=original,config=cfg,seed=DEV[0],account=account,expected=result))
        x=features_with_bias(normalized['public_pool']);rng=np.random.default_rng(31);direction=rng.normal(size=len(w))
        for kind in ('diagonal','full'):
            m,meta=curvature(x,w,dict(kind=kind,zeta=.1,condition_bound=10));ev=np.linalg.eigvalsh(m)
            assert ev.min()>0 and ev.max()/ev.min()<10+1e-10
            adjusted,_=transform(direction,m);assert abs(np.linalg.norm(adjusted)-np.linalg.norm(direction))<1e-12
            zero,_=transform(direction*0,m);assert np.all(zero==0)
        counts=np.asarray([original['roles'][f'client_{k}']['reference_count'] for k in range(5)]);weights=counts/counts.sum()
        local=base['local_optimizer']['learning_rate'];clip=base.get('research',{}).get('clip_norm',1);backend=base['backend']
        for sigma in sorted({account['sigmas'][0],account['sigmas'][-1]}):
            variance=float(np.sum((weights*local*clip*sigma/counts)**2));noise=rng.normal(size=(2048,5,len(w)))
            aggregated=np.sum(noise*(weights*local*clip*sigma/counts)[None,:,None],axis=1)
            empirical=float(np.mean(np.var(aggregated,axis=0,ddof=1)))
            assert abs(empirical/variance-1)<.08
            m,meta=curvature(x,w,dict(kind='full',zeta=1,condition_bound=10));mapped=[];raw_updates=[]
            state_m=direction*.01;state_v=np.full_like(w,backend['tau']**2)+direction**2*.001
            for perturbation in aggregated:
                proposed,_,_=server_update(w,direction*.01+perturbation,state_m,state_v,backend)
                delta=proposed-w;adjusted,_=transform(delta,m);raw_updates.append(delta);mapped.append(adjusted)
            synthetic.append(dict(dataset=ds,sigma=sigma,analytic_variance=variance,empirical_variance=empirical,
                fixed_first=state_m.tolist(),fixed_second=state_v.tolist(),parent_mean=np.mean(raw_updates,axis=0).tolist(),
                transformed_mean=np.mean(mapped,axis=0).tolist(),parent_covariance=np.cov(np.asarray(raw_updates).T).tolist(),
                transformed_covariance=np.cov(np.asarray(mapped).T).tolist(),samples=2048))
        y=np.asarray(normalized['public_pool']['labels']);z=x@w;q=x@direction;a=.37;step=1e-5
        objective=lambda t:np.mean(np.logaddexp(0,z+t*q)-y*(z+t*q))
        derivative=np.mean(q*(expit(z+a*q)-y));second=np.mean(q*q*expit(z+a*q)*(1-expit(z+a*q)))
        assert abs((objective(a+step)-objective(a-step))/(2*step)-derivative)<1e-7 and second>=0
        for sign in (0,1000,-1000):
            cfg=recipe(base,line=dict(search='bisection',upper=2,budget=5,selector='argmin'))
            alpha,detail=line_search(w,w+direction*sign,x,y,cfg)
            assert len(detail['points'])<=5 and math.isfinite(alpha)
        checks.append(dict(name=ds+'_roles_coordinates_derivatives_geometry',status='passed'))
    if remote:
        expected=read(out/'psg_fixtures.json')
        assert len(expected)==len(newcases)
        differences=[compare(a['expected'],b['expected']) for a,b in zip(expected,newcases)]
        checks.append(dict(name='remote_P_L_G_replay',cases=len(differences),max_difference=max(differences)))
    elif (out/'psg_fixtures.json').exists():
        expected=read(out/'psg_fixtures.json')
        for a,b in zip(expected,newcases):compare(a['expected'],b['expected'])
    else:freeze(out/'psg_fixtures.json',newcases)
    system=ledger_checks()
    if not remote:save(out/'G_fixed_state_synthetic.json',synthetic)
    result=dict(at=now(),status='passed',legacy_cases=len(fixture),psg_cases=len(newcases),checks=checks,transaction_tests=system,
        live_remote_acceptance='remote/deployment_acceptance.json',threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    save(out/('remote_verification.json' if remote else 'verification.json'),result)
    print(json.dumps(dict(status='passed',legacy_cases=len(fixture),psg_cases=len(newcases),checks=len(checks))),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--remote',action='store_true');run(parser.parse_args().remote)
