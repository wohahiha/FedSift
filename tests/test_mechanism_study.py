"""Small synthetic contract checks; no scientific candidate search."""
import copy
import concurrent.futures as cf
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fedsift.experiments.mechanism_study.common import protocol,changed,digest,save
from fedsift.experiments.mechanism_study.kernel import train,validate_data,calibrate,normals
from fedsift.experiments.mechanism_study.engine import Engine,account_key,host_memory_snapshot,free_gib
from fedsift.experiments.mechanism_study.space import local_grid,extend_boundary

def fixture(inner=0):
    roles={};index=0
    for role in [*[f'client_{k}' for k in range(5)],'v_ctrl','v_sel','inner_validation']:
        n=6;ids=[f'{role}_{inner}_{i}' for i in range(n)]
        roles[role]=dict(row_ids=ids,group_ids=ids,features=[[float(i%2),float((i+index)%3)] for i in range(n)],
                         labels=[i%2 for i in range(n)])
        if role.startswith('client_'):roles[role]['reference_count']=n
        index+=1
    return dict(dataset='pima',study='synthetic',outer_repeat=0,outer_fold=0,inner_fold=inner,
        roles=roles,evaluation_role='inner_validation',initial_parameters=[.1,-.1,0.],preprocessing={'fixture':True})

def config(private=False):
    value=dict(local_optimizer=dict(name='sgd',learning_rate=.03),backend=dict(name='fedadam_paper_aligned',
               beta1=.9,beta2=.99,server_learning_rate=.05,tau=.01))
    if private:value.update(record_dp={},privacy_schedule={'kind':'uniform'})
    return value

def account(private=False):
    return dict(private=private,sigmas=[1.]*50 if private else [0.]*50,
         schedule={'kind':'uniform'} if private else None,full_epsilon=7.9 if private else None,target_epsilon=8 if private else None)

class InlinePool:
    def __init__(self,*,initializer,initargs,**kwargs):initializer(*initargs)
    def submit(self,fn,*args):
        future=cf.Future()
        try:future.set_result(fn(*args))
        except Exception as exc:future.set_exception(exc)
        return future
    def shutdown(self):pass

class LoopContracts(unittest.TestCase):
    def test_host_snapshot_freshness_and_missing_reading_pause(self):
        with tempfile.TemporaryDirectory(prefix='fedsift_host_test_') as directory:
            path=Path(directory)/'host.json'
            with patch('fedsift.experiments.mechanism_study.engine.time.time',return_value=1000.):
                self.assertIsNone(host_memory_snapshot(path))
                for payload,expected in [({'epoch_seconds':980,'available_gib':2.5},2.5),
                    ({'epoch_seconds':940,'available_gib':20},None),
                    ({'epoch_seconds':1005,'available_gib':20},None),
                    ({'epoch_seconds':980,'available_gib':float('nan')},None)]:
                    path.write_text(json.dumps(payload));self.assertEqual(host_memory_snapshot(path),expected)
            with patch.dict(os.environ,{'FEDSIFT_HOST_MEMORY_FILE':str(path)}), \
                 patch('fedsift.experiments.mechanism_study.engine.Path.read_text',return_value='MemAvailable: 8388608 kB'), \
                 patch('fedsift.experiments.mechanism_study.engine.host_memory_snapshot',return_value=2.5):
                self.assertEqual(free_gib(),2.5)
                with patch('fedsift.experiments.mechanism_study.engine.host_memory_snapshot',return_value=None):
                    self.assertEqual(free_gib(),0.)

    def test_windows_interop_failure_pauses_instead_of_crashing(self):
        with patch.dict(os.environ,{'FEDSIFT_HOST_MEMORY_FILE':''}), \
             patch('fedsift.experiments.mechanism_study.engine.Path.read_text',return_value='MemAvailable: 8388608 kB'), \
             patch('fedsift.experiments.mechanism_study.engine.Path.exists',return_value=True), \
             patch('fedsift.experiments.mechanism_study.engine._HOST_MEMORY',(0.,100.)), \
             patch('fedsift.experiments.mechanism_study.engine.time.monotonic',return_value=100.), \
             patch('fedsift.experiments.mechanism_study.engine.subprocess.check_output',side_effect=OSError(8,'Exec format error')):
            self.assertEqual(free_gib(),0.)

    def test_memory_pause_releases_idle_accounting_pool_and_keeps_hysteresis(self):
        pools=[];observations=[]
        class TrackedPool(InlinePool):
            def __init__(self,**kwargs):
                super().__init__(**kwargs);self.closed=False;pools.append(self)
            def shutdown(self):self.closed=True
        readings=iter([4.2,2.8,3.5,4.1])
        def memory():
            value=next(readings);observations.append((value,sum(not p.closed for p in pools)))
            return value
        with tempfile.TemporaryDirectory(prefix='fedsift_pool_test_') as directory:
            with patch('fedsift.experiments.mechanism_study.engine.cf.ProcessPoolExecutor',TrackedPool), \
                 patch('fedsift.experiments.mechanism_study.engine.free_gib',side_effect=memory), \
                 patch('fedsift.experiments.mechanism_study.engine.time.sleep'), \
                 patch('fedsift.experiments.mechanism_study.engine.calibrate_schedule',side_effect=lambda p,e,s:dict(schedule=s)):
                e=Engine(protocol(),{},Path(directory));e.accounts={}
                self.assertEqual(len(pools),0)
                one=config(True);two=copy.deepcopy(one)
                two['privacy_schedule']={'kind':'two_phase','test_shape':2}
                e.ensure_accounts([one,two],8)
                self.assertEqual(observations,[(4.2,0),(2.8,1),(3.5,0),(4.1,0)])
                self.assertEqual(len(e.accounts),2)
                self.assertEqual(len(pools),2);self.assertTrue(pools[0].closed)
                active=cf.Future()
                e._release_when_idle(True,{active:None})
                self.assertFalse(pools[1].closed)
                e.close();self.assertTrue(pools[1].closed)

    def test_training_pause_preserves_completed_units_on_pool_recreation(self):
        pools=[]
        class TrackedPool(InlinePool):
            def __init__(self,**kwargs):
                super().__init__(**kwargs);self.closed=False;pools.append(self)
            def shutdown(self):self.closed=True
        with tempfile.TemporaryDirectory(prefix='fedsift_resume_test_') as directory:
            out=Path(directory);paths={}
            for inner in range(3):
                path=out/f'data{inner}.json';save(path,fixture(inner));paths[f'dev/pima/0/0/{inner}']=path
            with patch('fedsift.experiments.mechanism_study.engine.cf.ProcessPoolExecutor',TrackedPool), \
                 patch('fedsift.experiments.mechanism_study.engine.free_gib',side_effect=[4.2,2.8,3.5,4.1]), \
                 patch('fedsift.experiments.mechanism_study.engine.time.sleep'):
                e=Engine(protocol(),paths,out);cfg=config();e.accounts[account_key(cfg,8)]=account()
                links=e.run('resume',{'pima/0/0/base':[cfg]},[11,12,13,14])
                self.assertEqual(e.new_count,12)
                self.assertEqual(len({r['uid'] for r in links}),12)
                self.assertTrue(all(e.get(r['uid'])['status']=='complete' for r in links))
                self.assertEqual(len(pools),2);self.assertTrue(pools[0].closed)
                e.close()

    def test_role_leakage_rejected(self):
        d=fixture();d['roles']['v_sel']['group_ids'][0]=d['roles']['v_ctrl']['group_ids'][0]
        with self.assertRaises(ValueError):validate_data(d)

    def test_null_extension_and_evaluation_isolation(self):
        d=fixture();p=protocol();cfg=config();a=account()
        original=train(d,cfg,11,p,a)
        variant=train(d,changed(cfg,l2=0.,clip_norm=1.,gamma=0.,relative_floor=.1),11,p,a)
        self.assertEqual(original['parameters'],variant['parameters'])
        altered=copy.deepcopy(d);altered['roles']['inner_validation']['features']=[[99.,99.]]*6
        self.assertEqual(original['parameters'],train(altered,cfg,11,p,a)['parameters'])

    def test_regularizer_excludes_intercept(self):
        d=fixture();d['initial_parameters']=[0.,0.,.8]
        for role in d['roles'].values():role['features']=[[0.,0.]]*6
        p=protocol();cfg=config()
        a=train(d,cfg,11,p,account());b=train(d,changed(cfg,l2=.5),11,p,account())
        self.assertEqual(a['parameters'],b['parameters'])

    def test_correction_changes_denominator_not_noise_variance(self):
        d=fixture();p=protocol();cfg=config(True)
        a=train(d,cfg,11,p,account(True),trace=True)
        b=train(d,changed(cfg,gamma=1.,relative_floor=.1),11,p,account(True),trace=True)
        np.testing.assert_array_equal(a['round_trace'][0]['aggregate_delta'],b['round_trace'][0]['aggregate_delta'])
        self.assertEqual([v[7] for v in a['diagnostics']],[v[7] for v in b['diagnostics']])
        self.assertNotEqual(a['parameters'],b['parameters'])

    def test_noise_scope_and_calibration(self):
        a=normals('pima',0,0,0,11,3,'s','scoped_v1')
        b=normals('pima',1,0,0,11,3,'s','scoped_v1')
        self.assertFalse(np.array_equal(a,b))
        d=fixture();result=train(d,config(),11,protocol(),account())
        cal=calibrate(d,result,.001)
        self.assertGreater(cal['slope'],0)
        altered=copy.deepcopy(d);altered['roles']['inner_validation']['labels']=[1-y for y in altered['roles']['inner_validation']['labels']]
        other=calibrate(altered,result,.001)
        self.assertEqual((cal['slope'],cal['intercept']),(other['slope'],other['intercept']))

    def test_one_boundary_extension(self):
        cfg=config();grid=local_grid(cfg)
        rows=[dict(config=c,score=c['backend']['server_learning_rate']+c['backend']['tau']) for c in grid]
        extra=extend_boundary(cfg,rows)
        self.assertEqual(len(extra),2)
        self.assertTrue(all(digest(c) not in {digest(g) for g in grid} for c in extra))

    def test_cache_failure_and_materialized_scale_binding(self):
        with tempfile.TemporaryDirectory(prefix='fedsift_loop_test_') as directory:
            out=Path(directory);paths={}
            for inner in range(3):
                path=out/f'data{inner}.json';save(path,fixture(inner));paths[f'dev/pima/0/0/{inner}']=path
            with patch('fedsift.experiments.mechanism_study.engine.cf.ProcessPoolExecutor',InlinePool),patch('fedsift.experiments.mechanism_study.engine.free_gib',return_value=10.):
                e=Engine(protocol(),paths,out);cfg=config();e.accounts[account_key(cfg,8)]=account()
                pools={'pima/0/0/base':[cfg]}
                first=e.run('first',pools,[11]);self.assertEqual(e.new_count,3)
                second=e.run('second',pools,[11]);self.assertEqual(e.new_count,3)
                self.assertEqual([r['uid'] for r in first],[r['uid'] for r in second])
                scaled=changed(cfg,tau_scale_by_inner={'0':.5,'1':.6,'2':.7})
                third=e.run('scale',{'pima/0/0/scaled':[scaled]},[11])
                self.assertEqual(e.new_count,6)
                for r in third:
                    row=e.db.execute('SELECT config FROM metadata WHERE uid=?',(r['uid'],)).fetchone()
                    import json
                    executable=json.loads(row[0]);self.assertNotIn('tau_scale_by_inner',executable.get('research',{}))
                    self.assertAlmostEqual(executable['backend']['tau'],.01*(.5+.1*r['inner']))
                e.close()

if __name__=='__main__':unittest.main()
