"""Read completed supplementary studies and make bounded adoption decisions."""
from __future__ import annotations
import collections,csv,gzip,json,sqlite3,zlib
from functools import lru_cache
import numpy as np
from .spec import *

def tab(headers,rows):
    def f(v):return f'{v:.7f}' if isinstance(v,float) else str(v)
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|',*['|'+'|'.join(map(f,r))+'|' for r in rows]])+'\n'

def write(name,text):
    dest=OUT/'reports'/name;dest.parent.mkdir(exist_ok=True);dest.write_text(text.strip()+'\n',encoding='utf-8')

@lru_cache(maxsize=128)
def summary(stage):return read(OUT/'results'/f'{stage}.json')['summary']

def mean(stage,ds,fam,metric='log_loss'):
    rows=summary(stage)
    return next(r['metrics'][metric] for r in rows if r['dataset']==ds and r['family']==fam)

def delta(stage,ds,a,b):return mean(stage,ds,a)-mean(stage,ds,b)

def c_record_analysis():
    from fedsift.experiments.mechanism_study.kernel import calibrate
    db=sqlite3.connect('file:'+str(OUT/'runs.sqlite')+'?mode=ro',uri=True)
    paths=read(OUT/'data_paths.json');data={k:read(p) for k,p in paths.items()};output=[]
    def get(uid):
        s,b=db.execute('select status,record from runs where uid=?',(uid,)).fetchone();assert s=='complete'
        return json.loads(zlib.decompress(b))
    with gzip.open(OUT/'C_record_differences.jsonl.gz','wt',encoding='utf-8') as sink, gzip.open(OUT/'C_calibrated_predictions.jsonl.gz','wt',encoding='utf-8') as calsink:
        for cohort in COHORTS:
            links=read(OUT/'stages'/f'C_selected_{cohort}_check.links.json')
            index={(r['scope'],r['inner'],r['seed']):r for r in links}
            for ds,rule in itertools_product(TASKS,C_RULES):
                totals=[];losses_by_group=collections.defaultdict(lambda:[0.,0.]);classes=collections.defaultdict(list);high=[0,0];nobs=0;caldiff=collections.defaultdict(list);calfail=0
                for scope in scope_keys():
                    if scope.split('/')[0]!=ds:continue
                    fold=int(scope.split('/')[-1])
                    for inner in range(3):
                        d=data[f'{cohort}/{scope}/{inner}'];role=d['roles'][d['evaluation_role']];y=np.asarray(role['labels'])
                        for seed in CHECK:
                            a=get(index[(scope+f'/C_{rule}_11',inner,seed)]['uid']);b=get(index[(scope+f'/C_{rule}_00',inner,seed)]['uid'])
                            pa=np.asarray(a['probabilities']);pb=np.asarray(b['probabilities'])
                            for strength in (.001,.01):
                                ca,cb=calibrate(d,a,strength),calibrate(d,b,strength)
                                caldiff[str(strength)].append(ca['metrics']['log_loss']-cb['metrics']['log_loss'])
                                calfail+=int(ca['status']!='complete')+int(cb['status']!='complete')
                                calsink.write(json.dumps(dict(cohort=cohort,dataset=ds,rule=rule,fold=fold,inner=inner,seed=seed,
                                    row_ids=role['row_ids'],group_ids=role['group_ids'],labels=role['labels'],fit_role='v_sel',
                                    parent_native=dict(probabilities=b['probabilities'],threshold=b['threshold']),candidate_native=dict(probabilities=a['probabilities'],threshold=a['threshold']),
                                    parent_calibrated=cb,candidate_calibrated=ca),separators=(',',':'))+'\n')
                            lv=lambda p:-(y*np.log(np.clip(p,1e-7,1-1e-7))+(1-y)*np.log1p(-np.clip(p,1e-7,1-1e-7)))
                            la,lb=lv(pa),lv(pb);diff=la-lb;totals.append(float(diff.mean()))
                            for label in (0,1):classes[label].append(float(diff[y==label].mean()))
                            for j,p in enumerate((pb,pa)):high[j]+=int(np.sum(((p>.99)&(y==0))|((p<.01)&(y==1))))
                            nobs+=len(y)
                            for i,g in enumerate(role['group_ids']):
                                losses_by_group[g][0]+=float(diff[i])/len(y);losses_by_group[g][1]+=1/len(y)
                                sink.write(json.dumps(dict(cohort=cohort,dataset=ds,rule=rule,fold=fold,inner=inner,seed=seed,
                                    row_id=role['row_ids'][i],group_id=g,label=int(y[i]),difference=float(diff[i]),parent_loss=float(lb[i])),separators=(',',':'))+'\n')
                s=np.array(list(losses_by_group.values()));rng=np.random.default_rng(int(digest([STUDY,cohort,ds,rule,'conditional-group-description'])[:8],16));boot=[]
                for _ in range(20):
                    ids=rng.integers(0,len(s),size=(100,len(s)));boot.extend((s[ids,0].sum(1)/s[ids,1].sum(1)).tolist())
                expected=delta(f'C_selected_{cohort}_check',ds,f'C_{rule}_11',f'C_{rule}_00')
                assert abs(np.mean(totals)-expected)<1e-12 and abs(s[:,0].sum()/s[:,1].sum()-expected)<1e-12
                output.append(dict(cohort=cohort,dataset=ds,rule=rule,check_delta=expected,positive_delta=float(np.mean(classes[1])),negative_delta=float(np.mean(classes[0])),
                    parent_high_confidence_errors=high[0]/nobs,candidate_high_confidence_errors=high[1]/nobs,
                    record_groups=len(s),conditional_interval95=np.quantile(boot,[.025,.975]).tolist(),
                    calibrated_differences={k:float(np.mean(v)) for k,v in caldiff.items()},calibration_failed_fits=calfail,
                    interpretation='Descriptive fixed-model record-group interval after prior research; no multiplicity-adjusted fresh confirmation'))
    db.close();save(OUT/'C_record_summary.json',output);return output

def itertools_product(*args):
    import itertools
    return itertools.product(*args)

def analyze():
    assert_sources()
    c=read(OUT/'C_completion.json');b=read(OUT/'B_completion.json');a=read(OUT/'A_completion.json')
    records=c_record_analysis();receipts=[read(p) for p in (OUT/'stages').glob('*.completion.json')]
    assert all(not r['failures'] for r in receipts)
    headers=['阶段','任务','方法','log loss','AP','AUROC','Brier','召回','特异度'];allrows=[]
    for path in (OUT/'results').glob('*.json'):
        d=read(path)
        if not isinstance(d,dict) or 'summary' not in d:continue
        for row in d['summary']:
            allrows.append([path.stem,row['dataset'],row['family'],*[row['metrics'][k] for k in ('log_loss','average_precision','auroc','brier','recall','specificity')]])
    (OUT/'reports').mkdir(exist_ok=True)
    with (OUT/'reports/全部阶段指标.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(headers);writer.writerows(allrows)
    warning='本轮在查看 v1 确认结果后登记，使用历史公共样本和固定角色。新噪声是训练随机性复核，不是新患者证据；不得合并后宣称原六项主确认样本增加。正式在线文稿未修改。'
    crows=[];factorials=[];selectors=[];adoption={}
    for ds in TASKS:
        for rule in C_RULES:
            kept=[]
            for cohort in COHORTS:
                r=next(r for r in c['decisions'][cohort] if r['dataset']==ds and r['candidate']==f'C_{rule}_11')
                kept.append(r['status']=='advance')
                crows.append([ds,rule,cohort,*r['log_loss_differences'],r['improved_scopes'],r['status']])
                for chain in ('mechanism','selected'):
                    vals=[mean(f'C_{chain}_{cohort}_check',ds,f'C_{rule}_{cell}') for cell in ('00','10','01','11')]
                    factorials.append([ds,rule,cohort,chain,vals[1]-vals[0],vals[2]-vals[0],vals[3]-vals[0],vals[3]-vals[1]-vals[2]+vals[0]])
            adoption[f'C/{ds}/{rule}']=dict(full_replication=kept[0],subset_replications=sum(kept[1:]),
                status='retain_training_setting' if kept[0] and sum(kept[1:])>=2 else 'conditional_or_do_not_promote')
        for cohort in COHORTS:
            values=[delta(f'C_selected_{cohort}_{panel}',ds,'C_sift_11','C_simple_11') for panel in ('dev','check')]
            selectors.append([ds,cohort,*values])
    write('C_方向报告.md',f'''# C：补齐子集复验与机制分解

{warning}

四个单元依次为 C/λ：00 为 C=1、λ=0；10 只改变 C；01 只改变 λ；11 二者都改变。值取 v1 开发选择，不从外层最优结果倒选。固定父配置机制对照之外，各单元都从相同两个尺度中心获得相同局部机会和最多一次单调边界扩展。完整步、简单规则、FedSift 及三个 DP 基线均覆盖。

{tab(['任务','规则','训练集合','初始噪声差','补充噪声差','改善作用域数/5','开发状态'],crows)}

机制与独立调参链分别报告；交互项是 L11−L10−L01+L00。零交互不证明完全没有依赖，正负取决于 log loss 定义。它不是从联合收益中主观分配比例。

{tab(['任务','规则','集合','链','仅C−基准','仅L2−基准','联合−基准','交互差'],factorials)}

充分调参后的 FedSift−简单 argmin：

{tab(['任务','集合','初始噪声差','补充噪声差'],selectors)}

逐记录和分类别收益在 `../C_record_summary.json` 与 `../C_record_differences.jsonl.gz`；同时保留全部记录和高置信错误统计。汇总中的条件记录组95%区间仅用于描述，不作为新的独立确认或跨大量比较挑选胜者。直接迁移与子集重调对照位于 `C_transfer_*` 阶段，不能把子集独立调参的收益说成原参数直接通用。

统一校准后的联合方案减基准差值如下。两种强度均完整报告，不根据结果挑选强度；主指标仍是原生概率。完整概率、阈值和失败标记保存在 `../C_calibrated_predictions.jsonl.gz`。

{tab(['任务','规则','集合','原生差','校准0.001差','校准0.01差','失败拟合数'],[[r['dataset'],r['rule'],r['cohort'],r['check_delta'],r['calibrated_differences']['0.001'],r['calibrated_differences']['0.01'],r['calibration_failed_fits']] for r in records])}
''')
    brows=[];comb=[]
    for eps,rows in b['decisions'].items():
        for row in rows:
            if 'log_loss_differences' in row:brows.append([eps,row['dataset'],row['candidate'],*row['log_loss_differences'],row['improved_scopes'],row['status']])
    for eps,rows in b['combinations'].items():
        for row in rows:
            if 'log_loss_differences' in row:comb.append([eps,row['dataset'],row['candidate'],row['parent'],*row['log_loss_differences'],row['status']])
    write('B_方向报告.md',f'''# B：预算特定信号的补充复核

{warning}

ε=8/12 分别重新检查两个任务、三种规则、均匀/两段日程。每个实际不同的修正模式获得相同16点局部机会与最多一次边界扩展，零修正同样重调。正修正族有四个机制候选，族级总候选数高于零修正；选择只使用原三噪声，补充三噪声检验其泛化，不把初筛最优直接认定为收益。ε=4 只对8或12通过复核的条件进入，不重复追逐已结束分支。

{tab(['ε','任务','候选−重调零修正','初始噪声差','补充噪声差','改善作用域/5','状态'],brows)}

组合按同任务、同预算先验证 B 与 C，再创建候选；不会再次因为一个任务可组合就自动给另一个任务添加组合确认。组合效应必须相对仅 C，而非相对两个都关闭：

{tab(['ε','任务','组合','对照','初始噪声差','补充噪声差','状态'],comb) if comb else '没有同时满足进入条件的组合，记录为未进入，不包装为实验缺失。'}

原来 Pima ε=12 和 Debrecen 简单规则的信号能否保留，以上述逐条件结果判断。通过也只形成对应预算/任务的实现选择，不自动升级成通用优化器、更不构成新的收敛或原创性证明。
''')
    arows=[];averages=[]
    for ds,rule in itertools_product(TASKS,RULES):
        for cat in range(3):
            group=[r for r in a['comparisons'] if r['dataset']==ds and r['rule']==rule and r['catalog']==cat]
            valid=[r for r in group if r['both_uninterrupted']]
            for fraction in (.25,.5,1.):
                vals=[next(p for p in r['points'] if p['fraction']==fraction) for r in valid]
                vals=[v for v in vals if v['difference'] is not None]
                value=float(np.mean([v['difference'] for v in vals])) if vals else None
                arows.append([ds,rule,cat,fraction,len(vals),value if value is not None else '不可用',float(np.mean([r['time_ratio'] for r in valid])) if valid else '不可用'])
                if fraction==1:averages.append(dict(dataset=ds,rule=rule,catalog=cat,equal_time_difference=value,valid_pairs=len(vals)))
    write('A_方向报告.md',f'''# A：实际成本与同时间预算比较

{warning}

总共测量 {a['searches']} 次完整搜索，{a['timed_trainings']} 次计时训练。覆盖两任务、五个开发作用域、三种规则、三套固定目录、两种空间，每次96候选×三内层折×三噪声。两空间按预定次序交替，串行运行；其间没有 B/C 工作进程抢占资源。

计时包括读取固定数据、重新拟合仅依赖 V_ctrl 的预处理并验证变换一致、保存、生成候选、读取完全匹配的会计缓存、训练及结果序列化/数据库提交。原始数据构造作为共享成本单列。**这是会计缓存已预热条件的搜索成本，不证明冷启动会计或其他硬件上的加速。** 内存等待独立记录；发生跨会话中断的时间对照保留数据并标记不可用于无中断计时主张，不挑较快重跑。

每一对使用二者96候选较短活动时间的25%、50%、100%作为相同时间预算，只比较截止前完整完成的候选。负差表示有效空间较好，时间比为有效/原空间。

{tab(['任务','规则','目录','时间份额','有效成对作用域','同时间log loss差','96候选平均时间比'],arows)}

是否能作为搜索效率收益应同时看三个目录、质量和时间，而非只看一个最快点。参数冗余的代数关系独立成立；即使耗时或性能无稳定优势，仍可作为参数解释和复现规范写入论文，不能称新的筛选机制贡献。
''')
    adecision={}
    for ds in TASKS:
        r=[x for x in averages if x['dataset']==ds and x['rule']=='sift']
        adecision[ds]='conditional_efficiency_evidence' if all(x['valid_pairs']==5 and x['equal_time_difference']<0 for x in r) else 'no_consistent_three_catalog_efficiency_gain'
    statusrows=[]
    for ds in TASKS:
        statusrows.append(['A',ds,adecision[ds],'参数解释/搜索协议；有条件的效率证据','不能仅据重参数化声称算法创新'])
        cstatus=adoption[f'C/{ds}/sift']['status'];nsub=adoption[f'C/{ds}/sift']['subset_replications']
        statusrows.append(['C',ds,cstatus+f'；子集复现 {nsub}/3','若保留，作为裁剪/L2训练设置及消融证据','不能将基线同样获得的收益全部归于FedSift'])
        bgood=[(eps,r['candidate']) for eps,rows in b['decisions'].items() for r in rows if r['dataset']==ds and r['status']=='advance']
        statusrows.append(['B',ds,str(bgood) if bgood else '补充复核未保留条件','仅对应条件的可选适配；或负结果/局限','噪声修正已有先行工作，不作为本项目原创核心'])
    write('算法与论文纳入决策.md',f'''# 算法与论文纳入决策

{warning}

“纳入算法”指有依据的默认或条件配置；“纳入论文”也包括诊断、公平对照与负结果，二者不等价。没有把任何结果自动写回正式稿。

{tab(['方向','任务','本轮证据判定','可以承载的论文内容','禁止扩大解释'],statusrows)}

FedSift 与简单 argmin 必须以 C 报告中的独立调参比较判断。即使联合 C/L2 方案提高预测，也不能跳过这个比较。v1 没有建立稳定筛选增量；若补充轮局部出现增量，须标明在已查看 v1 后设计，不回称 v1 的预定确认已通过。

## 可纳入的机制解释

单步本地更新、η_l和τ同时乘正数 s、v_0=τ²、m_0=0，且相同裁剪与标准正态噪声时，Δ'_t=sΔ_t、m'_t=sm_t、v'_t=s²v_t，因而服务器提议 η_s m'_t/(sqrt(v'_t)+τ') 等于原提议。按轮归纳保持相同模型和筛选决策（数值容差另列）。该适用条件下 ρ=τ/η_l 是有效尺度，可用于解释搜索冗余；不是多步本地训练的一般等价定理。

已知方差 ν_t²=Σ_k(w_kη_lCσ_k,t/n_k)² 时，b_t=β₂b_(t−1)+(1−β₂)ν_t²。条件零均值解释二阶矩的噪声期望项；不意味着 v_t−b_t 等于无噪声模型路径上的状态，也不使开方/下限后的更新成为无偏估计。没有新增收敛定理。

L2 位于单记录裁剪之外、仅作用特征权重；通过私有状态作确定性变换的论证须保持辅助数据与调参访问条件。重复训练/联合发布不共享一个未经组合核对的总 ε。公共基准的未加噪诊断不成为私有部署接口。

## 相关工作边界

- [DP-AdamBC 原始论文](https://ojs.aaai.org/index.php/AAAI/article/view/29451)已经研究 DP 噪声对 Adam 二阶矩的偏置及修正。本轮时变联邦权重递推属于适配，不能直接宣称修正思想原创。
- [随机超参数搜索研究](https://jmlr.org/papers/v13/bergstra12a.html)支持认真考虑有效维度，但不能替代本任务的效率实测。
- [Adaptive Clipping](https://proceedings.neurips.cc/paper/2021/hash/91cff01af640a24e7f9f7a5ab407889f-Abstract.html)讨论用户级 FL 的在线私有分位数裁剪；本轮是记录级固定 C 的离线选择，不能把它改称该自适应机制或据此宣称新的动态裁剪。

这里仅保存原始来源页面，不自行生成或替换 BibTeX。若后续正式纳入引用，沿用用户规定的 Google Scholar 引用/BibTeX 交接流程。
''')
    verification=dict(at=now(),status='passed',stage_receipts=len(receipts),failures=sum(len(r['failures']) for r in receipts),
        paired_record_checks=len(records),timing_pairs=len(a['comparisons']),timing_invalid_or_segmented=sum(not r['both_uninterrupted'] for r in a['comparisons']),
        protocol_interpretation=warning,C_adoption=adoption,A_efficiency=adecision,source_checks='source_freeze.json',manuscript_modified=False)
    save(OUT/'verification.json',verification)
    write('三方向研究总报告.md',f'''# 三方向补充研究完成记录

{warning}

本轮实际完成的阶段、条件进入/结束决定和校验在 `../verification.json`。C 四组机制及三个固定子集已覆盖；B 的预算、日程和条件组合均按冻结入口执行；A 实际计时覆盖全部预定任务/作用域/目录，并保留失效计时及等待。

{tab(['方向','任务','判定','论文用途','限制'],statusrows)}

请依次阅读 [C报告](C_方向报告.md)、[B报告](B_方向报告.md)、[A报告](A_方向报告.md) 和 [算法/论文纳入决策](算法与论文纳入决策.md)。完整指标在 [全部阶段指标](全部阶段指标.csv)。开发状态 advance 是调度门槛，不是显著性检验或临床认证。

已完成计划范围不等于穷尽所有模型、参数或人群。外部患者验证、完整重新抽样选参的推断和新增算法族不属于本轮，不以继续刷种子追求 FedSift 获胜。若结论仍不足，明确保留为条件性或负结果。
''')
