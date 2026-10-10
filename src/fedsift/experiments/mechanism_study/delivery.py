"""Generate bounded research conclusions only from completed evidence."""
import json
from .common import OUT,read,save,now,protect,sources,write_text

def write_final_reports(result):
    if result['status']!='complete':raise ValueError('Confirmation incomplete')
    if protect()!=read(OUT/'protected_before.json'):raise ValueError('Protected artifact changed')
    a=read(OUT/'decisions/A_search.json')['decisions']
    bc=read(OUT/'decisions/BC.json')['decisions']
    reports={'A':a,'B':[r for r in bc if r['candidate'].startswith('B_')],
             'C':[r for r in bc if r['candidate'].startswith('C_')]}
    titles={'A':'搜索空间与尺度','B':'噪声二阶矩修正','C':'裁剪、正则化与概率误差'}
    for direction,rows in reports.items():
        text=[f'# {direction}：{titles[direction]}','',
            '以下为开发阶段配对复核。advance/conditional 是研究调度状态，不是显著性或临床有效性结论。','',
            '|任务|候选|对照|初始噪声差值|补充噪声差值|改善开发集合数|分支结论|',
            '|---|---|---|---:|---:|---:|---|']
        for row in rows:
            d=row.get('log_loss_differences',[None,None])
            text.append(f"|{row['dataset']}|{row['candidate']}|{row['parent']}|{d[0]}|{d[1]}|{row.get('improved_scopes','')}|{row['status']}|")
        text+=['','详细逐折指标、父配置和候选记录见 results、stages、decisions；主结果保留全部记录。',
               '冻结确认结果见总报告。开发过程使用过这些公开任务，确认属于内部重复评价。']
        write_text(OUT/'reports'/f'{direction}_方向报告.md','\n'.join(text)+'\n')
    main=['# 三方向研究结果与瓶颈归纳','',
          '结论基于完成的开发循环及冻结后的三次外层五折内部确认。差值均为候选减去对照，负值表示 log loss 改善。','',
          '|任务|比较|log loss 差值|条件记录组同时区间|判定|','|---|---|---:|---|---|']
    decisions=[]
    for row in result['contrasts']:
        if row['epsilon']!=8:continue
        low,high=row['conditional_group_bonferroni_interval']
        repeats=list(row['repeat_differences'].values())
        if high<0 and all(v<0 for v in repeats):status='支持当前内部评价下的改进'
        elif row['log_loss_difference']<0:status='条件性改善或证据不足'
        elif low>0:status='该候选在当前评价下更差'
        else:status='未观察到确定收益'
        main.append(f"|{row['dataset']}|{row['candidate']} − {row['parent']}|{row['log_loss_difference']:.8f}|[{low:.8f}, {high:.8f}]|{status}|")
        decisions.append(dict(dataset=row['dataset'],candidate=row['candidate'],status=status))
    main+=['','## 原因归纳与证据边界','',
        '- 实现：原路径已逐轮回放；发现并隔离修复的是极端共同噪声尺度下的校准数值入口，不等同于证明原实验全部受其影响。',
        '- 搜索：A 报告区分候选覆盖、目录随机性、局部尺度和规模迁移；不能用更多候选的改善单独证明筛选机制有效。',
        '- 优化器：B 的结论以重新调参的未修正父方法为对照；DP-AdamBC 类修正属于已有思想的当前适配。',
        '- 裁剪与概率：C 保留所有记录的主指标，并单列校准、类别和尾部贡献；不以删去困难记录定义成功。',
        '- 协议：噪声、划分和固定预测的记录组区间分别覆盖不同变异来源；没有新的独立患者或机构验证。',
        '- 形式隐私：报告单次既定机制及其边界，不宣称整个调参/多次发布过程共用同一总预算。','',
        '## 交付索引','',
        '- A_方向报告.md、B_方向报告.md、C_方向报告.md：方向结果。',
        '- results/A4_conclusion.json：训练规模迁移。',
        '- results/C4_C5_probability_diagnosis.json：校准及尾部诊断。',
        '- decisions/B4.json、decisions/combination.json：条件分支进入及停止理由。',
        '- confirmation_freeze.json、confirmation_all_budget_selections.json：外层评价前冻结。',
        '- results/confirmation.json：完整主指标、辅助指标和区间。',
        '- runs.sqlite、stages/、hypotheses/：可复核的运行与研究问题。','',
        '正式在线文稿未修改。本版外层结果已揭示，后续算法修改必须登记为新版本。']
    write_text(OUT/'reports/三方向研究总报告.md','\n'.join(main)+'\n')
    save(OUT/'final_decisions.json',dict(at=now(),decisions=decisions))
    save(OUT/'completion.json',dict(at=now(),status='complete',development_complete=True,
         confirmation_complete=True,protected_unchanged=True,sources=sources(),reports=list(reports),
         manuscript_modified=False))
