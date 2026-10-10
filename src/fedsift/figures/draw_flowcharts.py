"""Draw the five FedSift mechanisms as reproducible vector flowcharts."""
from fedsift.paths import RESULTS_ROOT
from pathlib import Path
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch

HERE=Path(__file__).parent
OUT=Path(os.environ.get('FEDSIFT_FIGURE_OUTPUT', str(RESULTS_ROOT/'figures'))); OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'], 'font.size':8.5,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
INK='#21333F'; BLUE='#346F96'; TEAL='#287E72'; GOLD='#AD7A35'; SLATE='#647684'
FILLS={BLUE:'#EDF4F9',TEAL:'#ECF6F2',GOLD:'#FBF3E6',SLATE:'#F2F5F7'}
LINE='#5E6D78'; SPECS=[]; TEXTS=[]; NODES=[]; EDGES=[]

def canvas(height):
 global TEXTS,NODES,EDGES
 TEXTS=[]; NODES=[]; EDGES=[]
 f,a=plt.subplots(figsize=(6.3,height));f.subplots_adjust(0,0,1,1)
 a.set(xlim=(0,6.3),ylim=(0,height));a.axis('off')
 return f,a

def label(a,x,y,s,size=8.4,ha='center',bold=False,color=INK):
 t=a.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,
  fontweight='bold' if bold else 'normal',linespacing=1.12,zorder=5)
 TEXTS.append(t);return t

def box(a,x,y,w,h,s,color=BLUE,kind='process',size=8.4):
 if kind=='decision':
  p=Polygon([(x+w/2,y+h),(x+w,y+h/2),(x+w/2,y),(x,y+h/2)],
   fc=FILLS[color],ec=color,lw=.85,zorder=3)
 elif kind=='data':
  p=Polygon([(x+.07,y+h),(x+w,y+h),(x+w-.07,y),(x,y)],
   fc=FILLS[color],ec=color,lw=.85,zorder=3)
 elif kind in ('state','end'):
  p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.09',
   fc=FILLS[color],ec=color,lw=.85,zorder=3)
 else:
  p=Rectangle((x,y),w,h,fc=FILLS[color],ec=color,lw=.85,zorder=3)
 a.add_patch(p)
 t=label(a,x+w/2,y+h/2,s,size)
 NODES.append((t,x,y,w,h,kind))
 return (x,y,w,h)

def wire(a,pts,dashed=False):
 if len(pts)>2:a.plot(*zip(*pts[:-1]),color=LINE,lw=.78,ls='--' if dashed else '-',zorder=1)
 a.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=8,
  color=LINE,lw=.78,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0,zorder=2))
 EDGES.append({'points':pts,'meaning':'沿用上一轮模型或历史统计' if dashed else '数据或计算依赖'})

def join(a,x,y):a.plot(x,y,'o',ms=2.3,color=LINE,zorder=2)

def region(a,x,y,w,h,s,color=SLATE):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.06',
  fc='white',ec='#BDCBD3',lw=.65,zorder=0))
 a.add_patch(Rectangle((x+.01,y+h-.30),w-.02,.29,fc=FILLS[color],ec='none',zorder=0))
 label(a,x+.10,y+h-.15,s,8.5,ha='left',bold=True,color=color)

def records(a,x,y,w,h,s,color=SLATE):
 # A stack denotes a collection of records, rather than measured observations.
 for dx,dy in [(0.06,.06),(.03,.03),(0,0)]:
  a.add_patch(Rectangle((x+dx,y+dy),w-.06,h-.06,fc='white',ec=color,lw=.7,zorder=3))
 t=label(a,x+(w-.06)/2,y+(h-.06)/2,s,8.2)
 NODES.append((t,x,y,w-.06,h-.06,'record collection'))

def save(f,a,name,focus):
 f.set_figheight(f.get_figheight()*.86)
 f.canvas.draw();renderer=f.canvas.get_renderer();issues=[]
 for t,x,y,w,h,kind in NODES:
  r=t.get_window_extent(renderer).transformed(a.transData.inverted())
  if r.x0<x+.018 or r.x1>x+w-.018 or r.y0<y+.012 or r.y1>y+h-.012:
   issues.append(t.get_text())
 for ext in ['pdf','svg','png']:f.savefig(OUT/f'{name}.{ext}',dpi=300,facecolor='white')
 f.savefig(OUT/f'{name}_页面宽度.png',dpi=155,facecolor='white')
 SPECS.append({'figure':name,'scientific_focus':focus,'height_inches':f.get_figheight(),
  'labels':[t.get_text() for t in TEXTS],'edges':EDGES,'node_text_checks':issues,
  'empirical_values':0,'display_equations':0})
 plt.close(f)

# 1. Parallel institutions and a repeated server cycle determine the topology.
f,a=canvas(4.88)
region(a,.12,3.88,6.06,.86,'训练准备',SLATE)
records(a,.26,4.02,1.01,.38,'公共记录',TEAL)
box(a,1.57,4.02,1.62,.39,'拟合预处理与初始模型',TEAL,size=8.0)
box(a,3.54,4.02,1.08,.39,'预算与总轮数',GOLD,'data',8.2)
box(a,4.91,4.02,1.10,.39,'校准各轮噪声',GOLD,size=8.2)
wire(a,[(1.27,4.19),(1.57,4.19)])
wire(a,[(4.62,4.21),(4.91,4.21)])
region(a,.12,.87,1.65,2.81,'各客户端并行计算',BLUE)
region(a,2.12,.87,4.06,2.81,'服务器合并更新并选择移动比例',TEAL)
box(a,.29,2.90,1.31,.38,'接收全局模型\n与当轮噪声设置',BLUE,'state',8.0)
box(a,.29,2.18,1.31,.49,'客户端 1\n按记录裁剪梯度并加噪',BLUE,size=7.8)
box(a,.29,1.44,1.31,.49,'客户端 K\n按记录裁剪梯度并加噪',BLUE,size=7.8)
label(a,.94,2.06,'⋮',13)
wire(a,[(2.38,4.02),(2.38,3.83),(.95,3.83),(.95,3.28)])
wire(a,[(.95,2.90),(.95,2.80),(.22,2.80),(.22,2.425),(.29,2.425)])
wire(a,[(.22,2.425),(.22,1.685),(.29,1.685)])
wire(a,[(5.46,4.02),(5.46,3.83),(2.38,3.83)]);join(a,2.38,3.83)
box(a,.29,.99,1.31,.28,'按发布消息累计隐私损失',GOLD,size=7.4)
box(a,2.37,2.91,1.58,.39,'按样本权重合并私有增量',BLUE,size=8.0)
box(a,4.32,2.91,1.61,.39,'结合历史更新构造方向',BLUE,size=8.1)
wire(a,[(1.60,2.425),(1.97,2.425),(1.97,3.105),(2.37,3.105)])
wire(a,[(1.60,1.685),(1.97,1.685),(1.97,2.425)]);join(a,1.97,2.425)
wire(a,[(1.97,1.685),(1.97,1.11),(1.60,1.11)])
wire(a,[(3.95,3.105),(4.32,3.105)])
box(a,4.32,2.18,1.61,.46,'按任务设置\n应用公共曲率变换',TEAL)
wire(a,[(5.125,2.91),(5.125,2.64)])
box(a,2.37,2.12,1.58,.58,'本轮查询公共损失\n且至少有两条记录？',GOLD,'decision',7.6)
wire(a,[(4.32,2.41),(3.95,2.41)])
box(a,2.37,1.39,1.58,.42,'比较同一记录的损失\n筛选更新比例',TEAL,size=8.1)
wire(a,[(3.16,2.12),(3.16,1.81)]);label(a,3.36,1.97,'是',7.5)
box(a,4.32,1.39,1.61,.42,'采用完整步长',SLATE)
wire(a,[(3.16,2.70),(3.16,2.80),(4.12,2.80),(4.12,1.60),(4.32,1.60)])
label(a,4.15,2.03,'其余',7.1)
box(a,3.35,.99,2.01,.28,'更新全局模型并保存历史统计',BLUE,'state',7.7)
wire(a,[(3.16,1.39),(3.16,1.13),(3.35,1.13)])
wire(a,[(5.125,1.39),(5.125,1.27)])
wire(a,[(5.36,1.13),(6.24,1.13),(6.24,3.73),(.07,3.73),(.07,3.09),(.29,3.09)],True)
box(a,.26,.14,1.61,.43,'训练后的概率模型',BLUE,'data',8.3)
box(a,2.36,.14,1.62,.43,'用独立记录选择分类阈值',GOLD,size=8.0)
box(a,4.51,.14,1.50,.43,'输出概率与分类结果',TEAL,'end',8.1)
wire(a,[(4.35,.99),(4.35,.72),(1.07,.72),(1.07,.57)])
wire(a,[(1.87,.355),(2.36,.355)]);wire(a,[(3.98,.355),(4.51,.355)])
save(f,a,'fig01_training_workflow','公共准备、并行客户端、服务器更新及下一轮反馈')

# 2. The clipping decision separates shortening from preserving a gradient.
f,a=canvas(3.10)
region(a,.12,.12,1.44,2.85,'训练前确定噪声',GOLD)
box(a,.24,2.16,1.20,.42,'目标预算、总轮数\n与两阶段噪声比例',GOLD,'data',7.9)
box(a,.24,1.41,1.20,.43,'按全部轮次\n计算累计隐私上界',GOLD,size=8.1)
box(a,.24,.65,1.20,.44,'调整共同噪声尺度\n使上界满足目标预算',GOLD,size=7.8)
wire(a,[(.84,2.16),(.84,1.84)]);wire(a,[(.84,1.41),(.84,1.09)])
region(a,1.76,.12,4.42,2.85,'每轮分别计算记录贡献，再形成上传增量',BLUE)
records(a,1.93,2.13,1.02,.43,'本地记录',BLUE)
box(a,1.93,1.35,1.02,.47,'每条记录分别\n计算梯度',BLUE,size=8.1)
wire(a,[(2.41,2.13),(2.41,1.82)])
box(a,3.26,1.29,1.34,.59,'梯度向量的长度\n超过裁剪阈值？',GOLD,'decision',7.7)
wire(a,[(2.95,1.585),(3.26,1.585)])
box(a,4.90,2.13,1.07,.43,'按比例缩短\n至裁剪阈值',BLUE,size=8.2)
box(a,4.90,1.35,1.07,.43,'保留该记录\n的梯度',SLATE,size=8.2)
wire(a,[(3.93,1.88),(3.93,2.345),(4.90,2.345)]);label(a,4.19,2.49,'超过',7.1)
wire(a,[(4.60,1.585),(4.90,1.585)]);label(a,4.75,1.77,'阈值内',7.1)
box(a,3.31,.48,1.29,.44,'将各记录梯度求和\n加入高斯噪声并取平均',BLUE,size=7.7)
wire(a,[(5.97,2.345),(6.07,2.345),(6.07,1.05),(3.955,1.05),(3.955,.92)])
wire(a,[(5.435,1.35),(5.435,1.05)]);join(a,5.435,1.05)
wire(a,[(1.44,.87),(1.65,.87),(1.65,.35),(3.12,.35),(3.12,.70),(3.31,.70)])
box(a,4.90,.48,1.07,.44,'更新本地模型\n上传参数增量',TEAL,'data',8.0)
wire(a,[(4.60,.70),(4.90,.70)])
save(f,a,'fig02_private_local_training','逐记录梯度裁剪的两类处理，以及全程预算到当轮加噪的依赖')

# 3. Two history summaries run in parallel; a separate public-data branch transforms the direction.
f,a=canvas(3.63)
box(a,.14,2.78,1.22,.47,'按样本权重合并增量\n加入正则化更新',BLUE,size=8.0)
box(a,1.80,3.05,1.72,.43,'一阶矩：加权平均历史增量',BLUE,'state',8.0)
box(a,1.80,2.20,1.72,.43,'二阶矩：加权平均增量平方',BLUE,'state',8.0)
wire(a,[(1.36,3.015),(1.55,3.015),(1.55,3.265),(1.80,3.265)])
wire(a,[(1.55,3.015),(1.55,2.415),(1.80,2.415)]);join(a,1.55,3.015)
box(a,4.05,2.78,2.09,.47,'按坐标调整一阶矩的幅度\n得到 FedAdam 更新方向',BLUE,size=8.4)
wire(a,[(3.52,3.265),(3.78,3.265),(3.78,3.09),(4.05,3.09)])
wire(a,[(3.52,2.415),(3.78,2.415),(3.78,2.94),(4.05,2.94)])
# Return arrows denote recursive use of the preceding round, not extra clients.
wire(a,[(2.96,3.48),(2.96,3.54),(1.67,3.54),(1.67,3.36),(1.80,3.36)],True)
wire(a,[(2.96,2.20),(2.96,2.10),(1.67,2.10),(1.67,2.31),(1.80,2.31)],True)
region(a,.14,.20,3.38,1.64,'公共记录提供不同方向的损失变化信息',TEAL)
records(a,.27,1.02,.94,.40,'公共记录',TEAL)
box(a,1.55,1.02,1.80,.43,'计算损失的二阶导数矩阵\n按预定轮次刷新',TEAL,size=8.1)
wire(a,[(1.21,1.205),(1.55,1.205)])
box(a,.27,.38,3.08,.40,'按曲率的倒数设定变换比例，并限制比例差异',TEAL,size=8.1)
wire(a,[(2.45,1.02),(2.45,.78)])
box(a,4.34,1.79,1.40,.58,'本任务启用\n公共曲率变换？',GOLD,'decision',8.0)
wire(a,[(5.095,2.78),(5.095,2.37)])
box(a,4.11,.96,1.84,.43,'变换方向后恢复向量长度',TEAL,size=8.3)
wire(a,[(5.04,1.79),(5.04,1.39)]);label(a,5.27,1.60,'启用',7.3)
wire(a,[(3.35,.58),(3.72,.58),(3.72,1.175),(4.11,1.175)])
box(a,4.11,.20,1.84,.40,'用于构造候选模型的方向',BLUE,'end',8.3)
wire(a,[(5.03,.96),(5.03,.60)])
wire(a,[(5.74,2.08),(6.12,2.08),(6.12,.40),(5.95,.40)])
label(a,6.01,1.64,'直接\n采用',7.1)
save(f,a,'fig03_server_direction','历史增量与增量平方分别递推，公共二阶导数矩阵控制可选方向变换')

# 4. A shared record collection splits into two predictions, which must meet again before selection.
f,a=canvas(3.18)
box(a,.14,2.25,1.17,.68,'本轮查询损失\n且至少有\n两条记录？',GOLD,'decision',7.2)
records(a,1.66,2.38,1.13,.41,'同一批公共记录',TEAL)
wire(a,[(1.31,2.585),(1.66,2.585)]);label(a,1.48,2.78,'是',7.3)
box(a,3.16,2.54,1.34,.43,'完整步长模型\n计算参照损失',BLUE,size=8.1)
box(a,3.16,1.77,1.34,.43,'缩小步长的模型\n计算候选损失',TEAL,size=8.1)
wire(a,[(2.79,2.585),(2.98,2.585),(2.98,2.755),(3.16,2.755)])
wire(a,[(2.98,2.585),(2.98,1.985),(3.16,1.985)]);join(a,2.98,2.585)
box(a,4.87,2.12,1.27,.43,'同一记录的\n两次损失相减',TEAL,size=8.4)
wire(a,[(4.50,2.755),(4.69,2.755),(4.69,2.41),(4.87,2.41)])
wire(a,[(4.50,1.985),(4.69,1.985),(4.69,2.25),(4.87,2.25)])
box(a,4.87,1.32,1.27,.43,'计算平均改善量\n及其标准误',TEAL,size=8.3)
wire(a,[(5.505,2.12),(5.505,1.75)])
box(a,2.90,.46,1.64,.65,'存在合格候选？',GOLD,'decision',8.3)
box(a,2.90,1.32,1.64,.43,'判断平均改善是否超过\n下限和标准误的预定倍数',GOLD,size=7.7)
wire(a,[(4.87,1.535),(4.54,1.535)])
wire(a,[(3.72,1.32),(3.72,1.11)])
box(a,.14,.49,1.17,.44,'采用完整步长',SLATE,size=8.1)
wire(a,[(.725,2.25),(.725,.93)]);label(a,.98,1.46,'其余',7.3)
wire(a,[(2.90,.785),(1.31,.785)]);label(a,2.10,.96,'其余',7.3)
box(a,4.87,.57,1.27,.43,'选择平均损失\n最小的合格候选',TEAL,size=8.1)
wire(a,[(4.54,.785),(4.87,.785)]);label(a,4.70,.96,'存在',7.2)
box(a,2.41,.08,2.13,.28,'更新全局模型，保留本轮历史统计',BLUE,'end',7.8)
wire(a,[(.725,.49),(.725,.22),(2.41,.22)])
wire(a,[(5.505,.57),(5.505,.22),(4.54,.22)])
save(f,a,'fig04_step_selection','同一记录的参照与候选损失先相减，再汇总并选择更新比例')

# 5. Several inner fits converge to one selected model; the threshold then has its own decision.
f,a=canvas(2.23)
records(a,.14,1.64,1.04,.42,'候选超参数',BLUE)
box(a,1.48,1.66,1.33,.43,'各内层训练折\n分别训练并预测验证折',BLUE,size=7.9)
box(a,3.17,1.66,1.25,.43,'合并验证预测\n比较损失与排序指标',BLUE,size=7.9)
box(a,4.79,1.66,1.36,.43,'按所选超参数\n重新训练最终模型',TEAL,size=8.1)
wire(a,[(1.18,1.85),(1.48,1.85)]);wire(a,[(2.81,1.875),(3.17,1.875)])
wire(a,[(4.42,1.875),(4.79,1.875)])
records(a,.14,.37,1.04,.42,'独立阈值选择集',GOLD)
box(a,1.48,.38,1.33,.43,'计算各分类阈值的\n检出比例与误报情况',GOLD,size=7.9)
box(a,3.17,.29,1.25,.62,'存在达到预定\n检出比例的阈值？',GOLD,'decision',7.8)
wire(a,[(1.18,.58),(1.48,.58)]);wire(a,[(2.81,.595),(3.17,.595)])
wire(a,[(5.47,1.66),(5.47,1.44),(2.145,1.44),(2.145,.81)])
box(a,4.79,.84,1.36,.44,'优先提高阴性识别比例\n再比较精确率与阈值',TEAL,size=7.6)
box(a,4.79,.12,1.36,.44,'优先提高阳性检出比例\n再比较其余指标',SLATE,size=7.6)
wire(a,[(3.795,.91),(3.795,1.06),(4.79,1.06)]);label(a,4.15,1.22,'存在',7.2)
wire(a,[(3.795,.29),(3.795,.23),(4.79,.23)]);label(a,4.17,.38,'其余',7.2)
save(f,a,'fig05_parameter_selection','用内层验证选择训练参数，用独立记录选择满足检出要求的分类阈值')

(OUT/'method_layout.json').write_text(json.dumps(SPECS,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps([{'figure':s['figure'],'checks':s['node_text_checks']} for s in SPECS],ensure_ascii=False))
