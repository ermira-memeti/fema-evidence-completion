from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import BarChart, Reference
from openpyxl.workbook.properties import CalcProperties
from openpyxl.utils import get_column_letter

OUT=Path(os.environ.get('FEMA_CLOSURE_OUT',str(Path(__file__).resolve().parent.parent/'results'/'analysis_closure')))
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
summary=pd.read_csv(OUT/'04_verified_summary_all16.csv')
strata=pd.read_csv(OUT/'05_stratified_performance.csv')
profile=pd.read_csv(OUT/'01_question_evidence_profile.csv')
curve=pd.read_csv(OUT/'02_topk_all_16_configurations.csv')
stat=pd.read_csv(OUT/'06_paired_tests_with_multiple_comparisons.csv')
scenario=pd.read_csv(OUT/'09_annotation_sensitivity_all16.csv')
perq=pd.read_csv(OUT/'03_question_config_metrics_at5.csv')
movement=pd.read_csv(OUT/'07_candidate_promotion_and_displacement.csv')
base='E0_C0_A0_R0';adj='E0_C0_A1_R0';full='E1_C1_A1_R1';ca='E0_C1_A1_R0'
labels={base:'Hybrid-RRF',adj:'Adjacency only',full:'Full-IKO-V2',ca:'Concept + adjacency'}

# Figures: use matplotlib default colors to preserve independent style decisions.
def save(fig,stem):
    fig.savefig(FIG/(stem+'.svg'),bbox_inches='tight')
    fig.savefig(FIG/(stem+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)

methods=[base,full,ca,adj]
vals=summary.set_index('configuration').loc[methods]
fig,ax=plt.subplots(figsize=(9.2,4.9))
x=np.arange(len(methods));w=.35
b1=ax.bar(x-w/2,100*vals.complete_at5,width=w,label='Complete Evidence@5')
b2=ax.bar(x+w/2,100*vals.ecs_at5,width=w,label='ECS@5')
ax.set_xticks(x,[labels[z] for z in methods]);ax.set_ylim(0,100);ax.set_ylabel('Held-out questions / evidence (%)');ax.set_title('Evidence recovery at k = 5 (24 held-out questions)')
ax.bar_label(b1,fmt='%.1f',padding=3,fontsize=8);ax.bar_label(b2,fmt='%.1f',padding=3,fontsize=8)
ax.legend(loc='upper left');save(fig,'figure_01_primary_results')

fig,ax=plt.subplots(figsize=(9,5))
size=strata[(strata.stratum_type=='evidence_size_stratum') & strata.configuration.isin([base,adj,full])]
classes=['2 chunks','3-5 chunks'];x=np.arange(len(classes));w=.25
for j,m in enumerate([base,full,adj]):
    ss=size[size.configuration==m].set_index('stratum_value').loc[classes]
    bars=ax.bar(x+(j-1)*w,100*ss.ecs_at5,width=w,label=labels[m]);ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
ax.set_ylim(0,100);ax.set_xticks(x,[f'{c} (n={19 if c=="2 chunks" else 5})' for c in classes]);ax.set_ylabel('Mean ECS@5 (%)');ax.set_title('Evidence coverage by annotated evidence-set size');ax.legend();save(fig,'figure_02_evidence_set_size')

fig,ax=plt.subplots(figsize=(9,5))
pol=strata[(strata.stratum_type=='policy_code') & strata.configuration.isin([base,full,adj])]
policy=['DW','GP','RCBAP'];x=np.arange(len(policy));w=.25
for j,m in enumerate([base,full,adj]):
    ss=pol[pol.configuration==m].set_index('stratum_value').loc[policy]
    bars=ax.bar(x+(j-1)*w,100*ss.ecs_at5,width=w,label=labels[m]);ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
ax.set_ylim(0,100);ax.set_xticks(x,['Dwelling (n=8)','General Property (n=8)','RCBAP (n=8)']);ax.set_ylabel('Mean ECS@5 (%)');ax.set_title('Evidence coverage by FEMA form');ax.legend();save(fig,'figure_03_policy_heterogeneity')

for metric,label,stem in [('ecs','ECS','figure_04_ecs_topk'),('complete_evidence','Complete Evidence','figure_05_complete_topk')]:
    fig,ax=plt.subplots(figsize=(8,4.7))
    for m in [base,full,adj]:
        d=curve[curve.configuration==m].sort_values('k')
        ax.plot(d.k,100*d[metric],marker='o',linewidth=2,label=labels[m])
    ax.axvline(5,color='gray',linestyle='--',alpha=.65)
    ax.set_xticks(range(1,11));ax.set_ylim(0,100);ax.set_xlabel('Retrieved passage budget (k)');ax.set_ylabel(f'{label}@k (%)');ax.set_title(f'{label} across retrieval cutoffs (same saved top-10 rankings)');ax.legend();save(fig,stem)

fig,ax=plt.subplots(figsize=(9,3.8))
counts=profile.locality_stratum.value_counts().reindex(['same-page','cross-page']).fillna(0)
bars=ax.bar(['All required chunks\non one page','Required chunks\nacross pages'],counts.values)
ax.set_ylim(0,25);ax.set_ylabel('Number of questions (N=24)');ax.set_title('Benchmark evidence locality: a major generalizability constraint');ax.bar_label(bars,padding=5)
save(fig,'figure_06_evidence_locality')

pq=perq.pivot(index='question_id',columns='configuration',values='ecs').sort_index()
delta=pq[adj]-pq[base]
fig,ax=plt.subplots(figsize=(9.2,7.7))
ax.barh(np.arange(len(delta)),100*delta.values)
ax.set_yticks(np.arange(len(delta)),delta.index,fontsize=7);ax.invert_yaxis();ax.axvline(0,color='black',linewidth=.8)
ax.set_xlabel('Adjacency-only minus Hybrid-RRF, ECS@5 (percentage points)');ax.set_title('Paired question-level changes: 8 improved, 1 declined, 15 tied')
save(fig,'figure_07_question_level_ecs_differences')

fig,ax=plt.subplots(figsize=(9,4.9))
for m in [base,full,adj]:
    ss=scenario[scenario.configuration==m].set_index('scenario').loc[['Stage6_original','Scenario_A_additions','Scenario_B_revision']]
    ax.plot(range(3),100*ss.ecs_at5,marker='o',linewidth=2,label=labels[m])
ax.set_xticks(range(3),['Original mapping\n57 evidence units','Scenario A\n59 evidence units','Scenario B\n58 evidence units']);ax.set_ylim(60,90)
ax.set_ylabel('Mean ECS@5 (%)');ax.set_title('Annotation sensitivity using unchanged retrieval rankings');ax.legend()
save(fig,'figure_08_annotation_sensitivity')

# All 16 configs, in a single vector graphic.
rows=summary.sort_values('ecs_at5',ascending=True)
fig,ax=plt.subplots(figsize=(8.6,7.2))
y=np.arange(len(rows));ax.barh(y,100*rows.ecs_at5)
ax.set_yticks(y,rows.configuration,fontsize=8)
ax.set_xlim(0,100);ax.set_xlabel('ECS@5 (%)');ax.set_title('All 16 post-hoc mechanism configurations (N=24)')
for i,v in enumerate(rows.ecs_at5):ax.text(100*v+1,i,f'{100*v:.1f}',va='center',fontsize=7)
save(fig,'figure_09_sixteen_configurations')

# Development-split complexity: the primary motivation for studying multi-passage completion.
devcomplex=pd.read_csv(OUT/'19_development_single_multi_performance.csv')
fig,ax=plt.subplots(figsize=(9,5))
x=np.arange(2);w=.25
for j,m in enumerate([base,full,adj]):
    ss=devcomplex[devcomplex.configuration==m].set_index('evidence_complexity').loc[['single-chunk','multi-chunk']]
    bars=ax.bar(x+(j-1)*w,100*ss.ecs_at5,width=w,label=labels[m]);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
ax.set_xticks(x,['Single passage (n=17)','Multiple passages (n=7)']);ax.set_ylim(0,100)
ax.set_ylabel('Development ECS@5 (%)');ax.set_title('Development result reversal by evidence requirement size')
ax.legend();save(fig,'figure_10_development_single_multi')

fig,ax=plt.subplots(figsize=(8.7,4.5))
comp=pd.read_csv(OUT/'20_development_vs_heldout_benchmark_composition.csv').set_index('split').loc[['development','heldout']]
xx=np.arange(2);single=comp.single_passage_questions.values;multi=comp.multi_passage_questions.values
b1=ax.bar(xx,single,label='Single-passage questions');b2=ax.bar(xx,multi,bottom=single,label='Multi-passage questions')
ax.set_xticks(xx,['Development','Held-out']);ax.set_ylim(0,25);ax.set_ylabel('Number of questions');ax.set_title('Different evaluation tasks across the two 24-question splits')
for i in range(2):
    if single[i]:ax.text(i,single[i]/2,str(single[i]),ha='center',va='center',fontsize=11)
    if multi[i]:ax.text(i,single[i]+multi[i]/2,str(multi[i]),ha='center',va='center',fontsize=11)
ax.legend();save(fig,'figure_11_split_complexity_shift')

# workbook: raw question metrics imported; main metrics and improvements are live Excel formulas.
wb=Workbook();intro=wb.active;intro.title='ReadMe'
intro.append(['FEMA final data-analysis closure','Value'])
intro.append(['Scope','24 held-out questions across three FEMA SFIP forms; post-hoc exploratory'])
intro.append(['Input','Saved ranked results from 05_Mechanism_Isolation.ipynb; no rerun of retrieval'])
intro.append(['Benchmark observation','23/24 gold evidence sets are same-page; 1/24 cross-page'])
intro.append(['Annotation labels','Project files mark original gold mapping as provisional'])
intro.append(['External expert confirmation','Reported by author; detailed protocol not included in files'])
intro.append(['Formula usage','Results formulas calculate mean scores using the QuestionMetrics sheet'])
intro.append(['Statistical interpretation','ECS sign tests exploratory; Holm correction covers 15 vs baseline'])
intro.append(['Code','analysis/fema_analysis_closure.py'])
intro.append(['Figures','figures/*.svg are vector-editable in suitable graphics applications'])

raw=wb.create_sheet('QuestionMetrics')
rawheaders=['Configuration','QuestionID','Policy','RequiredChunks','Locality','Hit@5','MRR@5','Complete@5','ECS@5']
raw.append(rawheaders)
rdata=perq.sort_values(['configuration','question_id'])
for r in rdata.itertuples():
    raw.append([r.configuration,r.question_id,r.policy_code,int(r.required_distinct_chunks),r.locality_stratum,int(r.hit),float(r.reciprocal_rank),int(r.complete_evidence),float(r.ecs)])

result=wb.create_sheet('Results')
result.append(['Configuration','Method','Questions','Hit@5','MRR@5','Complete@5','ECS@5','ECS vs baseline (pp)','Complete vs baseline (pp)'])
confs=sorted(rdata.configuration.unique())
for idx,cfg in enumerate(confs):
    row=idx+2; low=2+idx*24;high=low+23
    label=labels.get(cfg,cfg)
    result.append([cfg,label,f'=COUNT(QuestionMetrics!H{low}:H{high})',f'=AVERAGE(QuestionMetrics!F{low}:F{high})',
                   f'=AVERAGE(QuestionMetrics!G{low}:G{high})',f'=AVERAGE(QuestionMetrics!H{low}:H{high})',
                   f'=AVERAGE(QuestionMetrics!I{low}:I{high})',f'=(G{row}-$G$2)*100',f'=(F{row}-$F$2)*100'])
# Charts drawn against formula-backed Result cells; Excel recalculates on open.
chart=BarChart();chart.type='col';chart.grouping='clustered';chart.title='Complete evidence and ECS@5';chart.y_axis.title='Proportion';chart.x_axis.title='Configuration'
chart.add_data(Reference(result,min_col=6,max_col=7,min_row=1,max_row=17),titles_from_data=True)
chart.set_categories(Reference(result,min_col=1,min_row=2,max_row=17));chart.width=25;chart.height=12
result.add_chart(chart,'K2')

sources=[
    ('EvidenceProfile','01_question_evidence_profile.csv'),
    ('Strata','05_stratified_performance.csv'),
    ('TopK','02_topk_all_16_configurations.csv'),
    ('PairedStats','06_paired_tests_with_multiple_comparisons.csv'),
    ('Sensitivity','09_annotation_sensitivity_all16.csv'),
    ('Interventions','07_candidate_promotion_and_displacement.csv'),
    ('DuplicateCheck','10_duplicate_text_sensitivity.csv'),
    ('DevHeldout','13_development_heldout_contrast.csv'),
    ('OriginalFour','15_original_four_verified_summary.csv'),
    ('OriginalStrata','16_original_four_stratified.csv'),
    ('DevelopmentProfile','18_development_evidence_profile.csv'),
    ('DevByComplexity','19_development_single_multi_performance.csv'),
    ('Composition','20_development_vs_heldout_benchmark_composition.csv')
]
for sheetname,filename in sources:
    ws=wb.create_sheet(sheetname)
    data=pd.read_csv(OUT/filename,keep_default_na=False)
    ws.append([str(c) for c in data.columns])
    for row in data.itertuples(index=False,name=None):
        vals=[]
        for x in row:
            if isinstance(x,(np.integer,np.floating)):x=x.item()
            if isinstance(x,str) and x.startswith('='):x="'"+x
            vals.append(x)
        ws.append(vals)

navy='193047';teal='008E87';green='177245';gray='596A78';lt='EAF1F5';orange='B96612'
for ws in wb:
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='C2' if ws.title=='QuestionMetrics' else 'B2'
    ws.row_dimensions[1].height=36
    ws.auto_filter.ref=f'A1:{get_column_letter(ws.max_column)}{ws.max_row}'
    for cell in ws[1]:
        cell.fill=PatternFill('solid',fgColor=navy)
        cell.font=Font(name='Aptos',bold=True,color='FFFFFF',size=10)
        cell.alignment=Alignment(wrap_text=True,vertical='center')
    for col in ws.columns:
        letter=col[0].column_letter
        mx=max([len(str(c.value)) for c in list(col)[1:70] if c.value is not None] or [7])
        if ws.title=='Results':
            widths={'A':20,'B':34,'C':12,'D':14,'E':14,'F':16,'G':14,'H':22,'I':24}
            wd=widths.get(letter,16)
        elif ws.title=='QuestionMetrics':
            widths={'A':18,'B':22,'C':13,'D':18,'E':20,'F':12,'G':12,'H':14,'I':12}
            wd=widths.get(letter,16)
        elif ws.title=='ReadMe':wd=36 if letter=='A' else 105
        else:wd=min(58,max(12,mx+2))
        ws.column_dimensions[letter].width=wd
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font=Font(name='Aptos',size=10,color='000000' if c.data_type=='f' else green)
            if ws.title=='ReadMe' and c.column==1:c.font=Font(name='Aptos',size=10,bold=True,color=gray)
            if isinstance(c.value,(float,int)) or c.data_type=='f':c.alignment=Alignment(vertical='center',horizontal='right')
            else:c.alignment=Alignment(vertical='center')
            if isinstance(c.value,float):c.number_format='0.0000'
    if ws.title=='Results':
        for row in ws.iter_rows(min_row=2,max_row=17,min_col=4,max_col=7):
            for cell in row:cell.number_format='0.00%'
        for row in ws.iter_rows(min_row=2,max_row=17,min_col=8,max_col=9):
            for cell in row:cell.number_format='0.00'
    if ws.title=='QuestionMetrics':
        for row in ws.iter_rows(min_row=2,min_col=7,max_col=9):
            for cell in row:
                if cell.column in (7,9):cell.number_format='0.0000'

wb.calculation=CalcProperties(calcMode='auto',fullCalcOnLoad=True,forceFullCalc=True)
bookpath=OUT/'FEMA_Analysis_Closure_Editable.xlsx'
wb.save(bookpath)
print('Workbook',bookpath,bookpath.stat().st_size)
# Verify both data and formulas/structured workbook states.
x=load_workbook(bookpath,read_only=False)
assert x['QuestionMetrics'].max_row==385
assert x['Results'].max_row==17
assert x['Results']['G2'].data_type=='f'
assert x['Results']['H2'].data_type=='f'
assert len(x.sheetnames)==16
print('Validated workbook with sheets:',x.sheetnames)
print('All charts saved:',len(list(FIG.glob('*.svg'))))
