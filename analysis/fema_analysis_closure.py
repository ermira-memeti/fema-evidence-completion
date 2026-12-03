#!/usr/bin/env python3
"""Reproduce final descriptive and statistical FEMA retrieval analyses using FROZEN saved rankings.
No retrieval calls, no changes to source files, ranking data, or reference annotations.
Post-hoc exploratory statistics: no new confirmatory experiments are claimed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASELINE='E0_C0_A0_R0'
ADJ='E0_C0_A1_R0'
FULL='E1_C1_A1_R1'
CONCEPT_ADJ='E0_C1_A1_R0'
MAIN=[BASELINE, FULL, ADJ, CONCEPT_ADJ]
LABELS={BASELINE:'Hybrid-RRF',ADJ:'Adjacency only',FULL:'Full-IKO-V2',CONCEPT_ADJ:'Concept + adjacency (no expansion)', 'E0_C0_A1_R1':'Structure only'}
SEED=42
B=20000


def sha(path:Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def parse_chunk(chunk:str):
    m=re.match(r'^(.+)::p(\d+)::c(\d+)$',str(chunk))
    if not m:
        raise ValueError('Invalid chunk identifier '+str(chunk))
    return m.group(1),int(m.group(2)),int(m.group(3))


def check(condition,message):
    if not condition:
        raise AssertionError(message)


def get_arrays(ranks, gold, qids, cut):
    out={}
    for config, bycfg in ranks.groupby('configuration'):
        z={}
        for q, sub in bycfg.groupby('question_id'):
            ids=sub.sort_values('rank').head(cut)['chunk_id'].tolist()
            req=gold[q]
            obs=set(ids)
            matched=req & obs
            seen_first=[i+1 for i,c in enumerate(ids) if c in req]
            z[q]={
                'required_gold_chunks':len(req),
                'retrieved_gold_chunks':len(matched),
                'hit':int(len(matched)>0),
                'complete_evidence':int(req.issubset(obs)),
                'reciprocal_rank':1.0/min(seen_first) if seen_first else 0.0,
                'ecs':len(matched)/len(req),
            }
        check(set(z)==set(qids), f'{config} did not have all 24 questions')
        out[config]=z
    return out


def make_profile(mapping,qmetadata,corpus):
    lookup=corpus.set_index('chunk_id')
    rows=[]
    for q, sub in mapping.groupby('question_id'):
        ids=sub['chunk_id'].drop_duplicates().tolist()
        loc=[parse_chunk(x) for x in ids]
        docs={d for d,p,c in loc}
        pages=sorted({p for d,p,c in loc})
        pairs=[]
        for i in range(len(loc)):
            for j in range(i+1,len(loc)):
                a,b=loc[i],loc[j]
                pairs.append({'same_page':a[0]==b[0] and a[1]==b[1],
                              'adjacent':a[0]==b[0] and a[1]==b[1] and abs(a[2]-b[2])==1,
                              'distance':abs(a[2]-b[2]) if a[:2]==b[:2] else np.nan})
        allsame=len(pages)==1 and len(docs)==1
        contiguous=(allsame and max([x[2] for x in loc])-min([x[2] for x in loc])+1==len(loc))
        metas=qmetadata.loc[q]
        rows.append({
            'question_id':q,'policy_code':q.split('-')[1],
            'question_text':metas['question_text'],
            'required_evidence_units':len(sub),
            'required_distinct_chunks':len(ids),
            'evidence_size_stratum':'2 chunks' if len(ids)==2 else '3-5 chunks',
            'required_pages':len(pages),
            'required_page_numbers':' | '.join(map(str,pages)),
            'all_required_on_one_page':allsame,
            'locality_stratum':'same-page' if allsame else 'cross-page',
            'required_page_span':max(pages)-min(pages),
            'has_adjacent_gold_pair':any(x['adjacent'] for x in pairs),
            'n_adjacent_gold_pairs':sum(x['adjacent'] for x in pairs),
            'n_crosspage_gold_pairs':sum(not x['same_page'] for x in pairs),
            'all_required_contiguous_on_page':contiguous,
            'source_candidate_relation':metas['primary_relation'],
            'source_candidate_reference_flag':bool(metas['has_explicit_reference']),
            'reference_flag_scope':'original selected candidate pair; not all required passages',
            'source_benchmark_annotation_status':metas['adjudication_status'],
            'gold_chunks_in_index':all(x in lookup.index for x in ids),
            'required_chunk_ids':' | '.join(ids),
        })
    return pd.DataFrame(rows).sort_values('question_id').reset_index(drop=True)


def calc_metrics_at_k(ranks,mapping,cut):
    gold={q:set(sub.chunk_id) for q,sub in mapping.groupby('question_id')}
    qs=sorted(gold)
    values=get_arrays(ranks,gold,qs,cut)
    rows=[]
    for method, qdata in values.items():
        for q in qs:
            rows.append({'configuration':method,'question_id':q,'k':cut,**qdata[q]})
    return pd.DataFrame(rows)


def bootstrap(d,seed):
    rng=np.random.default_rng(seed)
    choices=rng.integers(0,len(d),size=(B,len(d)))
    means=np.asarray(d)[choices].mean(axis=1)
    return np.quantile(means,[0.025,0.975]).tolist()


def holm(pvalues):
    arr=np.asarray(pvalues,dtype=float)
    order=np.argsort(arr,kind='stable')
    result=np.empty(len(arr),dtype=float)
    prev=0.0
    for idx,i in enumerate(order):
        prev=max(prev,min(1.0,(len(arr)-idx)*arr[i]))
        result[i]=prev
    return result


def run(root:Path, out:Path):
    root=root.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    iso=root/'results/mechanism_isolation'
    paths={
      'rankings':iso/'heldout_rankings.csv',
      'heldout_metrics':iso/'heldout_metrics.csv',
      'heldout_summary':iso/'heldout_summary.csv',
      'development_summary':iso/'development_summary.csv',
      'gold_stage6':root/'data/heldout/heldout_evidence_mapping_stage6.csv',
      'gold_scenario_a':root/'results/heldout/heldout_evidence_mapping_sensitivity_additions.csv',
      'gold_scenario_b':root/'results/heldout/heldout_evidence_mapping_sensitivity_scenario_b.csv',
      'questions':root/'data/heldout/heldout_multichunk_gold_final.csv',
      'corpus':root/'data/processed/fema_clause_chunks_with_iko_concepts.csv',
      'quality_report':root/'results/heldout/heldout_annotation_quality_report.csv',
      'development_gold':root/'data/development/fema_gold_chunk_mapping_final.csv',
      'development_questions':root/'data/development/fema_gold_questions.csv',
      'development_metrics':iso/'development_metrics.csv',
      'original_main_summary':root/'results/heldout/heldout_provisional_metrics_summary.csv',
      'original_hybrid_metrics':root/'results/heldout/hybrid_rrf_provisional_question_metrics.csv',
      'original_sparse_metrics':root/'results/heldout/sparse_iko_provisional_question_metrics.csv',
      'original_full_metrics':root/'results/heldout/full_iko_v2_provisional_question_metrics.csv',
      'original_selective_metrics':root/'results/heldout/selective_iko_v2_provisional_question_metrics.csv'
    }
    for label,p in paths.items():check(p.is_file(),f'Missing {label}: {p}')
    ranks=pd.read_csv(paths['rankings'],dtype={'chunk_id':'str','question_id':'str'})
    ranks['rank']=pd.to_numeric(ranks['rank'],errors='raise').astype(int)
    metrics=pd.read_csv(paths['heldout_metrics'],dtype={'question_id':str})
    saved=pd.read_csv(paths['heldout_summary'])
    development=pd.read_csv(paths['development_summary'])
    maps={k:pd.read_csv(paths[k],dtype={'question_id':str,'chunk_id':str}) for k in ['gold_stage6','gold_scenario_a','gold_scenario_b']}
    mapping=maps['gold_stage6']; corpus=pd.read_csv(paths['corpus'],dtype={'chunk_id':str})
    metadata=pd.read_csv(paths['questions'],dtype={'heldout_question_id':str}).set_index('heldout_question_id')
    quality=pd.read_csv(paths['quality_report'],dtype={'question_id':str})
    qs=sorted(mapping.question_id.unique())
    methods=sorted(ranks.configuration.unique())
    check(len(qs)==24,'Expected 24 held-out questions')
    check(len(methods)==16,'Expected 16 configurations')
    check(len(ranks)==24*16*10,'Unexpected number of ranked rows')
    check(ranks.groupby(['configuration','question_id']).size().eq(10).all(),'Wrong ranking lengths')
    check(not ranks.duplicated(['configuration','question_id','rank']).any(),'Duplicate ranks')
    check(not ranks.duplicated(['configuration','question_id','chunk_id']).any(),'Duplicate chunks in ranked results')
    check(ranks.groupby(['configuration','question_id'])['rank'].apply(lambda r:list(sorted(r))==list(range(1,11))).all(),'Missing rank numbers')
    check(not mapping.duplicated(['question_id','chunk_id']).any(),'Within-question duplicate gold chunks would require evidence-unit-weighted scoring')
    check(mapping['required'].eq(True).all(),'Non-required stage6 entries')
    for k,df in maps.items():
        check(set(df.question_id)==set(qs),f'{k} qids do not match')
        check(df['required'].eq(True).all(),f'{k} contains non-required rows')
        check(not df.duplicated(['question_id','chunk_id']).any(),f'{k} has multiple evidence units mapped to a single required chunk; weighted-ECS routine required')
    profile=make_profile(mapping,metadata,corpus)
    check(profile.gold_chunks_in_index.all(),'Some gold chunks absent from the source corpus')
    profile.to_csv(out/'01_question_evidence_profile.csv',index=False)

    # Recalculate all question-level scores at k=1..10 from stored rankings and original mapping.
    curves=pd.concat([calc_metrics_at_k(ranks,mapping,k) for k in range(1,11)],ignore_index=True)
    metriccols=['hit','reciprocal_rank','complete_evidence','ecs']
    all_k=curves.groupby(['configuration','k'],as_index=False)[metriccols].mean()
    all_k['configuration_label']=all_k.configuration.map(LABELS).fillna(all_k.configuration)
    all_k.to_csv(out/'02_topk_all_16_configurations.csv',index=False)
    at5=curves[curves.k==5].copy()
    pivot=at5.pivot(index='question_id',columns='configuration',values=['ecs','complete_evidence','hit','reciprocal_rank'])
    pivot=pivot.sort_index()
    base=at5[at5.configuration==BASELINE].set_index('question_id')
    at5['policy_code']=at5.question_id.str.split('-').str[1]
    at5=at5.merge(profile[['question_id','required_distinct_chunks','evidence_size_stratum','locality_stratum','source_candidate_reference_flag','has_adjacent_gold_pair','source_candidate_relation']],on='question_id',validate='many_to_one')
    at5.to_csv(out/'03_question_config_metrics_at5.csv',index=False)
    summ=at5.groupby('configuration',as_index=False).agg(n=('question_id','nunique'),hit_at5=('hit','mean'),mrr_at5=('reciprocal_rank','mean'),complete_at5=('complete_evidence','mean'),ecs_at5=('ecs','mean'))
    summ['method_label']=summ.configuration.map(LABELS).fillna(summ.configuration)
    summ.to_csv(out/'04_verified_summary_all16.csv',index=False)
    for _,s in summ.iterrows():
        old=saved.set_index('configuration').loc[s.configuration]
        check(np.allclose([s.hit_at5,s.mrr_at5,s.complete_at5,s.ecs_at5],[old.hit_at_5,old.mrr_at_5,old.complete_at_5,old.ecs_at_5],atol=1e-10),f'Experiment 05 metric mismatch {s.configuration}')
    # Compare saved notebook metrics at k1,3,5 independently.
    merged=curves[curves.k.isin([1,3,5,10])].merge(metrics,on=['configuration','question_id','k'],suffixes=('_recalc','_saved'),validate='one_to_one')
    check(len(merged)==len(metrics),'Saved question metrics missing')
    for var in ['hit','complete_evidence','ecs','reciprocal_rank']:
        check(np.allclose(merged[f'{var}_recalc'],merged[f'{var}_saved'],atol=1e-10),f'Saved metric difference for {var}')
    # Stage6 counts per question / policy / locality / evidence size.
    rows=[]
    for attr in ['policy_code','evidence_size_stratum','locality_stratum','has_adjacent_gold_pair','source_candidate_reference_flag','source_candidate_relation']:
        for (group,config),sub in at5.groupby([attr,'configuration'],dropna=False):
            rows.append({'stratum_type':attr,'stratum_value':str(group),'configuration':config,
                         'method_label':LABELS.get(config,config),'questions':len(sub),
                         'complete_at5':sub.complete_evidence.mean(),'ecs_at5':sub.ecs.mean(),
                         'hit_at5':sub.hit.mean(),'mrr_at5':sub.reciprocal_rank.mean()})
    strata=pd.DataFrame(rows).sort_values(['stratum_type','stratum_value','configuration'])
    strata.to_csv(out/'05_stratified_performance.csv',index=False)
    # Pairwise question-level wins / losses for 15 experiments vs baseline and selected comparison.
    comparison_pairs=[(method,BASELINE) for method in methods if method!=BASELINE]+[(ADJ,FULL),(CONCEPT_ADJ,ADJ)]
    comparisons=[]
    for i,(treat,control) in enumerate(comparison_pairs):
        delta=pivot['ecs'][treat].to_numpy()-pivot['ecs'][control].to_numpy()
        cd=(pivot['complete_evidence'][treat].to_numpy()-pivot['complete_evidence'][control].to_numpy())
        pos=int((delta>1e-10).sum());neg=int((delta< -1e-10).sum());ties=len(delta)-pos-neg
        p=float(binomtest(min(pos,neg),pos+neg,0.5).pvalue) if pos+neg else 1.0
        cpos=int((cd>0).sum());cneg=int((cd<0).sum());cties=len(cd)-cpos-cneg
        pcm=float(binomtest(min(cpos,cneg),cpos+cneg,0.5).pvalue) if cpos+cneg else 1.0
        ci=bootstrap(delta,SEED+i)
        cci=bootstrap(cd,SEED+500+i)
        comparisons.append({'treatment':treat,'control':control,'treatment_label':LABELS.get(treat,treat),'control_label':LABELS.get(control,control),
                            'questions':len(delta),'mean_ecs_delta':float(np.mean(delta)),'ecs_ci_2_5':ci[0],'ecs_ci_97_5':ci[1],
                            'ecs_improved':pos,'ecs_declined':neg,'ecs_tied':ties,'ecs_exact_sign_p_unadjusted':p,
                            'mean_complete_delta':float(np.mean(cd)),'complete_ci_2_5':cci[0],'complete_ci_97_5':cci[1],
                            'complete_gained_questions':cpos,'complete_lost_questions':cneg,'complete_tied_questions':cties,'complete_exact_mcnemar_p_unadjusted':pcm})
    stat=pd.DataFrame(comparisons)
    mask=stat.control.eq(BASELINE)
    stat.loc[mask,'holm_adjusted_sign_p_15_baseline_comparisons']=holm(stat.loc[mask,'ecs_exact_sign_p_unadjusted'].to_numpy())
    stat.to_csv(out/'06_paired_tests_with_multiple_comparisons.csv',index=False)
    # Question-level differences and promoted/displaced evidence counts.
    baseline5={q:set(sub.sort_values('rank').head(5).chunk_id) for q,sub in ranks[ranks.configuration==BASELINE].groupby('question_id')}
    gold={q:set(sub.chunk_id) for q,sub in mapping.groupby('question_id')}
    movements=[]
    for (method,q),sub in ranks.groupby(['configuration','question_id']):
        top5=set(sub.nsmallest(5,'rank').chunk_id); b=baseline5[q]; req=gold[q]
        promoted=sorted(top5-b); displaced=sorted(b-top5)
        movements.append({'configuration':method,'question_id':q,'policy_code':q.split('-')[1],
                          'baseline_top5_changed':bool(top5!=b),
                          'promoted_count':len(promoted),'displaced_count':len(displaced),
                          'promoted_required_count':len(set(promoted)&req),
                          'displaced_required_count':len(set(displaced)&req),
                          'net_required_chunks':len(set(promoted)&req)-len(set(displaced)&req),
                          'promoted_chunk_ids':' | '.join(promoted),
                          'displaced_chunk_ids':' | '.join(displaced),
                          'promoted_required_chunks':' | '.join(sorted(set(promoted)&req)),
                          'displaced_required_chunks':' | '.join(sorted(set(displaced)&req))})
    movement=pd.DataFrame(movements)
    movement=movement.merge(profile[['question_id','locality_stratum','required_distinct_chunks']],on='question_id',validate='many_to_one')
    movement.to_csv(out/'07_candidate_promotion_and_displacement.csv',index=False)
    # Sensitivity on all 16 configurations using previously authored scenario A and B reference mappings.
    scenarios=[];scenario_question=[]
    for mapping_name,goldmap in [('Stage6_original',maps['gold_stage6']),('Scenario_A_additions',maps['gold_scenario_a']),('Scenario_B_revision',maps['gold_scenario_b'])]:
        vals=calc_metrics_at_k(ranks,goldmap,5)
        vals['scenario']=mapping_name
        scenario_question.append(vals)
        sc=vals.groupby('configuration',as_index=False).agg(n=('question_id','nunique'),complete_at5=('complete_evidence','mean'),ecs_at5=('ecs','mean'))
        sc['scenario']=mapping_name;sc['evidence_units']=len(goldmap)
        scenarios.append(sc)
    scdetail=pd.concat(scenario_question,ignore_index=True)
    scdetail.to_csv(out/'08_annotation_sensitivity_question_level.csv',index=False)
    scsummary=pd.concat(scenarios,ignore_index=True)
    scsummary['ecs_minus_baseline']=scsummary.apply(lambda row:row['ecs_at5']-scsummary[(scsummary.scenario==row.scenario)&(scsummary.configuration==BASELINE)]['ecs_at5'].iloc[0],axis=1)
    scsummary['method_label']=scsummary.configuration.map(LABELS).fillna(scsummary.configuration)
    scsummary.to_csv(out/'09_annotation_sensitivity_all16.csv',index=False)
    # Duplicate text sensitivity: normalize stored text within each top10 list; refill unique textual content up to k.
    duprows=[];reranked=[]
    for (config,q),sub in ranks.groupby(['configuration','question_id']):
        sr=sub.sort_values('rank'); top5=sr.head(5)
        tx=lambda s:' '.join(str(s).casefold().split())
        seen=set();unique_rows=[]
        for _,row in sr.iterrows():
            norm=tx(row['text'])
            if norm in seen:continue
            seen.add(norm);unique_rows.append(row)
            if len(unique_rows)==5:break
        req=gold[q]
        dedup={r.chunk_id for r in unique_rows}
        orig={x for x in top5.chunk_id}
        duprows.append({'configuration':config,'question_id':q,
                        'repeated_text_top5':int(len({tx(x) for x in top5.text})<len(top5)),
                        'original_complete':int(req.issubset(orig)),
                        'deduplicated_complete':int(req.issubset(dedup)),
                        'original_ecs':len(req&orig)/len(req),
                        'deduplicated_ecs':len(req&dedup)/len(req),
                        'used_top10_refill':int(len(unique_rows)==5),
                        'deduplicated_chunk_ids':' | '.join([r.chunk_id for r in unique_rows])})
    duplicate=pd.DataFrame(duprows)
    duplicate['delta_ecs']=duplicate.deduplicated_ecs-duplicate.original_ecs
    duplicate['delta_complete']=duplicate.deduplicated_complete-duplicate.original_complete
    duplicate.to_csv(out/'10_duplicate_text_sensitivity.csv',index=False)
    # Rank metadata attribution (inspects 'completion_reason' for selected candidates; not independent verification of source links)
    trace=ranks[(ranks['rank']<=5)&ranks['selection_type'].eq('ontology_companion')].copy()
    trace['required_gold']=trace.apply(lambda r:r.chunk_id in gold[r.question_id],axis=1)
    trace['mentions_adjacency']=trace.completion_reason.fillna('').str.contains('adjacent to',case=False,regex=False)
    trace['mentions_reference']=trace.completion_reason.fillna('').str.contains('reference-linked',case=False,regex=False)
    trace['mentions_companion_concept']=trace.completion_reason.fillna('').str.contains('new companion concepts',case=False,regex=False)
    trace['attribution_note']='generated completion_reason metadata; not a definitive causal attribution'
    cols=['configuration','question_id','rank','chunk_id','required_gold','selection_type','completion_score','baseline_rank','sparse_iko_rank','mentions_adjacency','mentions_reference','mentions_companion_concept','matched_companion_concepts','completion_reason','attribution_note']
    trace[cols].to_csv(out/'11_promoted_passage_trace.csv',index=False)
    quality[['question_id','policy_code','evidence_sufficiency','review_priority','annotation_status','reviewer_decision','missing_answer_components','redundant_evidence']].to_csv(out/'12_existing_annotation_review_status.csv',index=False)
    # development vs heldout descriptive (different question distributions; not evidence of cross-policy generalization).
    split=development[['configuration','ecs_at_5','complete_at_5']].rename(columns={'ecs_at_5':'development_ecs','complete_at_5':'development_complete'}).merge(saved[['configuration','ecs_at_5','complete_at_5']].rename(columns={'ecs_at_5':'heldout_ecs','complete_at_5':'heldout_complete'}),on='configuration',validate='one_to_one')
    split['heldout_minus_development_ecs']=split.heldout_ecs-split.development_ecs
    split['heldout_minus_development_complete']=split.heldout_complete-split.development_complete
    split.to_csv(out/'13_development_heldout_contrast.csv',index=False)
    # Original four primary methods: independently recheck reported question-level metrics and stratifications.
    original_labels={
        'original_hybrid_metrics':'Hybrid-RRF',
        'original_sparse_metrics':'Sparse-IKO',
        'original_full_metrics':'Full-IKO-V2',
        'original_selective_metrics':'Selective-IKO-V2',
    }
    frames=[]
    for pathkey,label in original_labels.items():
        original_df=pd.read_csv(paths[pathkey],dtype={'question_id':str})
        check(len(original_df)==24 and set(original_df.question_id)==set(qs),f'Original {label} question set mismatch')
        original_df.insert(0,'method',label)
        original_df=original_df.merge(profile[['question_id','policy_code','evidence_size_stratum','locality_stratum','required_distinct_chunks']],on='question_id',validate='one_to_one')
        frames.append(original_df)
    originalq=pd.concat(frames,ignore_index=True)
    originalq.to_csv(out/'14_original_four_question_metrics.csv',index=False)
    original_summary=originalq.groupby('method',as_index=False).agg(questions=('question_id','nunique'),hit_at5=('hit','mean'),mrr_at5=('reciprocal_rank','mean'),complete_at5=('complete_evidence','mean'),ecs_at5=('ecs','mean'))
    historical=pd.read_csv(paths['original_main_summary'])
    for _,item in original_summary.iterrows():
        h=historical[historical['Method']=={'Hybrid-RRF':'hybrid_rrf','Sparse-IKO':'sparse_iko','Full-IKO-V2':'full_iko_v2','Selective-IKO-V2':'selective_iko_v2'}[item.method]].iloc[0]
        check(np.allclose([item.hit_at5,item.mrr_at5,item.complete_at5,item.ecs_at5],[h.Hit,h.MRR,h.CompleteEvidence,h.ECS],atol=1e-10),f'Original summary mismatch {item.method}')
        equivalent={ 'Hybrid-RRF':BASELINE, 'Full-IKO-V2':FULL }.get(item.method)
        if equivalent:
            s=summ[summ.configuration==equivalent].iloc[0]
            check(np.allclose([item.hit_at5,item.mrr_at5,item.complete_at5,item.ecs_at5],[s.hit_at5,s.mrr_at5,s.complete_at5,s.ecs_at5],atol=1e-10),f'Original vs experiment 05 summary mismatch for {item.method}')
    original_summary.to_csv(out/'15_original_four_verified_summary.csv',index=False)
    origstrata=[]
    for field in ['policy_code','evidence_size_stratum','locality_stratum']:
        for (group,m),sub in originalq.groupby([field,'method']):
            origstrata.append({'stratum_type':field,'stratum_value':str(group),'method':m,'questions':len(sub),
                               'complete_at5':sub.complete_evidence.mean(),'ecs_at5':sub.ecs.mean(),'hit_at5':sub.hit.mean()})
    pd.DataFrame(origstrata).to_csv(out/'16_original_four_stratified.csv',index=False)
    original_comp=[]
    owide=originalq.pivot(index='question_id',columns='method',values='ecs').sort_index()
    for i,m in enumerate(['Sparse-IKO','Full-IKO-V2','Selective-IKO-V2']):
        d=owide[m].to_numpy()-owide['Hybrid-RRF'].to_numpy()
        npos=int((d>1e-10).sum());nneg=int((d<-1e-10).sum()); ci=bootstrap(d,SEED+1000+i)
        original_comp.append({'treatment':m,'control':'Hybrid-RRF','questions':24,'mean_ecs_delta':float(d.mean()),
                              'improved':npos,'declined':nneg,'ties':24-npos-nneg,
                              'exact_sign_p':float(binomtest(min(npos,nneg),npos+nneg,0.5).pvalue) if npos+nneg else 1,
                              'bootstrap_ci_2_5':ci[0],'bootstrap_ci_97_5':ci[1]})
    pd.DataFrame(original_comp).to_csv(out/'17_original_four_paired_checks.csv',index=False)
    # Study-design check: development and held-out question sets have different evidence complexity.
    dev_mapping=pd.read_csv(paths['development_gold'],dtype={'question_id':str,'gold_chunk_id':str})
    dev_questions=pd.read_csv(paths['development_questions'],dtype={'question_id':str}).set_index('question_id')
    dev_metrics=pd.read_csv(paths['development_metrics'],dtype={'question_id':str})
    devprof=[]
    for q,g in dev_mapping.groupby('question_id'):
        unique=list(g.gold_chunk_id.drop_duplicates())
        loc=[parse_chunk(x) for x in unique]
        pages={x[:2] for x in loc}
        devprof.append({'question_id':q,'policy_code':q.split('-')[1],
                        'question_text':dev_questions.loc[q,'question'],
                        'required_evidence_units':len(g),
                        'required_distinct_chunks':len(unique),
                        'locality_stratum':'same-page' if len(pages)==1 else 'cross-page',
                        'evidence_complexity':'single-chunk' if len(unique)==1 else 'multi-chunk',
                        'has_adjacent_gold_pair':any(loc[i][:2]==loc[j][:2] and abs(loc[i][2]-loc[j][2])==1 for i in range(len(loc)) for j in range(i+1,len(loc))),
                        'not_equal_units_and_distinct_chunks':len(g)!=len(unique)})
    devprof=pd.DataFrame(devprof).sort_values('question_id')
    check(len(devprof)==24,'Development questions should total 24')
    devprof.to_csv(out/'18_development_evidence_profile.csv',index=False)
    dev_metrics5=dev_metrics[dev_metrics.k==5].merge(devprof[['question_id','evidence_complexity','required_distinct_chunks','locality_stratum']],on='question_id',validate='many_to_one')
    check(dev_metrics5.groupby('configuration').size().eq(24).all(),'Development k5 not complete')
    dstr=dev_metrics5.groupby(['configuration','evidence_complexity'],as_index=False).agg(n=('question_id','size'),complete_at5=('complete_evidence','mean'),ecs_at5=('ecs','mean'))
    dstr.to_csv(out/'19_development_single_multi_performance.csv',index=False)
    splits=pd.DataFrame([
        {'split':'development','questions':24,'single_passage_questions':int((devprof.required_distinct_chunks==1).sum()),
         'multi_passage_questions':int((devprof.required_distinct_chunks>=2).sum()),
         'same_page_required_sets':int((devprof.locality_stratum=='same-page').sum()),
         'cross_page_required_sets':int((devprof.locality_stratum=='cross-page').sum()),
         'annotated_evidence_rows':len(dev_mapping),'distinct_gold_chunks_by_question':int(devprof.required_distinct_chunks.sum())},
        {'split':'heldout','questions':24,'single_passage_questions':int((profile.required_distinct_chunks==1).sum()),
         'multi_passage_questions':int((profile.required_distinct_chunks>=2).sum()),
         'same_page_required_sets':int((profile.locality_stratum=='same-page').sum()),
         'cross_page_required_sets':int((profile.locality_stratum=='cross-page').sum()),
         'annotated_evidence_rows':len(mapping),'distinct_gold_chunks_by_question':int(profile.required_distinct_chunks.sum())}])
    splits.to_csv(out/'20_development_vs_heldout_benchmark_composition.csv',index=False)
    # Integrity and provenance manifest
    validations={
       'n_questions':len(qs),
       'n_configs':len(methods),
       'ranking_rows':len(ranks),
       'gold_stage6_rows':len(mapping),
       'gold_scenario_a_rows':len(maps['gold_scenario_a']),
       'gold_scenario_b_rows':len(maps['gold_scenario_b']),
       'source_chunk_count':len(corpus),
       'gold_chunks_all_in_corpus':bool(profile.gold_chunks_in_index.all()),
       'same_page_questions':int(profile.all_required_on_one_page.sum()),
       'cross_page_questions':int((~profile.all_required_on_one_page).sum()),
       'development_single_chunk_questions':int((devprof.required_distinct_chunks==1).sum()),
       'heldout_single_chunk_questions':int((profile.required_distinct_chunks==1).sum()),
       'all_16_saved_summaries_reproduced':True,
       'original_four_method_summary_reproduced':True,
       'all_16_saved_k1_k3_k5_k10_metrics_reproduced':True,
       'files_sha256':{key:sha(value) for key,value in paths.items()},
       'statistical_scope':'post-hoc, exploratory, multiple comparisons; no causal inference',
       'review_scope':'author reports external expert confirmation; formal protocol and written adjudication record not provided',
       'frozen_configuration_status':'reconstructed, original frozen-config hash remains unavailable',
       'source_mappings_status':'provisional in supplied project files; original scenarios preserved',
       'created_utc':datetime.now(timezone.utc).isoformat(),
    }
    (out/'analysis_manifest.json').write_text(json.dumps(validations,indent=2,ensure_ascii=False),encoding='utf-8')

    # Print easily reviewable scientific facts
    print('QUESTION EVIDENCE PROFILE:')
    print('n=24; size:',profile.required_distinct_chunks.value_counts().sort_index().to_dict())
    print('locality:',profile.locality_stratum.value_counts().to_dict())
    print('adjacent gold pair:',int(profile.has_adjacent_gold_pair.sum()))
    print('BEST & BENCHMARK:')
    print(summ[summ.configuration.isin(MAIN)][['method_label','complete_at5','ecs_at5']].to_string(index=False))
    print('PAIRED:')
    print(stat[((stat.treatment==ADJ)&(stat.control==BASELINE))|((stat.treatment==FULL)&(stat.control==BASELINE))|((stat.treatment==ADJ)&(stat.control==FULL))].to_string(index=False))
    print('STRATA (three main configurations):')
    print(strata[strata.configuration.isin([BASELINE,ADJ,FULL]) & strata.stratum_type.isin(['locality_stratum','evidence_size_stratum'])][['stratum_type','stratum_value','method_label','questions','complete_at5','ecs_at5']].to_string(index=False))
    print('Annotation scenario:')
    print(scsummary[scsummary.configuration.isin([BASELINE,ADJ,FULL])][['scenario','method_label','complete_at5','ecs_at5','ecs_minus_baseline']].to_string(index=False))
    print('Duplicate sensitivity:')
    print(duplicate.groupby('configuration')[['repeated_text_top5','delta_ecs','delta_complete']].agg({'repeated_text_top5':'sum','delta_ecs':'mean','delta_complete':'mean'}).loc[[BASELINE,ADJ,FULL]])
    print('BENCHMARK SHIFT:')
    print(splits.to_string(index=False))
    print('DEV SINGLE/MULTI MAIN:')
    print(dstr[dstr.configuration.isin([BASELINE,ADJ,FULL])].to_string(index=False))
    print('ORIGINAL FOUR:')
    print(original_summary.to_string(index=False))
    print('Outputs:',out)
    return dict(profile=profile,stat=stat,summ=summ,strata=strata,curve=all_k,scenarios=scsummary,split=split,move=movement,dup=duplicate,trace=trace,manifest=validations)


def main(root=None,output=None):
    if root is None:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
        parser.add_argument('--output',type=Path)
        args=parser.parse_args()
        root=args.project_root
        output=args.output
    root=Path(root)
    output=Path(output) if output is not None else root/'results/analysis_closure'
    return run(root,output)

if __name__=='__main__':main()
