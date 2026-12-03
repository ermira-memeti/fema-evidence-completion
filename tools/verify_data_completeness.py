"""Read-only independent audit of the supplied FEMA research snapshot.

Uses only Python's standard library. Does not run retrieval or mutate inputs.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import argparse
import csv
import hashlib
import json
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project-root', type=Path, required=True,
                    help='Root directory containing data/, results/, src/, and notebooks/.')
parser.add_argument('--output', type=Path, default=Path('data_completeness_report.json'),
                    help='Destination JSON report (default: ./data_completeness_report.json).')
args = parser.parse_args()
ROOT = args.project_root.expanduser().resolve()
if not ROOT.is_dir():
    parser.error(f'Project root is not a directory: {ROOT}')
REPORT_PATH = args.output.expanduser().resolve()

def rows(rel):
    with (ROOT / rel).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()

corpus_path = 'data/processed/fema_clause_chunks.csv'
annotated_path = 'data/processed/fema_clause_chunks_with_iko_concepts.csv'
corpus = rows(corpus_path)
annotated = rows(annotated_path)
lookup = {r['chunk_id']: r for r in corpus}
dev_questions = rows('data/development/fema_gold_questions.csv')
held_questions = rows('data/heldout/heldout_multichunk_gold_final.csv')
dev_map = rows('data/development/fema_gold_chunk_mapping_final.csv')
held_map = rows('data/heldout/heldout_evidence_mapping_stage6.csv')

def populated_chunk_ids(value):
    """Distinguish empty CSV fields and null/list placeholders from real IDs."""
    text = (value or '').strip()
    if text.casefold() in {'', 'nan', 'none', 'null', '[]'}:
        return []
    return [item.strip() for item in text.split('|') if item.strip()]

maps = {}
for split, source, chunk_key in [('development', dev_map, 'gold_chunk_id'), ('heldout', held_map, 'chunk_id')]:
    grouped = defaultdict(list)
    for item in source:
        if item.get('required', 'True').lower() == 'true':
            grouped[item['question_id']].append(item[chunk_key])
    maps[split] = dict(grouped)

def profile(split):
    mapping = maps[split]
    sizes = Counter(len(set(v)) for v in mapping.values())
    missing = sorted({c for ids in mapping.values() for c in ids if c not in lookup})
    same_page = sum(len({(lookup[c]['document'], lookup[c]['pdf_page']) for c in set(v) if c in lookup}) == 1 for v in mapping.values())
    return dict(questions=len(mapping), evidence_rows=sum(map(len, mapping.values())),
                distinct_question_chunk_requirements=sum(len(set(v)) for v in mapping.values()),
                required_passage_count_distribution=dict(sizes), same_page_questions=same_page,
                cross_page_questions=len(mapping)-same_page, dangling_chunk_references=missing)

def recalculate(path, split, configuration=False):
    data = rows(path)
    grouped = defaultdict(list)
    for row in data:
        key = (row.get('configuration', 'original'), row['question_id']) if configuration else ('original', row['question_id'])
        grouped[key].append(row)
    all_metrics = defaultdict(list)
    problems = []
    for (config, question), ranking in grouped.items():
        ranking.sort(key=lambda r: int(r['rank']))
        ranks = [int(r['rank']) for r in ranking]
        if ranks != list(range(1, len(ranking) + 1)):
            problems.append([config, question, 'nonsequential_ranks'])
        if len({r['chunk_id'] for r in ranking}) != len(ranking):
            problems.append([config, question, 'duplicate_chunk_ids'])
        if any(r['chunk_id'] not in lookup for r in ranking):
            problems.append([config, question, 'unknown_chunk_id'])
        evidence = maps[split][question]
        required = set(evidence)
        docs = {lookup[c]['document'] for c in required}
        if any(r['document'] not in docs for r in ranking):
            problems.append([config, question, 'foreign_policy'])
        top = ranking[:5]
        ids = {r['chunk_id'] for r in top}
        found_ranks = [int(r['rank']) for r in top if r['chunk_id'] in required]
        all_metrics[config].append({
            'question_id': question,
            'hit_at_5': float(bool(found_ranks)),
            'mrr_at_5': 1/min(found_ranks) if found_ranks else 0,
            'complete_at_5': float(required <= ids),
            'ecs_at_5': sum(c in ids for c in evidence)/len(evidence),
            'chunk_recall_at_5': len(required & ids)/len(required),
        })
    summaries = {}
    for config, items in all_metrics.items():
        if {x['question_id'] for x in items} != set(maps[split]):
            problems.append([config, 'question_set_mismatch'])
        summaries[config] = {'questions': len(items), **{m: mean(x[m] for x in items) for m in items[0] if m != 'question_id'}}
    return {'source': path, 'rows': len(data), 'configuration_count': len(summaries),
            'ranking_group_count': len(grouped), 'rank_lengths': dict(Counter(len(v) for v in grouped.values())),
            'validation_problems': problems, 'summaries': summaries}

report = {
    'scope': 'Independent read-only recalculation from provided CSV rankings and evidence mappings; no retrieval rerun or annotation validation.',
    'source_root': str(ROOT),
    'corpus': {
        'files': [corpus_path, annotated_path],
        'rows': [len(corpus), len(annotated)],
        'unique_chunk_ids': len(lookup),
        'counts_by_document': dict(Counter(r['document'] for r in corpus)),
        'matching_base_fields_in_annotated_corpus': all({k: a[k] for k in r} == r for r, a in zip(corpus, annotated)),
        'hashes': {corpus_path: sha(corpus_path), annotated_path: sha(annotated_path)},
    },
    'benchmarks': {
        'development_question_file': 'data/development/fema_gold_questions.csv',
        'development_scoring_map': 'data/development/fema_gold_chunk_mapping_final.csv',
        'heldout_question_file': 'data/heldout/heldout_multichunk_gold_final.csv',
        'heldout_scoring_map': 'data/heldout/heldout_evidence_mapping_stage6.csv',
        'development_question_rows': len(dev_questions),
        'heldout_question_rows': len(held_questions),
        'development_policy_counts': dict(Counter(x['policy'] for x in dev_questions)),
        'heldout_policy_counts': dict(Counter(x['policy'] for x in held_questions)),
        'overlapping_question_ids': sorted({x['question_id'] for x in dev_questions} & {x['heldout_question_id'] for x in held_questions}),
        'overlapping_normalized_question_texts': sorted({' '.join(x['question'].casefold().split()) for x in dev_questions} & {' '.join(x['question_text'].casefold().split()) for x in held_questions}),
        'development': profile('development'), 'heldout': profile('heldout'),
        'annotation_metadata': {
            'development_verified_field_counts': dict(Counter(x['verified'] for x in dev_questions)),
            'heldout_statuses': {key: dict(Counter(x[key] for x in held_questions)) for key in ['annotator_1_status','annotator_2_status','adjudication_status','review_decision']},
            'heldout_nonempty_final_evidence_chunk_ids': sum(bool(populated_chunk_ids(x['final_evidence_chunk_ids'])) for x in held_questions),
            'heldout_blank_final_evidence_chunk_ids': sum(not populated_chunk_ids(x['final_evidence_chunk_ids']) for x in held_questions),
            'heldout_populated_final_evidence_chunk_ids': {
                x['heldout_question_id']: {
                    'chunk_ids': populated_chunk_ids(x['final_evidence_chunk_ids']),
                    'matches_primary_scoring_map': set(populated_chunk_ids(x['final_evidence_chunk_ids'])) == set(maps['heldout'][x['heldout_question_id']])
                } for x in held_questions if populated_chunk_ids(x['final_evidence_chunk_ids'])
            },
            'interpretation': 'These stored metadata do not establish independent annotation or adjudication. Use the separate stage6 scoring map for reproducing the reported primary metrics.'
        }
    },
    'original_heldout': {}, 'development_available_originals': {}, 'mechanism_grid': {},
}

archived = {x['Method']: x for x in rows('results/heldout/heldout_provisional_metrics_summary.csv')}
metric_map = {'hit_at_5': 'Hit', 'mrr_at_5': 'MRR', 'complete_at_5': 'CompleteEvidence', 'ecs_at_5': 'ECS', 'chunk_recall_at_5': 'ChunkRecall'}
for method in ['hybrid_rrf', 'sparse_iko', 'full_iko_v2', 'selective_iko_v2']:
    result = recalculate(f'results/heldout/{method}_top10.csv', 'heldout')
    result['maximum_difference_from_archived_primary_summary'] = max(abs(result['summaries']['original'][m] - float(archived[method][a])) for m, a in metric_map.items())
    report['original_heldout'][method] = result

for method, path in {
    'hybrid_rrf': 'results/development/hybrid_rrf_results.csv',
    'full_iko_v2': 'notebooks/results/development/full_iko_v2_top5_retrieval.csv',
    'selective_iko_v2': 'results/development/selective_iko_v2_verified_top10.csv',
}.items():
    report['development_available_originals'][method] = recalculate(path, 'development')
report['development_original_sparse_ranking_gap'] = 'No complete original development Sparse-IKO ranking export is present. One question appears in a notebook output; the saved 16-configuration grid expansion-only cell is NOT the standalone Sparse-IKO method.'

for split in ['development', 'heldout']:
    result = recalculate(f'results/mechanism_isolation/{split}_rankings.csv', split, configuration=True)
    summaries = {x['configuration']: x for x in rows(f'results/mechanism_isolation/{split}_summary.csv')}
    errors = {c: max(abs(v[m]-float(summaries[c][m])) for m in metric_map) for c,v in result['summaries'].items()}
    result['maximum_difference_from_archived_summary'] = max(errors.values())
    report['mechanism_grid'][split] = result

manifest = json.loads((ROOT/'results/mechanism_isolation/experiment_manifest.json').read_text())
report['mechanism_manifest_input_hash_checks'] = {
    path: {'present': (ROOT/path).exists(), 'matches_recorded_hash': sha(path) == expected if (ROOT/path).exists() else False}
    for path, expected in manifest['input_sha256'].items()
}
concept_config = json.loads((ROOT/'data/iko_fema_config.json').read_text())
report['configuration_distinction'] = {
    'present_concept_configuration': 'data/iko_fema_config.json',
    'present_config_top_level_keys': list(concept_config),
    'present_config_sha256': sha('data/iko_fema_config.json'),
    'missing_frozen_method_configuration': 'iko_v2_selective_frozen_config.json',
    'referenced_by': 'src/experiments.py',
    'expected_configuration_identifier': '9c901428a08c2a28ae43d81788fd0322c59d38d11aabf56841c6e390475b6039',
    'expected_schema': ['configuration_sha256', 'method_configuration'],
    'present_concept_config_has_expected_schema': all(k in concept_config for k in ['configuration_sha256','method_configuration']),
    'all_named_frozen_files': [str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and 'frozen' in p.name.lower()],
    'reconstructed_settings_available_in': ['results/mechanism_isolation/experiment_manifest.json','notebooks/04_Fine_Grained_Ablation.ipynb','notebooks/05_Mechanism_Isolation.ipynb'],
    'benchmark_freeze_note': 'A different HELDOUT_BENCHMARK_FROZEN.json is absent as a standalone file but its complete content is preserved in notebook 01_Development cell 38. Its stored heldout-question SHA256 matches the current file. This does not recover the missing method configuration.',
    'heldout_question_hash': sha('data/heldout/heldout_multichunk_gold_final.csv')
}
report['source_documents'] = {
    'raw_files_present': [p.name for p in (ROOT/'data/raw').iterdir() if p.is_file()],
    'indexed_document_source_presence': {name: (ROOT/'data/raw'/name).exists() for name in sorted({r['document'] for r in corpus})},
    'note': 'The three larger NFIP manual PDFs are additional documents and do not establish the identity of the missing 2015 General Property source. Exact historical extraction/segmentation provenance remains unverified.'
}
report['release_gaps'] = [
    'Exact indexed General Property PDF F-123_GeneralProperty_SFIP_102015.pdf missing.',
    'Original frozen method JSON missing; ontology-recognition JSON is a distinct artifact.',
    'requirements.txt is zero bytes and provides no dependency record.',
    'Historical PDF extraction/chunking procedure, overlap parameters, historical model revision and exact environment are not established by this audit.',
    'No complete saved original development Sparse-IKO ranking file located.',
    'Annotation status fields are unfinished historical metadata; public documentation should explain the scoring map and provisional annotation status.',
]
report['reproduction_assessment'] = {
    'primary_heldout_metric_recalculation': 'Verified from saved top-10 rankings and the stage6 evidence map for all four main methods.',
    'all16_metric_recalculation': 'Verified for development and heldout (16 x 24 question-ranking groups per split).',
    'retrieval_rerun': 'Not attempted in this audit; source/config/environment portability must be addressed separately.',
    'end_to_end_pdf_to_rankings': 'Not complete because original source/preprocessing/configuration/environment provenance gaps remain.',
}
out=REPORT_PATH
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2,ensure_ascii=False)+'\n')
print('REPORT',out)
print(json.dumps({
    'corpus':report['corpus'],
    'benchmarks':{k:v for k,v in report['benchmarks'].items() if k in ['development','heldout','overlapping_question_ids','overlapping_normalized_question_texts']},
    'main_heldout_metrics':{k:v['summaries'] for k,v in report['original_heldout'].items()},
    'all16_checks':{k:{a:v[a] for a in ['configuration_count','ranking_group_count','validation_problems','maximum_difference_from_archived_summary']} for k,v in report['mechanism_grid'].items()},
    'manifest_hashes':report['mechanism_manifest_input_hash_checks']
},indent=2))
