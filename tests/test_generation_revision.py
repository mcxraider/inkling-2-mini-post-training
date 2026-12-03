from collections import Counter
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import yaml

from singlish.data.authentic import apply_source_jobs, group_split, load_authentic
from singlish.data.generate import load_json, run_generation, task_answer
from singlish.data.grid import VOCABULARY, build_jobs, feature_inventory
from singlish.data.kimi import FatalRequest
from singlish.data.prompt_builder import PromptBuilder
from singlish.utils.run import PROJECT_ROOT

COVERAGE = yaml.safe_load((PROJECT_ROOT / 'configs/data/sft_coverage.yaml').read_text())
BUILDER = PromptBuilder(PROJECT_ROOT / 'prompts/distill', (PROJECT_ROOT / 'prompts/style_guide.md').read_text(), 42)


def completion(content, reasoning='actual task reasoning', finish='stop'):
    return json.dumps({'choices': [{'finish_reason': finish, 'message': {
        'content': content, 'reasoning_content': reasoning,
    }}], 'usage': {'total_tokens': 10}})


def test_dimensions_and_taxonomy_are_conditional_and_preserve_lexicon():
    jobs = build_jobs(COVERAGE, 'main', 42)
    sg = [j for j in jobs if j['mix'] == 'singlish']
    assert len(COVERAGE['features']) == 9
    assert all('style' not in j and 'relationship' not in j for j in jobs)
    assert all(len(j['features']) == 1 for j in sg)
    assert all(j['speaker_relationship'] is None for j in sg if j['task'] != 'conversation' and j['subtype'] != 'scene_to_singlish')
    applicable = [j for j in sg if j['speech_act'] is not None]
    assert sum(j['tone'] is not None for j in sg) == round(len(applicable) * .30)
    assert sum(j.get('persona') is not None for j in sg) == round(2500 * .30)
    assert all(j['turns'] == 1 for j in jobs)
    inventory = feature_inventory(COVERAGE)
    assert {f['minimum'] for f in inventory if f['subgroup'] == 'less_common_particle'} == {75}
    assert not {'NS', 'HDB', 'MRT', 'BTO', 'CPF', 'MC', 'OT', 'NATO', 'MIA'} & {f['item'] for f in inventory}
    assert {'chope', 'makan', 'thambi', 'sian', 'shag', 'kopi-o kosong'} <= VOCABULARY.keys()
    assert sum(f['item'] == 'alamak' for f in inventory if f['group'] == 'local_vocabulary') == 1
    for job in sg[:200]:
        system, user, _ = BUILDER.build(job | {'id': 'x'})
        assert 'None' not in system and 'None' not in user


def test_authentic_sources_require_rights_and_pre_api_screening(tmp_path):
    path = tmp_path / 'authentic.jsonl'
    row = {'source_id': 'local-1', 'source_group_id': 'chat-1', 'text': 'Tomorrow then say lah.',
           'rights_status': 'approved', 'license_or_consent': 'own contribution', 'redaction_reviewed': True}
    path.write_text(json.dumps(row) + '\n')
    jobs = build_jobs(COVERAGE, 'pilot', 42)
    with pytest.raises(ValueError, match='benchmark screening'):
        apply_source_jobs(jobs, {'authentic_inputs': str(path)})
    seen = []
    prepared = apply_source_jobs(jobs, {'authentic_inputs': str(path)}, lambda text: seen.append(text) or True)
    assert len(prepared) == len(jobs) == 2217
    grounded = [job for job in prepared if job.get('source') == 'authentic_grounded']
    assert len(grounded) == 1 and grounded[0]['features'] == []
    assert grounded[0]['source_group_id'] == 'chat-1'
    assert grounded[0]['split_group_hint'] == group_split('chat-1')
    assert seen == [row['text']]
    _, user, chosen = BUILDER.build(grounded[0])
    assert row['text'] in user and chosen['user_field'] == 'user_with_source'
    row['rights_status'] = 'unknown'
    path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='approved rights'):
        load_authentic(path)


def test_task_reasoning_requires_real_complete_answer():
    assert task_answer(completion('Can.'))['reasoning_content'] == 'actual task reasoning'
    with pytest.raises(ValueError, match='Missing task-answering reasoning'):
        task_answer(completion('Can.', reasoning=''))
    with pytest.raises(ValueError, match='incomplete'):
        task_answer(completion('Can.', finish='length'))


def test_resume_after_failure_recalls_only_unfinished_jobs(tmp_path):
    jobs = build_jobs(COVERAGE, 'spike', 42)[:2]

    class Client:
        model = 'kimi-test'
        endpoint = 'https://example.invalid'
        reasoning_effort = 'medium'
        retries = rate_limits = 0

        def __init__(self, fail=False):
            self.attempts = 0
            self.stop = Event()
            self.fail = fail

        def complete(self, system, user):
            self.attempts += 1
            if self.fail and self.attempts == 2:
                raise FatalRequest('fixture interruption')
            return completion('Can, I help you write it.')

    config = {'output_root': str(tmp_path), 'seed': 42, 'workers': 1, 'max_tokens': 4000}
    args = SimpleNamespace(run_id='resume-task')
    with pytest.raises(ValueError, match='fixture interruption'):
        run_generation(args, config, COVERAGE, 'spike', jobs, Client(fail=True), BUILDER)
    second = Client()
    assert run_generation(args, config, COVERAGE, 'spike', jobs, second, BUILDER) == 0
    assert second.attempts == 1
    output = tmp_path / 'resume-task/kimi'
    records = [json.loads(line) for line in (output / 'candidates.jsonl').read_text().splitlines()]
    assert len(records) == 2
    for record in records:
        assert [m['role'] for m in record['messages']] == ['system', 'user', 'assistant']
        assert record['messages'][-1]['reasoning_content'] == 'actual task reasoning'
    report = load_json(output / 'report.json')
    assert report['completed_provider_calls'] == {'distillation': 2}
    assert report['planned_calls'] == {'distillation': 2}
    assert report['usage']['distillation']['total_tokens'] == 20


def test_wikipedia_jobs_preserve_source_attribution_and_count(tmp_path):
    jobs = [j for j in build_jobs(COVERAGE, 'spike', 42) if j['mix'] == 'neighbour' and j['language'] == 'Malay' and j['task'] == 'translate']
    path = tmp_path / 'wiki.jsonl'
    rows = [{'id': f'w{i}', 'prompt': f'The reference sentence number {i}.', 'article_id': str(i), 'article_url': f'https://en.wikipedia.org/wiki/{i}'} for i in range(len(jobs))]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    prepared = apply_source_jobs(jobs, {'wikipedia_inputs': str(path)}, lambda text: True)
    assert len(prepared) == len(jobs)
    for job, row in zip(prepared, rows):
        assert job['input_source'] == 'public_dataset'
        assert job['provenance']['article_url'] == row['article_url']
        assert job['verification']['reference_answer'] == row['prompt']


def test_targeted_refill_is_bounded_and_context_compatible():
    from singlish.data.refill import plan_kimi_refill
    request = {'round': 1, 'max_candidates': 8, 'quota_deficits': {'singlish/comprehension/particle_function': 3},
               'feature_deficits': {'discourse_particles:lah': 3, 'local_vocabulary:chao keng': 2}}
    jobs = plan_kimi_refill(COVERAGE, request)
    assert jobs == plan_kimi_refill(COVERAGE, request)
    assert len(jobs) <= 8
    particle = [job for job in jobs if job['subtype'] == 'particle_function']
    assert len(particle) >= 3
    assert all(job['features'][0]['subgroup'] in {'common_particle', 'less_common_particle'} for job in particle)
    for job in jobs:
        feature = job['features'][0]
        if feature['item'] in VOCABULARY and VOCABULARY[feature['item']]['contexts']:
            assert job['domain'] in VOCABULARY[feature['item']]['contexts']
    assert len({job['id'] for job in jobs}) == len(jobs)
    assert not plan_kimi_refill(COVERAGE, dict(request, max_candidates=0))


def test_refill_adapter_counts_attempted_jobs_even_when_no_candidates_exported(tmp_path, monkeypatch):
    from singlish.data import refill
    import shutil
    (tmp_path / 'configs/data').mkdir(parents=True)
    shutil.copytree(PROJECT_ROOT / 'prompts/distill', tmp_path / 'prompts/distill')
    config = {'output_root': 'data/generated', 'seed': 42, 'coverage': 'configs/data/sft_coverage.yaml',
              'prompt_pools': 'prompts/distill', 'style_guide': 'prompts/style_guide.md'}
    (tmp_path / 'configs/data/gen_sft.yaml').write_text(yaml.safe_dump(config))
    (tmp_path / 'configs/data/sft_coverage.yaml').write_text(yaml.safe_dump(COVERAGE))
    (tmp_path / 'prompts/style_guide.md').write_text('style')
    monkeypatch.setattr(refill, 'KimiClient', lambda config: SimpleNamespace(close=lambda: None))
    def run(args, config, coverage, mode, jobs, client, builder):
        path = Path(config['output_root']) / args.run_id / 'kimi'
        path.mkdir(parents=True)
        (path / 'candidates.jsonl').write_text('')
    monkeypatch.setattr(refill, 'run_generation', run)
    generator = refill.RefillGenerator({}, tmp_path, 'fixture')
    assert generator({'round': 1, 'max_candidates': 5, 'quota_deficits': {'formal_en/formal_to_formal': 2}, 'feature_deficits': {}}) == []
    assert generator.last_report['planned'] == 3
    assert generator.last_report['exported'] == 0
