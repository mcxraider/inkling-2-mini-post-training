import copy
import json
from types import SimpleNamespace as NS

import pytest

from singlish.eval import multilingual_bench as mb
from singlish.eval import batch_judge as bj
from singlish.eval import sync_judge as sj
from test_multilingual_bench import env, jenv, args, grade, judge_response, FakeResponses, FakeStatusError, no_sleep


@pytest.fixture
def normal_env(jenv):
    cfg = copy.deepcopy(jenv.cfg)
    cfg['judge'].update(reasoning_effort='low', max_output_tokens=8192,
                        prompt_cache_key='normal-low', budget_usd=80)
    return NS(cfg=cfg, tmp=jenv.tmp, run=jenv.tmp/'out/j',
              directory=jenv.tmp/'out/j/judge/normal-low')


def normal(m, *extra, client=None):
    client = client or FakeResponses()
    result = mb.run_judge(args('judge', '--run-id', 'j', *extra), m.cfg,
                          client=client, sleep=no_sleep)
    return client, result


def test_timeout_is_held_until_explicit_retry(normal_env):
    m=normal_env
    flaky=FakeResponses(lambda request,n: TimeoutError() if n==1 else judge_response(json.dumps(grade())))
    normal(m,client=flaky)
    assert len(flaky.calls)==20
    rows=list(mb.latest_judgments(m.directory/'judgments.jsonl').values())
    assert sum(r['status']=='unknown_outcome' for r in rows)==1
    assert normal(m)[0].calls==[]
    retry,result=normal(m,'--retry-failed')
    assert len(retry.calls)==1
    totals=sj.combined_accounting(m.run,m.directory,json.loads((m.directory/'manifest.json').read_text()))
    assert totals['unknown_billing_attempts']==1 and totals['reserved_usd']>0


def test_crash_with_inflight_request_does_not_blindly_resend(normal_env):
    m=normal_env
    def crash(request,n):
        raise SystemExit('interrupted')
    with pytest.raises(SystemExit):
        normal(m,client=FakeResponses(crash))
    assert len(json.loads((m.directory/'inflight.json').read_text()))==1
    client,result=normal(m)
    assert len(client.calls)==19
    assert not json.loads((m.directory/'inflight.json').read_text())
    assert normal(m,'--retry-failed')[0].calls and normal(m)[0].calls==[]


def test_crash_after_durable_result_recovers_without_resending(normal_env,monkeypatch):
    m=normal_env
    original=mb.JsonlWriter.write
    def crash(self,row):
        if row.get('attempt_id'):
            raise SystemExit('after result')
        return original(self,row)
    monkeypatch.setattr(mb.JsonlWriter,'write',crash)
    with pytest.raises(SystemExit):
        normal(m)
    assert len(sj.normal_attempts(m.directory))==1
    monkeypatch.setattr(mb.JsonlWriter,'write',original)
    client,result=normal(m)
    assert len(client.calls)==19 and len(mb.latest_judgments(m.directory/'judgments.jsonl'))==20


def test_retries_have_individual_costs_and_budget_reservations(normal_env):
    m=normal_env
    flaky=FakeResponses(lambda request,n: FakeStatusError(500) if n==1 else judge_response(json.dumps(grade())))
    normal(m,client=flaky)
    attempts=sj.normal_attempts(m.directory)
    assert len(attempts)==21 and all(r['attempts']==1 for r in attempts)
    totals=sj.combined_accounting(m.run,m.directory,json.loads((m.directory/'manifest.json').read_text()))
    assert totals['unrecorded_retry_attempts']==0 and totals['unknown_billing_attempts']==1
    assert totals['reserved_usd']>0


def test_fatal_shared_request_error_stops_fanout(normal_env):
    bad=FakeResponses(lambda request,n:FakeStatusError(401))
    _,result=normal(normal_env,client=bad)
    assert len(bad.calls)==1 and result['fatal_error']


def test_retry_after_not_capped_at_sixty_seconds(normal_env):
    captured=[]
    async def sleep(delay):captured.append(delay)
    error=FakeStatusError(429)
    error.response=NS(headers={'retry-after':'250'})
    client=FakeResponses(lambda request,n:error if n==1 else judge_response(json.dumps(grade())))
    mb.run_judge(args('judge','--run-id','j'),normal_env.cfg,client=client,sleep=sleep)
    assert max(captured)>=249


def test_owned_async_client_closes_in_same_loop(normal_env,monkeypatch):
    import sys,asyncio
    client=FakeResponses()
    client.closed=False
    original=client.create
    async def create(**kwargs):
        client.loop=asyncio.get_running_loop()
        return await original(**kwargs)
    async def close():
        assert asyncio.get_running_loop() is client.loop
        client.closed=True
    client.responses=NS(create=create)
    client.close=close
    monkeypatch.setitem(sys.modules,'openai',NS(AsyncOpenAI=lambda **kwargs:client))
    monkeypatch.setenv('OPENAI_API_KEY','test-only')
    mb.run_judge(args('judge','--run-id','j'),normal_env.cfg,sleep=no_sleep)
    assert client.closed



def test_normal_lock_and_budget(normal_env):
    m = normal_env
    with bj.judge_lock(m.directory):
        with pytest.raises(RuntimeError, match='Another command'):
            normal(m)
    client, result = normal(m, '--budget-usd', '0')
    assert client.calls == [] and result['budget_exhausted']


def test_uncertain_retry_cost_cannot_overshoot_budget(normal_env):
    m = normal_env
    settings = mb.judge_settings(m.cfg)
    ctx, _ = mb.load_run(m.cfg, 'j')
    jobs, _ = mb.plan_judge_jobs(ctx, settings)
    cap = settings.reservation(jobs[0].user_text) * 1.1
    client = FakeResponses(lambda request, n: FakeStatusError(500))
    _, result = normal(m, '--budget-usd', str(cap), client=client)
    assert len(client.calls) == 1 and result['budget_exhausted']
    assert sum(result['spent_usd'].values()) <= cap


def test_historical_batch_directories_do_not_reserve_candidates(normal_env, archived_batch):
    m = normal_env
    old = m.run/'judge/historical-batch'
    old.mkdir(parents=True)
    (old/'manifest.json').write_text(json.dumps({'schema': 'historical'}))
    (old/'batch').mkdir()
    client, preview = normal(m, '--dry-run')
    assert preview['total_candidates'] == preview['normal_candidates'] == preview['pending'] == 20
    assert client.calls == [] and 'batch_reserved' not in preview
    client, result = normal(m)
    assert len(client.calls) == 20
    assert normal(m)[0].calls == []
    assert 'batch_sources' not in json.loads((m.directory/'manifest.json').read_text())


def test_historical_linked_judge_requires_fresh_id(normal_env, monkeypatch):
    m = normal_env
    normal(m)
    path = m.directory/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['batch_sources'] = [{'batch_id': 'historical'}]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='fresh --judge-id'):
        normal(m)
    monkeypatch.setattr(mb, 'build_paired', lambda *a: None)
    client, _ = normal(m, '--judge-id', 'fresh-normal')
    assert len(client.calls) == 20


def test_full_1200_normal_api_calls_and_resume(normal_env, monkeypatch):
    m = normal_env
    models = ['inkling_2_mini', 'kimi_k3']
    samples = [NS(sample_id=str(i), order=i, reference='Can lah',
                  meta={'source_text': 'It is possible'}) for i in range(600)]
    responses = {('en2sg', s.sample_id, model): {'status': 'ok', 'content': 'Can lah',
                 'config_hash': model} for s in samples for model in models}
    ctx = NS(run_dir=m.run, run_id='j', specs=dict.fromkeys(models), samples={('seat', 'en2sg'): samples})
    monkeypatch.setattr(mb, 'load_run', lambda *a: (ctx, {}))
    monkeypatch.setattr(mb, 'response_index', lambda *a: responses)
    monkeypatch.setattr(mb, 'build_paired', lambda *a: None)
    _, preview = normal(m, '--dry-run')
    assert preview['pending'] == preview['total_candidates'] == 1200
    assert preview['normal_by_model'] == dict.fromkeys(models, 600)
    client, result = normal(m)
    assert len(client.calls) == 1200
    assert sum(result['status_counts'].values()) == 1200
    assert all(call['service_tier'] == 'default' for call in client.calls)
    assert len(mb.latest_judgments(m.directory/'judgments.jsonl')) == 1200
    assert normal(m)[0].calls == []


@pytest.mark.parametrize('flag', ['--batch-action', '--reuse-batch-id', '--execution'])
def test_batch_cli_removed(flag):
    with pytest.raises(SystemExit):
        args('judge', '--run-id', 'j', flag, 'batch')


def test_batch_config_rejected(normal_env):
    normal_env.cfg['judge']['execution'] = 'batch'
    with pytest.raises(ValueError, match='Only normal API grading'):
        normal(normal_env)


@pytest.fixture
def archived_batch(normal_env):
    from dataclasses import replace

    m = normal_env
    settings = replace(mb.judge_settings(m.cfg), execution='batch')
    ctx, _ = mb.load_run(m.cfg, 'j')
    jobs, _ = mb.plan_judge_jobs(ctx, settings, limit=2)
    directory = m.run/'judge/archived'
    folder = directory/'batch/old'
    folder.mkdir(parents=True)
    mapping, requests, attempts, members = {}, [], [], []
    for job in jobs:
        body = settings.request(job.user_text)
        identity = {'job': list(job.key), 'source_config_hash': job.source_config_hash,
                    'candidate_sha256': mb.sha256_bytes(job.candidate.encode()),
                    'benchmark_sha256': ctx.data_manifests['external_eval']['manifest_sha256'],
                    'request_sha256': mb.sha256_bytes(bj.encode(body))}
        cid = mb.canonical_hash(identity, 64)
        row = mb.judge_row_base(job, 'j', 'archived', settings)
        parsed = mb.parse_judgment(judge_response(json.dumps(grade())), settings, job.candidate)
        attempts.append({**row, **parsed, 'submission_id': 'old', 'custom_id': cid,
                         'batch_id': 'batch-old', 'execution': 'batch', 'attempts': 1})
        mapping[cid] = {'row': row, 'identity': identity, 'reservation_usd': settings.reservation(job.user_text)}
        requests.append({'custom_id': cid, 'body': body})
        members.append({**sj.member(row), 'custom_id': cid})
    (folder/'mapping.json').write_bytes(bj.encode(mapping))
    (folder/'requests.jsonl').write_bytes(b''.join(bj.encode(row)+b'\n' for row in requests))
    checksums = {name: mb.sha256_file(folder/name) for name in ['mapping.json', 'requests.jsonl']}
    mb.write_json(folder/'state.json', {'batch_id': 'batch-old', 'submission_id': 'old',
                                      'checksums': checksums, 'status': 'completed'})
    mb.write_json(directory/'manifest.json', {'schema': mb.GRADE_FORMAT, 'judge': settings.identity()})
    bj.append_attempts(directory, attempts)
    (directory/'judgments.jsonl').write_bytes(b''.join(bj.encode(row)+b'\n' for row in attempts))
    return {'batch_id': 'batch-old', 'source_judge_id': 'archived', 'submission_id': 'old',
            'checksums': checksums, 'members': members}


def test_historical_combined_reports_remain_readable(normal_env, archived_batch):
    m = normal_env
    settings = mb.judge_settings(m.cfg)
    directory = m.run/'judge/historical-combined'
    directory.mkdir()
    mb.write_json(directory/'manifest.json', {
        'schema': mb.GRADE_FORMAT, 'judge': settings.identity(),
        'grading_contract_hash': mb.canonical_hash(sj.grading_contract(settings.identity()), 64),
        'batch_sources': [archived_batch],
        'selection': {'total_candidates': 20, 'batch_reserved': 4, 'normal_candidates': 16}})
    before = mb.current_judgments(m.run)
    assert len(before['historical-combined']) == 4
    assert 'archived' not in before
    normal(m)
    scored = mb.run_score(args('score', '--run-id', 'j', '--bootstrap', '10'), m.cfg)
    old = scored['judge']['historical-combined']
    assert old['combined_coverage']['batch_graded'] == 4
    assert old['accounting']['by_execution']['batch']['attempts'] == 4
    assert len(mb.current_judgments(m.run)['normal-low']) == 20
