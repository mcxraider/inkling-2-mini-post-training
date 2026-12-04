"""Normal grading reuses exact Batch reservations without contacting Batch APIs."""
import copy
import json
from types import SimpleNamespace as NS

import pytest

from singlish.eval import multilingual_bench as mb
from singlish.eval import batch_judge as bj
from singlish.eval import sync_judge as sj
from test_multilingual_bench import env, jenv, args, grade, judge_response, FakeResponses, FakeStatusError, no_sleep  # noqa: F401
from test_batch_judge import FakeBatchClient


@pytest.fixture
def migration(jenv):
    batch_cfg = copy.deepcopy(jenv.cfg)
    batch_cfg['judge'].update(execution='batch', reasoning_effort='low', max_output_tokens=8192,
                              prompt_cache_key='batch-low')
    batch_client = FakeBatchClient()
    def batch(action, *extra):
        return mb.run_judge(args('judge', '--run-id', 'j', '--batch-action', action, *extra),
                            batch_cfg, client=batch_client)
    # Mirror the real history: one rejected full Batch and one accepted smaller group.
    batch('submit')
    rejected = batch_client.remote['batch-0']
    rejected.status = 'failed'
    rejected.request_counts = {'total': 0, 'completed': 0, 'failed': 0}
    rejected.errors = {'data': [{'code': 'token_limit_exceeded'}]}
    batch('collect')
    batch('submit', '--limit', '2')
    cfg = copy.deepcopy(jenv.cfg)
    cfg['judge'].update(execution='sync', reasoning_effort='low', max_output_tokens=8192,
                        prompt_cache_key='normal-low', budget_usd=80)
    return NS(cfg=cfg, batch_cfg=batch_cfg, client=batch_client, batch=batch,
              tmp=jenv.tmp, run=jenv.tmp/'out/j', directory=jenv.tmp/'out/j/judge/normal-low')


def normal(m, *extra, client=None, reuse=True):
    client = client or FakeResponses()
    cli = ['judge', '--run-id', 'j']
    if reuse:
        cli += ['--reuse-batch-id', 'batch-1']
    result = mb.run_judge(args(*cli, *extra), m.cfg, client=client, sleep=no_sleep)
    return client, result


def test_partition_dry_run_and_frozen_resume(migration):
    m = migration
    client, result = normal(m, '--dry-run')
    assert result['total_candidates'] == 20 and result['batch_reserved'] == 4
    assert result['normal_candidates'] == result['pending'] == 16
    assert result['normal_by_model'] == {'inkling_2_mini': 8, 'kimi_k3': 8}
    assert client.calls == [] and not m.directory.exists()
    raw_batch = (m.run/'judge/batch-low/judgments.jsonl').read_bytes()
    client, result = normal(m)
    assert len(client.calls) == 16
    manifest = json.loads((m.directory/'manifest.json').read_text())
    assert len(manifest['batch_sources'][0]['members']) == 4
    excluded = {(r['variant'], r['sample_id'], r['candidate_model']) for r in manifest['batch_sources'][0]['members']}
    rows = list(mb.read_jsonl(m.directory/'judgments.jsonl'))
    assert excluded.isdisjoint({sj.logical_key(r) for r in rows})
    assert all(c['reasoning'] == {'effort':'low'} and c['max_output_tokens'] == 8192 and c['service_tier']=='default' for c in client.calls)
    assert (m.run/'judge/batch-low/judgments.jsonl').read_bytes() == raw_batch
    again, result = normal(m, reuse=False)
    assert result['pending'] == 0 and again.calls == []
    assert normal(m, '--retry-failed')[0].calls == []


def test_omitted_reuse_flag_and_rejected_batch_cannot_resend(migration):
    m = migration
    client = FakeResponses()
    with pytest.raises(ValueError, match='Batch-reserved'):
        normal(m, '--dry-run', reuse=False, client=client)
    with pytest.raises(ValueError, match='rejected before execution'):
        normal(m, '--reuse-batch-id', 'batch-0', '--dry-run', reuse=False, client=client)
    assert client.calls == []


def test_batch_failure_or_cancellation_still_excludes_reserved(migration):
    m = migration
    normal(m, '--limit', '2')  # All selected candidates belong to the Batch: zero normal calls.
    assert not list(mb.read_jsonl(m.directory/'judgments.jsonl'))
    m.client.remote['batch-1'].status = 'cancelled'
    m.batch('collect')
    client, result = normal(m, '--retry-failed')
    assert len(client.calls) == 16 and result['batch_reserved'] == 4


def test_collection_later_merges_one_comparison_and_costs(migration):
    m = migration
    normal(m)
    before = mb.run_score(args('score','--run-id','j','--bootstrap','10'),m.cfg)
    assert set(before['judge']) == {'normal-low'}
    view = before['judge']['normal-low']
    assert view['combined_coverage']['normal_graded'] == 16
    assert view['combined_coverage']['batch_unresolved'] == 4
    assert all(e['judge_failed'] == 0 and e['judge_pending'] == 2 for e in view['variants']['en2sg']['models'].values())
    normal_bytes = (m.directory/'judgments.jsonl').read_bytes()
    m.client.complete('batch-1')
    m.batch('collect')
    after = mb.run_score(args('score','--run-id','j','--bootstrap','10'),m.cfg)
    assert set(after['judge']) == {'normal-low'}
    view = after['judge']['normal-low']
    assert view['combined_coverage']['batch_graded'] == 4
    assert all(e['n'] == e['expected'] == 10 for e in view['variants']['en2sg']['models'].values())
    assert view['variants']['en2sg']['comparisons'][0]['n'] == 10
    assert view['accounting']['by_execution']['sync']['attempts'] == 16
    assert view['accounting']['by_execution']['batch']['attempts'] == 4  # not the rejected full Batch
    costs = sj.normal_attempts(m.directory) + [r for r in bj.ledger(m.run/'judge/batch-low') if r.get('batch_id')=='batch-1']
    assert view['accounting']['estimated_spend_usd'] == pytest.approx(sum(r['cost_usd'] for r in costs))
    assert (m.directory/'judgments.jsonl').read_bytes() == normal_bytes
    assert normal(m, reuse=False)[0].calls == []
    samples = list(mb.read_jsonl(m.run/'scores'/mb.SCORING_VERSION/'per_sample.jsonl'))
    grades = [r for r in samples if r['task']=='judge']
    assert len(grades) == 20 and {r['execution'] for r in grades} == {'sync','batch'}
    assert all(r['source_judge_id'] in {'normal-low','batch-low'} for r in grades)


@pytest.mark.parametrize('failure',['checksum','missing','contract','duplicate','changed_candidate'])
def test_bad_sources_fail_before_api(migration, failure):
    m = migration
    batch_dir = m.run/'judge/batch-low'
    path, _, mapping = next(x for x in bj.states(batch_dir) if x[1]['batch_id']=='batch-1')
    client = FakeResponses()
    extra=[]
    if failure=='checksum':
        (path.parent/'mapping.json').write_text('{}')
    elif failure=='missing':
        (path.parent/'requests.jsonl').unlink()
    elif failure=='contract':
        m.cfg['judge']['context']='Different context'
    elif failure=='duplicate':
        extra=['--reuse-batch-id','batch-1']
    else:
        target = next(iter(mapping.values()))['row']
        rows = mb.response_index(m.run)
        old=rows[sj.logical_key(target)]
        with (m.run/'responses.jsonl').open('a') as stream:
            stream.write(json.dumps({**old,'content':'Changed answer lah'})+'\n')
    with pytest.raises((ValueError,RuntimeError,FileNotFoundError)):
        normal(m,'--dry-run',*extra,client=client)
    assert client.calls==[] and not m.directory.exists()


def test_frozen_exclusions_cannot_be_replaced(migration):
    normal(migration)
    with pytest.raises(ValueError,match='Frozen Batch exclusions'):
        normal(migration,'--reuse-batch-id','batch-0',reuse=False)


def test_normal_lock_and_shared_batch_budget(migration):
    m=migration
    with bj.judge_lock(m.directory):
        with pytest.raises(RuntimeError,match='Another command'):
            normal(m)
    client,result=normal(m,'--budget-usd','0.01')
    assert client.calls==[] and result['budget_exhausted']
    _,preview=normal(m,'--dry-run',reuse=False)
    assert preview['accounting']['reserved_usd']>0


def test_timeout_is_held_until_explicit_retry(migration):
    m=migration
    flaky=FakeResponses(lambda request,n: TimeoutError() if n==1 else judge_response(json.dumps(grade())))
    normal(m,client=flaky)
    assert len(flaky.calls)==16
    rows=list(mb.latest_judgments(m.directory/'judgments.jsonl').values())
    assert sum(r['status']=='unknown_outcome' for r in rows)==1
    assert normal(m,reuse=False)[0].calls==[]
    retry,result=normal(m,'--retry-failed',reuse=False)
    assert len(retry.calls)==1
    totals=sj.combined_accounting(m.run,m.directory,json.loads((m.directory/'manifest.json').read_text()))
    assert totals['unknown_billing_attempts']==1 and totals['reserved_usd']>0


def test_crash_with_inflight_request_does_not_blindly_resend(migration):
    m=migration
    def crash(request,n):
        raise SystemExit('interrupted')
    with pytest.raises(SystemExit):
        normal(m,client=FakeResponses(crash))
    assert len(json.loads((m.directory/'inflight.json').read_text()))==1
    client,result=normal(m,reuse=False)
    assert len(client.calls)==15
    assert not json.loads((m.directory/'inflight.json').read_text())
    assert normal(m,'--retry-failed',reuse=False)[0].calls and normal(m,reuse=False)[0].calls==[]


def test_crash_after_durable_result_recovers_without_resending(migration,monkeypatch):
    m=migration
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
    client,result=normal(m,reuse=False)
    assert len(client.calls)==15 and len(mb.latest_judgments(m.directory/'judgments.jsonl'))==16


def test_retries_have_individual_costs_and_budget_reservations(migration):
    m=migration
    flaky=FakeResponses(lambda request,n: FakeStatusError(500) if n==1 else judge_response(json.dumps(grade())))
    normal(m,client=flaky)
    attempts=sj.normal_attempts(m.directory)
    assert len(attempts)==17 and all(r['attempts']==1 for r in attempts)
    totals=sj.combined_accounting(m.run,m.directory,json.loads((m.directory/'manifest.json').read_text()))
    assert totals['unrecorded_retry_attempts']==0 and totals['unknown_billing_attempts']==1
    assert totals['reserved_usd']>0


def test_fatal_shared_request_error_stops_fanout(migration):
    bad=FakeResponses(lambda request,n:FakeStatusError(401))
    _,result=normal(migration,client=bad)
    assert len(bad.calls)==1 and result['fatal_error']


def test_retry_after_not_capped_at_sixty_seconds(migration):
    captured=[]
    async def sleep(delay):captured.append(delay)
    error=FakeStatusError(429)
    error.response=NS(headers={'retry-after':'250'})
    client=FakeResponses(lambda request,n:error if n==1 else judge_response(json.dumps(grade())))
    mb.run_judge(args('judge','--run-id','j','--reuse-batch-id','batch-1'),migration.cfg,client=client,sleep=sleep)
    assert max(captured)>=249


def test_owned_async_client_closes_in_same_loop(migration,monkeypatch):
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
    mb.run_judge(args('judge','--run-id','j','--reuse-batch-id','batch-1'),migration.cfg,sleep=no_sleep)
    assert client.closed


def test_combined_report_renders_after_manual_collection(migration):
    pytest.importorskip('matplotlib')
    pytest.importorskip('seaborn')
    m = migration
    normal(m)
    partial = mb.run_score(args('score', '--run-id', 'j', '--bootstrap', '10'), m.cfg)
    assert not partial['judge']['normal-low']['accounting']['estimate_complete']
    assert 'Batch grades 0/4' in '\n'.join(mb.judge_tables(partial))
    m.client.complete('batch-1')
    m.batch('collect')
    mb.run_score(args('score', '--run-id', 'j', '--bootstrap', '10'), m.cfg)
    report = mb.run_report(args('report', '--run-id', 'j'), m.cfg)
    text = report.read_text()
    assert 'Batch grades 4/4' in text and 'normal API grades 16/16' in text
    assert '## LLM judge `batch-low`' not in text
    assert '## LLM judge `normal-low`' in text
    csv = (report.parent/'judge_accounting.csv').read_text()
    assert 'cumulative_attempts_by_execution' in csv and ',sync,' in csv and ',batch,' in csv


def test_uncertain_retry_cost_cannot_overshoot_shared_budget(migration):
    m = migration
    settings = mb.judge_settings(m.cfg)
    ctx, _ = mb.load_run(m.cfg, 'j')
    sources, excluded = sj.load_sources(ctx, settings, ['batch-1'])
    _, held, _ = sj.linked_data(m.run, sources)
    jobs, _ = mb.plan_judge_jobs(ctx, settings)
    job = next(j for j in jobs if (j.variant, j.sample_id, j.candidate_model) not in excluded)
    cap = held + settings.reservation(job.user_text) * 1.1
    client = FakeResponses(lambda request, n: FakeStatusError(500))
    _, result = normal(m, '--budget-usd', str(cap), client=client)
    assert len(client.calls) == 1 and result['budget_exhausted']
    assert sum(result['spent_usd'].values()) <= cap


def test_offline_combined_view_rejects_changed_reserved_candidate(migration):
    m = migration
    normal(m)
    manifest = json.loads((m.directory/'manifest.json').read_text())
    key = sj.logical_key(manifest['batch_sources'][0]['members'][0])
    old = mb.response_index(m.run)[key]
    with (m.run/'responses.jsonl').open('a') as stream:
        stream.write(json.dumps({**old, 'content':'Changed after migration lah'})+'\n')
    with pytest.raises(ValueError, match='would be stale'):
        mb.current_judgments(m.run)
