import json
from types import SimpleNamespace

import pytest

from singlish.data.generate import usage_cost_summary


def test_usage_normalizes_provider_fields_without_double_counting_reasoning():
    report = usage_cost_summary([
        {'usage': {'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150,
                   'completion_tokens_details': {'reasoning_tokens': 20}, 'prompt_tokens_details': {'cached_tokens': 25}}},
        {'input_tokens': 40, 'output_tokens': 10},
    ], {'currency': 'SGD', 'input_per_million': 3, 'output_per_million': 15})
    assert report['input_tokens'] == 140
    assert report['output_tokens'] == 60
    assert report['total_tokens'] == 200
    assert report['reasoning_tokens'] == 20
    assert report['cached_input_tokens'] == 25
    assert report['estimated_recorded_usage_cost'] == pytest.approx(.00132)
    assert report['cost_complete']


def test_missing_pricing_or_usage_remains_explicitly_unknown():
    assert usage_cost_summary([{'input_tokens': 1, 'output_tokens': 2}])['estimated_recorded_usage_cost'] is None
    report = usage_cost_summary([{'usage': None}, {'total_tokens': 6}], {'input_per_million': 1, 'output_per_million': 2})
    assert report['records_with_incomplete_usage'] == 2
    assert report['total_tokens'] == 6
    assert not report['cost_complete']


@pytest.mark.parametrize('price', [-1, True, float('inf'), '3'])
def test_invalid_prices_rejected(price):
    with pytest.raises(ValueError, match='price'):
        usage_cost_summary([], {'input_per_million': price})


def test_neighbour_refill_respects_requested_subtype():
    from singlish.data.refill import plan_kimi_refill
    from singlish.utils.run import PROJECT_ROOT
    import yaml
    coverage = yaml.safe_load((PROJECT_ROOT / 'configs/data/sft_coverage.yaml').read_text())
    jobs = plan_kimi_refill(coverage, {'round': 1, 'max_candidates': 4, 'quota_deficits': {'neighbour/Malay/en_to_target': 3}, 'feature_deficits': {}})
    assert len(jobs) == 4
    assert all(job['language'] == 'Malay' and job['subtype'] == 'en_to_target' for job in jobs)


def test_generation_report_accumulates_calls_without_recounting_cached_stages(tmp_path):
    import sqlite3
    import yaml
    from singlish.data.generate import export_results
    from singlish.utils.run import PROJECT_ROOT
    coverage = yaml.safe_load((PROJECT_ROOT / 'configs/data/sft_coverage.yaml').read_text())
    with sqlite3.connect(tmp_path / 'checkpoint.sqlite3') as db:
        db.execute('CREATE TABLE stages (stage TEXT, raw TEXT)')
        raw = json.dumps({'usage': {'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150}})
        db.execute('INSERT INTO stages VALUES (?,?)', ('answer', raw))
    pricing = {'currency': 'USD', 'input_per_million': 3, 'output_per_million': 15}
    client = SimpleNamespace(attempts=4, retries=2, rate_limits=1, reasoning_effort='medium')
    export_results(tmp_path, [], {}, client, coverage, 'main', lambda job: ('system', 'user'), pricing)
    first = json.loads((tmp_path / 'report.json').read_text())
    assert first['provider_calls']['cumulative_attempts'] == 4
    assert first['completed_provider_calls'] == {'distillation': 1}
    assert first['provider_calls']['unknown_failed_billed_attempts'] == 3
    assert first['usage_totals']['estimated_recorded_usage_cost'] == pytest.approx(.00105)
    assert not first['usage_totals']['cost_complete']
    client = SimpleNamespace(attempts=0, retries=0, rate_limits=0, reasoning_effort='medium')
    export_results(tmp_path, [], {}, client, coverage, 'main', lambda job: ('system', 'user'), pricing)
    second = json.loads((tmp_path / 'report.json').read_text())
    assert second['provider_calls']['cumulative_attempts'] == 4
    assert second['provider_calls']['cumulative_retries'] == 2
    assert second['provider_calls']['recorded_responses'] == 1
    assert second['usage_totals']['input_tokens'] == 100
