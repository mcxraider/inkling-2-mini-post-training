import json

import pytest

from singlish.eval import batch_judge as bj


def test_historical_storage_preserves_attempts_and_prefix(tmp_path):
    bj.append_attempts(tmp_path, [{'attempt_id': 'one', 'cost_usd': 0.1}])
    prefix = (tmp_path/'attempts.jsonl').read_bytes()
    bj.append_attempts(tmp_path, [{'attempt_id': 'two', 'cost_usd': None}])
    assert (tmp_path/'attempts.jsonl').read_bytes().startswith(prefix)
    assert [r['attempt_id'] for r in bj.ledger(tmp_path)] == ['one', 'two']


def test_historical_mapping_checksum_is_verified(tmp_path):
    folder = tmp_path/'batch/old'
    folder.mkdir(parents=True)
    (folder/'mapping.json').write_text('{}')
    (folder/'requests.jsonl').write_text('')
    (folder/'state.json').write_text(json.dumps({'checksums': {
        'requests.jsonl': 'wrong', 'mapping.json': 'wrong'}}))
    with pytest.raises(RuntimeError, match='checksum mismatch'):
        bj.states(tmp_path)
