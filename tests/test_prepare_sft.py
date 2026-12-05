from copy import deepcopy
from hashlib import sha256
import json

import pytest

from singlish.data.answer_format import with_output_block
from singlish.data.prepare_sft import convert_record, length_bins, native_render, prepare_sft, sanitize_reasoning, stratified_split


def record(index=0, reasoning='Keep facts. Output JSON only. Use light Singlish.'):
    return {"id": str(index), "messages": [
        {"role": "system", "content": "Output JSON."},
        {"role": "user", "content": with_output_block('Rewrite this.\n\nHello “世界”.')},
        {"role": "assistant", "content": "Hello lah.", "reasoning_content": reasoning},
    ]}


@pytest.mark.parametrize('text,expected,removed', [
    ('Output JSON. Keep facts.', ' Keep facts.', ['Output JSON.']),
    ('Keep facts. JSON only. Use Singlish.', 'Keep facts.  Use Singlish.', ['JSON only.']),
    ('Keep facts. Return json', 'Keep facts. ', ['Return json']),
    ('JSON only. Use the answer key. Keep facts.', '  Keep facts.', ['JSON only.', 'Use the answer key.']),
    ('Keep facts.\nOutput JSON\nPreserve names.', 'Keep facts.\n\nPreserve names.', ['Output JSON']),
    ('Preserve facts and output JSON.', '', ['Preserve facts and output JSON.']),
    ('Use the "answer" key. Keep Unicode — leh!', ' Keep Unicode — leh!', ['Use the "answer" key.']),
    ("The 'answer' value is text. Keep facts.", ' Keep facts.', ["The 'answer' value is text."]),
    ('Need answer string only. Keep facts.', ' Keep facts.', ['Need answer string only.']),
    ('Answer in English. The answer should be polite.', 'Answer in English. The answer should be polite.', []),
    ('Mr. Tan arrives at 7 p.m. Output JSON only. Preserve timing.', 'Mr. Tan arrives at 7 p.m.  Preserve timing.', ['Output JSON only.']),
])
def test_sanitize_only_formatting_sentences(text, expected, removed):
    result, spans = sanitize_reasoning(text)
    assert result == expected
    assert [s['text'] for s in spans] == removed
    assert all(text[s['start']:s['end']] == s['text'] for s in spans)
    assert sanitize_reasoning(result)[0] == result


def test_conversion_preserves_source_and_passage():
    source = record()
    source['messages'][1]['content'] = with_output_block('Quoted Output format: keep this.\n\n你好!')
    before = deepcopy(source)
    result, audit = convert_record(source)
    assert source == before
    assert result == {'messages': [
        {'role': 'user', 'content': 'Quoted Output format: keep this.\n\n你好!'},
        {'role': 'assistant', 'content': 'Hello lah.', 'reasoning_content': 'Keep facts.  Use light Singlish.'},
    ]}
    assert audit['original_reasoning'] == before['messages'][-1]['reasoning_content']
    assert audit['removed_sentences'][0]['text'] == 'Output JSON only.'


def test_empty_reasoning_and_unwrap():
    source = record(reasoning='JSON only.')
    source['messages'][-1]['content'] = '{"answer":"Hello\\n世界!"}'
    result, audit = convert_record(source)
    assert result['messages'][-1] == {'role': 'assistant', 'content': 'Hello\n世界!'}
    assert audit['answer_unwrapped']
    assert audit['warnings'] == ['empty_reasoning_after_sanitization']


@pytest.mark.parametrize('answer', ['{"answer":', '{"answer":4}', '{"answer":"x","other":"y"}', '```json\n{"answer":"x"}\n```'])
def test_reject_bad_wrapper(answer):
    source = record()
    source['messages'][-1]['content'] = answer
    with pytest.raises(ValueError, match='wrapper'):
        convert_record(source)


def test_invalid_records():
    source = record()
    source['messages'][1]['content'] += ' Extra format variant.'
    with pytest.raises(ValueError, match='unmatched'):
        convert_record(source)
    source = record()
    source['messages'][-1]['content'] = ' '
    with pytest.raises(ValueError, match='non-empty'):
        convert_record(source)


def test_stratification_ties_reproducibility_and_disjointness():
    rows = [record(i) for i in range(101)]
    lengths = [i // 2 + 1 for i in range(101)]
    bins, cutoffs = length_bins(lengths)
    assert cutoffs == [17, 34]
    assert all(len({b for n, b in zip(lengths, bins) if n == value}) == 1 for value in set(lengths))
    splits, targets = stratified_split(rows, bins)
    assert splits.count('test') == 6
    assert targets == [2, 2, 2]
    assert stratified_split(rows, bins)[0] == splits
    reverse, _ = stratified_split(rows[::-1], bins[::-1])
    assert reverse[::-1] == splits
    train = {r['id'] for r, s in zip(rows, splits) if s == 'train'}
    test = {r['id'] for r, s in zip(rows, splits) if s == 'test'}
    assert not train & test
    assert train | test == {r['id'] for r in rows}
    with pytest.raises(ValueError, match='ties'):
        length_bins([1, 1, 1])


def test_group_safe_split():
    rows = [record(i) for i in range(120)]
    bins = [i // 40 for i in range(120)]
    groups = [{'ids': ['0', '1']}, {'ids': ['40', '41']}]
    splits, targets = stratified_split(rows, bins, groups)
    assert targets == [2, 2, 2]
    assert splits[0] == splits[1]
    assert splits[40] == splits[41]
    with pytest.raises(ValueError, match='groups prevent'):
        stratified_split(rows, bins, [{'ids': [str(i) for i in range(120)]}])


class FakeTokenizer:
    chat_template = 'fake'

    def __call__(self, text, **kwargs):
        return {'input_ids': list(range(len(text)))}

    def apply_chat_template(self, messages, **kwargs):
        reasoning = messages[-1].get('reasoning_content', '')
        return ('<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>'
                '<|message_user|><|content_text|>' + messages[0]['content'] + '<|end_message|>'
                + ('<|message_model|><|content_thinking|>' + reasoning + '<|end_message|>' if reasoning else '')
                + '<|message_model|><|content_text|>' + messages[-1]['content']
                + '<|end_message|><|content_model_end_sampling|>')


def setup_input(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    rows = []
    for i in range(90):
        row = record(i)
        row['messages'][-1]['content'] = 'A' * (i + 1)
        rows.append(row)
    data = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    (source / 'post-dedup-candidates.jsonl').write_bytes(data)
    (source / 'groups.jsonl').write_bytes(b'')
    (source / 'manifest.json').write_text(json.dumps({'status': 'complete', 'files': {
        'post-dedup-candidates.jsonl': sha256(data).hexdigest(), 'groups.jsonl': sha256(b'').hexdigest()}}))
    return {'input': str(source / 'post-dedup-candidates.jsonl'), 'processed_dir': str(tmp_path / 'processed'),
            'train_output': str(tmp_path / 'SFT/train/v1.jsonl'), 'test_output': str(tmp_path / 'SFT/test/v1.jsonl'),
            'seed': 42, 'reasoning_effort': 'low', 'report_sequence_length': 4096,
            'tokenizer': {'model': 'fake', 'revision': 'a' * 40}}


def test_prepare_publishes_messages_only_and_audits(tmp_path):
    config = setup_input(tmp_path)
    result = prepare_sft(config, FakeTokenizer())
    assert result['counts'] == {'train': 85, 'test': 5}
    assert result['sanitization']['modified_traces'] == 90
    for split in ('train', 'test'):
        path = tmp_path / f'SFT/{split}/v1.jsonl'
        assert sha256(path.read_bytes()).hexdigest() == result['split_files'][str(path)]
        for row in map(json.loads, path.read_text().splitlines()):
            assert set(row) == {'messages'}
            assert 'JSON' not in row['messages'][-1]['reasoning_content']
    assert (tmp_path / 'processed/manifest.json').is_file()
    with pytest.raises(FileExistsError):
        prepare_sft(config, FakeTokenizer())


def test_corruption_and_conversion_errors_block_publication(tmp_path):
    config = setup_input(tmp_path)
    source = tmp_path / 'source/post-dedup-candidates.jsonl'
    source.write_text('{}\n')
    with pytest.raises(ValueError, match='checksum'):
        prepare_sft(config, FakeTokenizer())
    manifest = tmp_path / 'source/manifest.json'
    value = json.loads(manifest.read_text())
    value['files'][source.name] = sha256(source.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='Conversion blocked'):
        prepare_sft(config, FakeTokenizer())
    assert not (tmp_path / 'SFT/train/v1.jsonl').exists()
    assert not (tmp_path / 'processed').exists()
    assert list(tmp_path.glob('processed.errors-*.jsonl'))


def test_native_render_rejects_missing_reasoning():
    class BrokenTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return super().apply_chat_template(messages, **kwargs).replace('<|content_thinking|>', '')
    output, _ = convert_record(record())
    with pytest.raises(ValueError, match='thinking block'):
        native_render(BrokenTokenizer(), output['messages'], 'low')
