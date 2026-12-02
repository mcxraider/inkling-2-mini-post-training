import pytest

from singlish.train.sft import assistant_only_labels


def test_loss_keeps_only_assistant_tokens():
    assert assistant_only_labels([5, 6, 7, 8], [0, 1, 0, 1]) == [-100, 6, -100, 8]


@pytest.mark.parametrize("mask", [[1], [0, 0], [0, 2]])
def test_invalid_masks_fail_loudly(mask):
    with pytest.raises(ValueError):
        assistant_only_labels([5, 6], mask)
