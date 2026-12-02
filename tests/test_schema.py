import pytest

from singlish.data.schema import validate_chat_example


def test_valid_chat_example():
    validate_chat_example(
        {
            "id": "gold-001",
            "messages": [
                {"role": "user", "content": "Are you free later?"},
                {"role": "assistant", "content": "Later can."},
            ],
        }
    )


@pytest.mark.parametrize("invalid_id", [None, 0, " "])
def test_rejects_invalid_id(invalid_id):
    with pytest.raises(ValueError, match="example ID"):
        validate_chat_example({"id": invalid_id, "messages": []})
