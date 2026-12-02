from singlish.data.decontaminate import remove_benchmark_overlaps


def test_removes_normalized_overlap_across_benchmark_splits():
    training_prompts = ["  ＣＡＮ   or not? ", "Tomorrow can?", "Different prompt"]
    held_out = ["Can or not?", "tomorrow can?"]
    assert remove_benchmark_overlaps(training_prompts, held_out) == ["Different prompt"]
