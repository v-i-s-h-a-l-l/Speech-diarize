"""Does the grouping find the right people, and the right number of them, without being told?"""
import numpy as np
import pytest

from diarize_runtime import (build_tree, cover_matrix, cut_tree, label_frames, make_windows, to_turns, unit)


def voices(people, windows_each, noise=0.6, seed=0):
    """Made-up embeddings: every person has their own direction, plus noise."""
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), windows_each)
    x = unit(rng.normal(size=(people, 192)))[person]
    return unit(x + noise * unit(rng.normal(size=x.shape))), person


@pytest.mark.parametrize("people", [1, 2, 4, 6])
def test_number_of_speakers_is_estimated(people):
    x, person = voices(people, 40)
    group = cut_tree(build_tree(x), len(x), threshold=0.2, min_share=0.05)
    assert group.max() + 1 == people
    assert len(set(zip(group, person))) == people        # every group holds exactly one person


def test_a_group_with_too_little_speech_is_dropped():
    x, person = voices(3, 40)
    keep = np.r_[0:80, 80:82]                             # the third person has 2 of 82 windows, about 2%
    group = cut_tree(build_tree(x[keep]), len(keep), threshold=0.2, min_share=0.05)
    assert group.max() + 1 == 2
    assert (group[80:] == -1).all()


def test_windows_cover_all_speech():
    windows = make_windows([0, 500], [90, 1130], size=150, step=75)
    assert windows[0].tolist() == [0, 90]                 # a short segment keeps its own length
    assert windows[1:, 0].min() == 500 and windows[:, 1].max() == 1130
    assert ((windows[1:, 1] - windows[1:, 0]) == 150).all()


def test_labels_follow_the_speaker_and_stay_inside_speech():
    windows = make_windows([0], [1200], size=150, step=75)
    x, _ = voices(2, 1)
    first_half = windows.mean(1) < 600
    group = np.where(first_half, 0, 1)
    speech = np.ones(1200, bool); speech[300:350] = False
    label = label_frames(x[group], group, cover_matrix(windows, 1200), speech)
    assert (label[300:350] == -1).all()
    assert (label[:300] == 0).all() and (label[900:] == 1).all()


def test_speakers_are_numbered_by_who_talks_first():
    assert to_turns(np.array([-1, 3, 3, 0, -1, 3])) == [(1, 1, 3), (2, 3, 4), (1, 5, 6)]
