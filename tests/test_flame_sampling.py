"""Spatial sampling with synthetic boxes/features; no model or datasets required."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.nn.functional import normalize
from torchvision.ops import box_iou

from OWLv2torch import Flame
from OWLv2torch.torch_version.flame_sampling import sample_proposals


def bare_flame(classes=2):
    flame = Flame.__new__(Flame)
    flame.model = SimpleNamespace(sqrt_num_patches=3)
    flame.device = torch.device("cpu")
    flame.queries = [str(c) for c in range(classes)]
    flame.examples = [[] for _ in flame.queries]
    flame._rng = torch.Generator().manual_seed(0)
    flame._patch_centers_cache = {}
    flame.box_refinement = False
    flame.svms = [None] * classes
    return flame


@pytest.fixture
def scene():
    features = normalize(torch.arange(1, 28).reshape(9, 3).float(), dim=-1)
    logits = torch.arange(18).reshape(9, 2).float() / 10
    predicted = torch.tensor([[26., 0., 29., 2.]]).repeat(9, 1)
    predicted[0] = torch.tensor([0., 0., 2., 10.])  # IoU .1, cell inside object 0
    predicted[1] = torch.tensor([0., 0., 4., 10.])  # IoU .2, best inside cell
    predicted[8] = torch.tensor([20., 20., 30., 30.])  # covered object 1
    proposals = features, logits, torch.zeros(9), predicted
    boxes = torch.tensor([[0., 0., 20., 10.], [20., 20., 30., 30.]])
    labels = torch.tensor([0, 0])
    return proposals, boxes, labels, bare_flame().patch_centers(30, 30)


def sample(scene, **kwargs):
    proposals, boxes, labels, centers = scene
    return sample_proposals(proposals, boxes, labels, 2, torch.Generator().manual_seed(7),
                            patch_centers=centers, hard_negatives=2, random_negatives=2, **kwargs)


def legacy_sample(proposals, boxes, labels, rng):
    """Independent copy of the uncapped sampler's original index selection."""
    _, logits, objectness, predicted = proposals
    scores = logits.sigmoid() * objectness.sigmoid()[:, None]
    result = []
    for c in range(2):
        own = boxes[labels == c]
        overlap = box_iou(predicted, own).max(1).values if len(own) else torch.zeros(len(predicted))
        negative = (overlap < 0.3).nonzero()[:, 0]
        hard = negative[scores[negative, c].argsort(descending=True)[:2]]
        rest = negative[~torch.isin(negative, hard)]
        easy = rest[torch.randperm(len(rest), generator=rng)[:2]]
        result.append(dict(positive=(overlap >= 0.7).nonzero()[:, 0],
                           negative_pool=negative, hard=hard, easy=easy))
    return result


def test_defaults_preserve_original_indices_and_rng_stream(scene):
    proposals, boxes, labels, _ = scene
    old_rng, new_rng = (torch.Generator().manual_seed(23) for _ in range(2))
    for _ in range(3):
        expected = legacy_sample(proposals, boxes, labels, old_rng)
        actual = sample_proposals(proposals, boxes, labels, 2, new_rng,
                                  hard_negatives=2, random_negatives=2)
        for old, new in zip(expected, actual):
            for key in old:
                assert torch.equal(old[key], new[key])
            assert new["prototypes"].shape == (0, 3)
        assert torch.equal(old_rng.get_state(), new_rng.get_state())


@pytest.mark.parametrize("mode", ["best", "mean"])
def test_uncovered_object_gains_one_row_and_covered_object_is_unchanged(scene, mode):
    state = sample(scene, uncovered_positive=mode, max_positives_per_object=1)[0]
    assert state["uncovered_objects"] == 1
    assert state["represented_objects"] == 2
    assert state["positive_before"] == 1
    assert len(state["positive"]) + len(state["prototypes"]) == 2
    if mode == "best":
        assert state["positive"].tolist() == [8, 1]
        assert 1 not in state["negative_pool"]
    else:
        assert state["positive"].tolist() == [8]
        assert state["positive_sources"].tolist() == [0, 1]
        assert not bool(torch.isin(state["negative_pool"], state["positive_sources"]).any())
        expected = normalize(scene[0][0][[0, 1]].mean(0), dim=0)
        torch.testing.assert_close(state["prototypes"][0], expected)
        torch.testing.assert_close(state["prototypes"].norm(dim=1), torch.ones(1))


def test_covered_only_objects_have_no_added_rows(scene):
    proposals, boxes, labels, centers = scene
    covered = proposals, boxes[1:], labels[1:], centers
    baseline = sample(covered)[0]
    for mode in ("best", "mean"):
        state = sample(covered, uncovered_positive=mode)[0]
        assert state["uncovered_objects"] == 0
        assert len(state["prototypes"]) == 0
        for key in ("positive", "negative_pool", "hard", "easy"):
            assert torch.equal(state[key], baseline[key])


def test_subcell_object_uses_cell_containing_box_center(scene):
    proposals, _, _, centers = scene
    tiny = proposals, torch.tensor([[11., 11., 12., 12.]]), torch.tensor([0]), centers
    best, mean = (sample(tiny, uncovered_positive=mode)[0] for mode in ("best", "mean"))
    assert best["positive"].tolist() == [4]
    torch.testing.assert_close(mean["prototypes"][0], proposals[0][4])
    for state in (best, mean):
        assert 4 not in state["negative_pool"]
        assert state["positive_sources"].tolist() == [4]


@pytest.mark.parametrize("mode", ["best", "mean"])
def test_each_uncovered_object_adds_a_row(scene, mode):
    proposals, boxes, labels, centers = scene
    boxes = torch.cat((boxes, torch.tensor([[11., 11., 12., 12.]])))
    labels = torch.cat((labels, torch.tensor([0])))
    state = sample((proposals, boxes, labels, centers), uncovered_positive=mode)[0]
    assert state["uncovered_objects"] == 2
    assert state["represented_objects"] == 3
    assert len(state["positive"]) + len(state["prototypes"]) == 3
    assert len(state["prototypes"]) == (2 if mode == "mean" else 0)


def test_empty_annotations_leave_every_cell_eligible(scene):
    proposals, _, _, centers = scene
    states = sample((proposals, torch.empty(0, 4), torch.empty(0, dtype=torch.long), centers),
                    uncovered_positive="mean", exclude_own_negatives=True)
    for state in states:
        assert state["negative_pool"].tolist() == list(range(9))
        assert state["excluded_negatives"] == state["uncovered_objects"] == 0
        assert len(state["positive"]) == len(state["prototypes"]) == 0


def test_exclusion_is_class_specific_and_filters_both_negative_selections(scene):
    baseline, excluded = sample(scene), sample(scene, exclude_own_negatives=True)
    assert excluded[0]["excluded_negatives"] == 2
    for key in ("negative_pool", "hard", "easy"):
        assert not bool(torch.isin(excluded[0][key], torch.tensor([0, 1])).any())
        assert torch.equal(excluded[1][key], baseline[1][key])
    assert excluded[1]["excluded_negatives"] == 0
    assert {0, 1}.issubset(set(excluded[1]["negative_pool"].tolist()))


@pytest.mark.parametrize("options", [dict(exclude_own_negatives=True), dict(uncovered_positive="best"),
                                    dict(uncovered_positive="mean"),
                                    dict(uncovered_positive="best", exclude_own_negatives=True),
                                    dict(uncovered_positive="mean", exclude_own_negatives=True)])
def test_spatial_options_preserve_rng_and_eligible_random_anchors(scene, options):
    proposals, boxes, labels, centers = scene
    baseline_rng, spatial_rng = (torch.Generator().manual_seed(41) for _ in range(2))
    for _ in range(3):
        baseline = sample_proposals(proposals, boxes, labels, 2, baseline_rng,
                                    hard_negatives=2, random_negatives=2)
        spatial = sample_proposals(proposals, boxes, labels, 2, spatial_rng,
                                   patch_centers=centers, hard_negatives=2, random_negatives=2, **options)
        assert torch.equal(baseline_rng.get_state(), spatial_rng.get_state())
        for old, new in zip(baseline, spatial):
            eligible = new["negative_pool"][~torch.isin(new["negative_pool"], new["hard"])]
            retained = old["easy"][torch.isin(old["easy"], eligible)]
            assert bool(torch.isin(retained, new["easy"]).all())
            assert new["unnecessary_random_negative_changes"] == 0
            assert not bool(torch.isin(new["positive_sources"], new["negative_pool"]).any())
        # Class 1 has no objects; changing class 0 cannot perturb its random draw.
        assert torch.equal(baseline[1]["easy"], spatial[1]["easy"])


def test_centers_use_top_left_square_padding_and_cache():
    flame = bare_flame()
    centers = flame.patch_centers(10, 30)
    assert centers.data_ptr() == flame.patch_centers(10, 30).data_ptr()
    assert centers.tolist() == [[x, y] for y in (5., 15., 25.) for x in (5., 15., 25.)]
    flame.model.sqrt_num_patches = 2
    assert flame.patch_centers(10, 30).shape == (4, 2)


def test_padding_cells_stay_eligible_at_image_boundary(scene):
    proposals, _, _, _ = scene
    centers = bare_flame().patch_centers(5, 30)
    state = sample((proposals, torch.tensor([[0., 0., 30., 5.]]), torch.tensor([0]), centers),
                   exclude_own_negatives=True)[0]
    # y=5 is the start of padding, not a cell centre inside this image's box.
    assert state["excluded_negatives"] == 0
    assert state["negative_pool"].tolist() == list(range(9))


@pytest.mark.parametrize("options", [dict(uncovered_positive="best"), dict(uncovered_positive="mean"),
                                    dict(exclude_own_negatives=True)])
def test_spatial_options_require_centers_and_support_dimensions(scene, options):
    proposals, boxes, labels, _ = scene
    with pytest.raises(ValueError, match="patch_centers"):
        sample_proposals(proposals, boxes, labels, 2, torch.Generator(), **options)
    with pytest.raises(ValueError, match="height, width"):
        bare_flame().fit_support([(proposals, boxes, labels)], **options)


def test_invalid_mode_and_incomplete_grids_raise(scene):
    with pytest.raises(ValueError, match="uncovered_positive"):
        sample(scene, uncovered_positive="average")
    proposals, boxes, labels, centers = scene
    for count in (8, 4):
        pruned = tuple(t[:count] for t in proposals)
        with pytest.raises(ValueError, match="square|shape"):
            sample_proposals(pruned, boxes, labels, 2, torch.Generator(),
                             patch_centers=centers, exclude_own_negatives=True)
    with pytest.raises(ValueError, match="row-major"):
        sample_proposals(proposals, boxes, labels, 2, torch.Generator(),
                         patch_centers=centers.flip(0), uncovered_positive="best")


@pytest.mark.parametrize("mode", ["best", "mean"])
@pytest.mark.parametrize("exclude", [False, True])
def test_fit_support_keeps_fallback_rows_and_exclusions_through_mining(scene, mode, exclude):
    proposals, boxes, labels, centers = scene
    flame = bare_flame()
    banks = []
    flame.fit = lambda: banks.append([[(x.clone(), y.clone()) for x, y in rows] for rows in flame.examples])
    # Make the excluded rows the hardest candidates on every mining pass.
    flame.scores = lambda features, logits, objectness: -torch.arange(9.)[:, None].expand(-1, 2)
    flame.fit_support([(proposals, boxes, labels, (30, 30))], uncovered_positive=mode,
                      exclude_own_negatives=exclude, mining_rounds=2, hard_negatives=2, random_negatives=2)
    assert len(banks) == 3
    expected = torch.cat((proposals[0][[8]], proposals[0][[1]] if mode == "best"
                          else normalize(proposals[0][[0, 1]].mean(0), dim=0)[None])).half()
    for bank in banks:
        positives = torch.cat([x for x, y in bank[0] if bool((y == 1).all())])
        negatives = torch.cat([x for x, y in bank[0] if bool((y == 0).all())])
        torch.testing.assert_close(positives, expected)
        protected = [0, 1] if exclude or mode == "mean" else [1]
        for excluded in proposals[0][protected].half():
            assert not bool((negatives == excluded).all(1).any())
    assert flame.sampling_stats["uncovered_objects"] == [1, 0]
    assert flame.sampling_stats["excluded_negatives"] == [2 if exclude else 0, 0]
    assert flame.sampling_stats["unnecessary_random_negative_changes"] == [0, 0]
    assert flame.sampling_stats["initial_counts"] == flame.sampling_stats["final_counts"]
    assert flame.sampling_config["uncovered_positive"] == mode
    assert flame.sampling_config["exclude_own_negatives"] is exclude


def test_add_example_uses_image_size_and_appends_mean_prototype(scene):
    proposals, boxes, labels, centers = scene
    flame = bare_flame()
    flame.select_features = lambda embeds, visual: embeds
    flame.proposal_features = lambda images: iter([(proposals[0], proposals[0], *proposals[1:])])
    flame.add_example(Image.new("RGB", (30, 30)), boxes, labels,
                      uncovered_positive="mean", exclude_own_negatives=True)
    positives = torch.cat([x for x, y in flame.examples[0] if bool((y == 1).all())])
    torch.testing.assert_close(positives[1].float(), normalize(proposals[0][[0, 1]].mean(0), dim=0),
                               atol=5e-4, rtol=5e-4)
    assert len(positives) == 2
    assert flame.sampling_config["uncovered_positive"] == "mean"


# Ignore regions: unlabelled or ambiguous objects, by predicted-box IoA.
# Proposals 2-7 predict [26, 0, 29, 2], fully inside this region; 0, 1 and 8 lie outside it.
IGNORE = torch.tensor([[25., 0., 30., 3.]])


@pytest.mark.parametrize("ignore_boxes", [None, torch.empty(0, 4)])
def test_no_ignore_boxes_preserve_original_indices_and_rng_stream(scene, ignore_boxes):
    proposals, boxes, labels, _ = scene
    old_rng, new_rng = (torch.Generator().manual_seed(23) for _ in range(2))
    for _ in range(3):
        expected = legacy_sample(proposals, boxes, labels, old_rng)
        actual = sample_proposals(proposals, boxes, labels, 2, new_rng, hard_negatives=2, random_negatives=2,
                                  ignore_boxes=ignore_boxes)
        for old, new in zip(expected, actual):
            for key in old:
                assert torch.equal(old[key], new[key])
            assert new["ignored_negatives"] == 0
        assert torch.equal(old_rng.get_state(), new_rng.get_state())


def test_ignored_proposals_are_no_negative_for_any_query_and_positives_stay(scene):
    proposals, boxes, labels, _ = scene
    baseline = sample_proposals(proposals, boxes, labels, 2, torch.Generator().manual_seed(7),
                                hard_negatives=2, random_negatives=2)
    ignored = sample_proposals(proposals, boxes, labels, 2, torch.Generator().manual_seed(7),
                               hard_negatives=2, random_negatives=2, ignore_boxes=IGNORE)
    inside = torch.arange(2, 8)
    for c in range(2):
        for key in ("negative_pool", "hard", "easy"):
            assert not bool(torch.isin(ignored[c][key], inside).any())
        assert torch.equal(ignored[c]["positive"], baseline[c]["positive"])
        assert ignored[c]["ignored_negatives"] == int(torch.isin(baseline[c]["negative_pool"], inside).sum())
    # Class 1 has no objects, so only the three proposals outside the region remain negatives.
    assert ignored[1]["negative_pool"].tolist() == [0, 1, 8]


def test_ignore_uses_the_share_of_the_predicted_box_inside_a_region(scene):
    proposals, boxes, labels, _ = scene
    # [26, 0, 29, 2] has 2/3 of its area inside [27, 0, 31, 3]: ignored at IoA 0.5, kept at 0.7.
    region = torch.tensor([[27., 0., 31., 3.]])
    for ioa, expected in ((0.5, 6), (0.7, 0)):
        states = sample_proposals(proposals, boxes, labels, 2, torch.Generator().manual_seed(7),
                                  hard_negatives=2, random_negatives=2, ignore_boxes=region, ignore_ioa=ioa)
        assert states[1]["ignored_negatives"] == expected
    # A proposal covering a small region has low IoA and stays a negative.
    tiny = torch.tensor([[27., 0., 27.5, 0.5]])
    states = sample_proposals(proposals, boxes, labels, 2, torch.Generator().manual_seed(7),
                              hard_negatives=2, random_negatives=2, ignore_boxes=tiny)
    assert states[1]["ignored_negatives"] == 0


def test_ignore_preserves_rng_and_eligible_random_anchors(scene):
    proposals, boxes, labels, _ = scene
    baseline_rng, ignore_rng = (torch.Generator().manual_seed(41) for _ in range(2))
    for _ in range(3):
        baseline = sample_proposals(proposals, boxes, labels, 2, baseline_rng, hard_negatives=2, random_negatives=2)
        ignored = sample_proposals(proposals, boxes, labels, 2, ignore_rng, hard_negatives=2, random_negatives=2,
                                   ignore_boxes=IGNORE)
        assert torch.equal(baseline_rng.get_state(), ignore_rng.get_state())
        for old, new in zip(baseline, ignored):
            eligible = new["negative_pool"][~torch.isin(new["negative_pool"], new["hard"])]
            retained = old["easy"][torch.isin(old["easy"], eligible)]
            assert bool(torch.isin(retained, new["easy"]).all())
            assert new["unnecessary_random_negative_changes"] == 0


def test_invalid_ignore_ioa_raises(scene):
    proposals, boxes, labels, _ = scene
    for ioa in (0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="ignore_ioa"):
            sample_proposals(proposals, boxes, labels, 2, torch.Generator(), ignore_boxes=IGNORE, ignore_ioa=ioa)
    with pytest.raises(ValueError, match="ignore boxes"):
        bare_flame().fit_support([(proposals, boxes, labels, None, IGNORE, "extra")])


def test_fit_support_keeps_ignored_proposals_out_through_mining(scene):
    proposals, boxes, labels, _ = scene
    flame = bare_flame()
    banks = []
    flame.fit = lambda: banks.append([[(x.clone(), y.clone()) for x, y in rows] for rows in flame.examples])
    # Make the ignored rows the hardest candidates on every mining pass.
    flame.scores = lambda features, logits, objectness: torch.isin(torch.arange(9), torch.arange(2, 8)).float()[
        :, None].expand(-1, 2)
    flame.fit_support([(proposals, boxes, labels, None, IGNORE)], mining_rounds=2,
                      hard_negatives=2, random_negatives=2)
    assert len(banks) == 3
    for bank in banks:
        for c in range(2):
            negatives = torch.cat([x for x, y in bank[c] if bool((y == 0).all())])
            for row in proposals[0][2:8].half():
                assert not bool((negatives == row).all(1).any())
    assert flame.sampling_stats["ignored_negatives"][1] == 6
    assert flame.sampling_config["ignore_ioa"] == 0.5


def test_add_example_passes_ignore_boxes(scene):
    proposals, boxes, labels, _ = scene
    flame = bare_flame()
    flame.select_features = lambda embeds, visual: embeds
    flame.proposal_features = lambda images: iter([(proposals[0], proposals[0], *proposals[1:])])
    flame.add_example(Image.new("RGB", (30, 30)), boxes, labels, hard_negatives=2, random_negatives=2,
                      ignore_boxes=IGNORE)
    negatives = torch.cat([x for x, y in flame.examples[1] if bool((y == 0).all())])
    assert len(negatives) == 3  # only proposals 0, 1 and 8 remain for class 1
    for row in proposals[0][2:8].half():
        assert not bool((negatives == row).all(1).any())
