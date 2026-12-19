from collections import Counter

import numpy as np
import pytest
import torch

from soz_transfer.io import load_source, save_source
from soz_transfer.models import MGCN
from soz_transfer.training import predict_zero_shot, predict_members
from soz_transfer.training.common import crossvaldsplit, inner_splits
from soz_transfer.training.finetune import fit_member, choose
from soz_transfer.training.masks import enumerate_masks, build_mask


def test_mask_enumeration():
    specs = enumerate_masks()
    assert len({s.id for s in specs}) == len(specs) == 604
    assert Counter(s.family for s in specs) == {
        'module_combinations': 31, 'random_subsets': 54, 'column_blocks': 2,
        'projection_features': 254, 'input_features': 255, 'matched_features': 8}
    assert sum(s.full for s in specs) == 1
    assert next(s for s in specs if s.full).trainable_parameters == 5090
    model = MGCN()
    for spec in specs:
        masks = build_mask(spec, model, 2)
        assert sum(int(m.sum()) for m in masks.values()) == spec.trainable_parameters
    feature = next(s for s in specs if s.id == 'X_P_raw_005')
    mask = build_mask(feature, model, 0)
    expected = torch.zeros((32, 40), dtype=torch.bool)
    expected[:, [0, 2]] = True
    assert torch.equal(mask['proj.weight'], expected)
    assert not mask['proj.bias'].any()
    random = next(s for s in specs if s.family == 'random_subsets')
    assert not torch.equal(build_mask(random, model, 0)['W1.weight'], build_mask(random, model, 1)['W1.weight'])


@pytest.mark.parametrize('family', ['module_combinations', 'random_subsets', 'column_blocks',
                                   'projection_features', 'input_features', 'matched_features'])
def test_masked_training_freezes_coordinates(source, cohorts, family):
    spec = next(s for s in enumerate_masks() if s.family == family)
    data = cohorts[1].channels(slice(None))
    train = data['pid'] != 1
    member = source['members'][0]
    before = {k: v.clone() for k, v in member['state'].items()}
    predictions, state, masks = fit_member(member, spec, 0, data, train, ~train, 0.003, [1, 2])
    changed = 0
    for name, initial in before.items():
        assert torch.equal(state[name][~masks[name]], initial[~masks[name]])
        assert torch.equal(member['state'][name], initial)
        changed += int((state[name] != initial).sum())
    assert changed > 0
    restored = dict(source, members=[dict(member, state=state)])
    np.testing.assert_array_equal(predict_zero_shot(restored, cohorts[1].channels(~train)), predictions[2])


def test_source_folds_and_serialization(source, cohorts, tmp_path):
    d1, target, _ = cohorts
    positions = crossvaldsplit(len(d1.patients), 5, 42)
    assert len(positions) == len(source['members']) == 5
    assert sorted(p for m in source['members'] for p in m['val_patients']) == list(d1.patients)
    for i, member in enumerate(source['members']):
        assert member['val_patients'] == d1.patients[positions[i]].tolist()
        assert not set(member['train_patients']) & set(member['val_patients'])
        train = np.isin(d1.pid, member['train_patients'])
        np.testing.assert_array_equal(member['mean'].numpy(), d1.x[train].mean(0).astype(np.float32))
        np.testing.assert_array_equal(member['std'].numpy(), (d1.x[train].std(0) + 1e-10).astype(np.float32))
    path = tmp_path / 'source.pt'
    save_source(source, path)
    loaded = load_source(path)
    predictions = predict_members(source, target.channels(slice(None)))
    np.testing.assert_array_equal(predict_zero_shot(loaded, target.channels(slice(None))), predictions.mean(0))
    torch.load(path, weights_only=True)
    for train, val in inner_splits(target.patients, 42):
        assert not set(train) & set(val)
        assert sorted(list(train) + list(val)) == list(target.patients)


def test_selection_tie_break_order():
    specs = enumerate_masks()
    first, second = specs[0], specs[1]
    full = next(s for s in specs if s.full)
    def row(spec, lr, epochs, score):
        return {'spec_id': spec.id, 'lr': lr, 'scores': [{'epochs': epochs, 'inner_score': score}]}
    rows = [row(second, .0001, 1, .5), row(first, .003, 20, .5 - 5e-9),
            row(first, .001, 5, .5 - 5e-9), row(first, .0001, 5, .5 - 5e-9), row(full, .001, 2, .7)]
    selected = choose(rows, specs, False)
    assert (selected['spec_id'], selected['epochs'], selected['lr']) == (first.id, 5, .0001)
    assert choose(rows, specs, True)['spec_id'] == full.id
    a = next(s for s in specs if s.id == 'X_P_raw_001')
    b = next(s for s in specs if s.id == 'X_P_raw_002')
    assert choose([row(b, .001, 5, .5), row(a, .001, 5, .5)], specs, False)['spec_id'] == a.id


def test_parallel_selection_matches_sequential(source, cohorts):
    from soz_transfer.training.finetune import select
    specs = enumerate_masks()
    subset = [specs[2], next(s for s in specs if s.full)]
    target = cohorts[1]
    adapt = target.channels(target.pid != 1)
    sequential = select(adapt, source, subset, [.001], [1], 42)
    parallel = select(adapt, source, subset, [.001], [1], 42, workers=2)
    assert sequential == parallel
