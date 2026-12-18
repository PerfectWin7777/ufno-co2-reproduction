import pytest
import torch

from ufno_co2.data import UFNODataset, compact_inputs, expand_inputs, official_splits, val_only_splits

from conftest import write_official_folder


def _static_in_time(a):
    a[..., :11] = a[:, :, :, :1, :11]
    a[..., 11] = torch.linspace(0, 1, a.shape[3]).view(1, 1, 1, -1)
    return a


def test_compact_round_trip_is_exact():
    a = _static_in_time(torch.rand(3, 5, 7, 4, 12))
    c = compact_inputs(a)
    assert c["static_2d"].shape == (3, 5, 7, 11) and c["time_1d"].shape == (3, 4)
    for i in range(3):
        assert torch.equal(expand_inputs(c["static_2d"][i], c["time_1d"][i]), a[i])


def test_compact_refuses_lossy_input():
    a = _static_in_time(torch.rand(1, 5, 7, 4, 12))
    a[0, 0, 0, 2, 3] += 1.0                  # a "static" channel that changes in time
    with pytest.raises(ValueError):
        compact_inputs(a)
    b = _static_in_time(torch.rand(1, 5, 7, 4, 12))
    b[0, 1, 1, 2, 11] += 1.0                 # time that varies in space
    with pytest.raises(ValueError):
        compact_inputs(b)


def test_dataset_mask_comes_from_kr():
    a = _static_in_time(torch.rand(2, 6, 5, 3, 12))
    a[:, 4:, ..., 0] = 0
    ds = UFNODataset(a, torch.rand(2, 6, 5, 3))
    _, _, mask = ds[0]
    assert mask[4:].sum() == 0 and mask[:4].min() == 1


def test_raw_and_compact_folders_give_identical_samples(tmp_path):
    torch.manual_seed(1)
    raw = write_official_folder(tmp_path / "raw")
    torch.manual_seed(1)
    comp = write_official_folder(tmp_path / "comp", compact=True)
    s_raw, s_comp = official_splits(raw, "sg"), official_splits(comp, "sg")
    assert s_raw.comparable_to_paper and s_comp.comparable_to_paper
    for x, y in zip(s_raw.train[1], s_comp.train[1]):
        assert torch.equal(x, y)


def test_val_only_split_is_flagged_not_comparable():
    ds = UFNODataset(torch.rand(10, 4, 4, 2, 12), torch.rand(10, 4, 4, 2))
    s = val_only_splits(ds)
    assert (len(s.train), len(s.val), len(s.test)) == (8, 1, 1)
    assert not s.comparable_to_paper
    assert not set(s.train.indices) & set(s.test.indices)


def test_pressure_files_use_the_authors_prefix(tmp_path):
    write_official_folder(tmp_path, target="dP")
    s = official_splits(tmp_path, "dp")
    assert len(s.train) == 4 and s.test is not None
