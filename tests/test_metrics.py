import torch

from ufno_co2.metrics import MetricAccumulator, dp_metrics, sg_metrics


def test_sg_perfect_prediction(batch):
    _, u, mask = batch
    m = sg_metrics(u, u, mask)
    assert m["mpe"] < 1e-6 and abs(m["r2_plume"] - 1) < 1e-6


def test_sg_constant_offset_gives_known_mpe(batch):
    _, u, mask = batch
    u = u.clamp(0.2, 0.8) * mask              # keep pred + 0.1 inside [0, 1]
    m = sg_metrics(u + 0.1 * mask, u, mask)
    assert abs(m["mpe"] - 10.0) < 1e-3


def test_dp_perfect_prediction(batch):
    _, u, mask = batch
    m = dp_metrics(u, u, mask)
    assert m["mre_over_max"] < 1e-9 and abs(m["r2_field"] - 1) < 1e-6


def test_accumulator_matches_single_batch(batch):
    a, u, mask = batch
    pred = (u + 0.05 * torch.randn_like(u)).clamp(0, 1)
    acc = MetricAccumulator("sg")
    acc.update(pred, u, a, mask)
    pooled = acc.compute()
    single = sg_metrics(pred, u, mask)
    assert abs(pooled["mpe"] - single["mpe"]) < 1e-4
    assert abs(pooled["r2_plume"] - single["r2_plume"]) < 1e-4
    assert pooled["pore_volume_err_last"] >= 0


def test_accumulator_split_in_two_equals_one_pass(batch):
    a, u, mask = batch
    pred = u + 0.05 * torch.randn_like(u)
    one = MetricAccumulator("dp"); one.update(pred, u, a, mask)
    two = MetricAccumulator("dp")
    two.update(pred[:1], u[:1], a[:1], mask[:1]); two.update(pred[1:], u[1:], a[1:], mask[1:])
    for k in ("rel_l2", "mre_over_max", "r2_field"):
        assert abs(one.compute()[k] - two.compute()[k]) < 1e-5
