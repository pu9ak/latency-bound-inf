"""The S1 and S2 (Gate 3) run configs keep the #20 run rules and fit a 12-SM boot."""

from pathlib import Path

from harness import config as config_module

CONFIGS = Path(__file__).parents[2] / "configs"
THOR_12SM_BOOT = 12
SM_CHUNK = 2


def test_s1_is_alone_then_two_neighbours_under_both_kinds_of_sharing():
    config = config_module.load(CONFIGS / "s1_12sm.toml")
    shapes = {(c.tenants, c.load, c.sharing) for c in config.cells}
    assert shapes == {
        (1, "none", "timeslice"),
        *{
            (3, load, sharing)
            for load in ("saturating", "bursty")
            for sharing in ("timeslice", "mps-partitioned")
        },
    }
    # One period for every cell, so the cells differ only in the neighbours.
    assert {(c.cadence_s, c.frames, c.placement) for c in config.cells} == {(10.0, 60, "container")}
    assert config.harness.memory_clock_interval_s > 0  # the clock is not pinned


def test_s1_partitions_fit_a_12_sm_boot():
    config = config_module.load(CONFIGS / "s1_12sm.toml")
    partitioned = [c for c in config.cells if c.sharing == "mps-partitioned"]
    assert partitioned
    for cell in partitioned:
        assert sum(cell.sms_per_tenant) <= THOR_12SM_BOOT, cell.id
        assert all(sms % SM_CHUNK == 0 for sms in cell.sms_per_tenant), cell.id


def test_gate3_runs_the_four_periods_alone():
    config = config_module.load(CONFIGS / "s2_gate3_12sm.toml")
    assert sorted(c.cadence_s for c in config.cells) == [1.5, 2.0, 5.0, 20.0]
    for cell in config.cells:
        assert (cell.tenants, cell.sharing, cell.frames) == (1, "timeslice", 60), cell.id
    assert config.harness.memory_clock_interval_s > 0
