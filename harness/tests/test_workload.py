"""The stacks' workloads: what they send, what a valid reply is, and the functional checks.

No hardware. The controller's boundary test lives here too: the controller reaches
engines only through ServingEngine and the workload, never by their classes.
"""

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import config as config_module
from harness import controller, workload
from harness.engines.base import Reply
from harness.engines.dummy import DummyEngine, SleepDistribution

CONFIGS = Path(__file__).parents[2] / "configs"


def reply(**fields) -> Reply:
    """A timed Stack A-like reply unless a field says otherwise."""
    base = {
        "t_first_token": 1.0,
        "t_last_token": 2.0,
        "text": "keep",
        "n_prompt_tokens": 1,
        "n_output_tokens": 1,
        "engine_prompt_ms": None,
        "engine_decode_ms": None,
    }
    return Reply(**(base | fields))


def stack_a(labels=("keep", "drop"), max_tokens=4) -> workload.StackAInputs:
    return workload.StackAInputs(["t"], [None], "m", "q", {}, labels=labels, max_tokens=max_tokens)


def stack_b(**fields) -> workload.StackBInputs:
    return workload.StackBInputs(["s"], [None], "m", "q", {}, **fields)


@pytest.mark.parametrize(
    "text,labels,ok",
    [
        (" keep ", ("keep", "drop"), True),
        ("KEEP", ("keep", "drop"), False),  # case-sensitive, as the probe now is too
        ("", ("keep", "drop"), False),
        ("keep drop", ("keep", "drop"), False),
        ("anything", (), True),  # no labels configured: any non-empty answer
    ],
)
def test_label_rule(text, labels, ok):
    assert (workload.label_problem(text, labels) is None) is ok


def test_stack_a_reports_a_bad_label_before_a_missing_timestamp():
    problem = stack_a().reply_problem(reply(text="cloud", t_last_token=None), None)
    assert problem.startswith("invalid label")


def test_stack_a_refuses_too_many_tokens_and_accepts_a_good_reply():
    assert stack_a(max_tokens=4).reply_problem(reply(n_output_tokens=5), None) == (
        "invalid output token count"
    )
    assert stack_a().reply_problem(reply(), None) is None


def test_an_untimed_reply_is_never_usable():
    assert stack_a().reply_problem(reply(t_last_token=None), None) == "missing reply timestamp"
    assert stack_b().reply_problem(reply(t_last_token=None), None) == "missing reply timestamp"


def test_stack_b_counts_the_queue_chunk_first():
    problem = stack_b().reply_problem(reply(n_actions=3, actions=np.zeros((3, 6))), 50)
    assert problem == "wrong action count"


def test_stack_b_accepts_a_finite_chunk_and_refuses_the_rest():
    good = reply(n_actions=4, actions=np.zeros((4, 6)))
    assert stack_b().reply_problem(good, None) is None
    bad = {
        "non-finite action": reply(n_actions=4, actions=np.full((4, 6), np.inf)),
        "expected a numeric 2D action chunk": reply(n_actions=4, actions=np.zeros(4)),
        "action count mismatch": reply(n_actions=4, actions=np.zeros((3, 6))),
    }
    for problem, r in bad.items():
        assert stack_b().reply_problem(r, None) == problem


def test_frames_wrap_over_the_bodies_unless_the_input_is_an_episode():
    wrapping = workload.Inputs(["a", "b"], ["x", "y"], "m", "q", {})
    assert wrapping.body(3) == "y"
    episode = workload.Inputs(["a", "b"], ["x", "y"], "m", "q", {}, episode=True)
    assert episode.body(1) == "y"
    with pytest.raises(ValueError, match="exhausted at index 2"):
        episode.body(2)


def run_of(records, control_ticks=(), frames_emitted=None):
    """The fields functional_problems reads, without a whole MailboxRun."""
    return SimpleNamespace(
        records=records,
        control_ticks=list(control_ticks),
        frames_emitted=len(records) if frames_emitted is None else frames_emitted,
    )


def record(req_id, outcome="ok", n_actions=50, control_tick=None):
    return SimpleNamespace(
        req_id=req_id, outcome=outcome, n_actions=n_actions, control_tick=control_tick
    )


def control_cell(frames=150):
    """The shipped replay cell (chunk 50, dim 6), with its frame count set."""
    cfg = config_module.load(CONFIGS / "stack_b_replay.toml")
    return replace(cfg.cells[0], frames=frames)


def test_functional_problems_pass_on_a_full_control_run():
    cell = control_cell(frames=3)
    records = [record(0), record(1, control_tick=2), record(2, control_tick=3)]
    ticks = [
        {"tick": 1, "request": 0, "command": [0.0] * 6},
        {"tick": 2, "request": 0, "command": [0.0] * 6},
        {"tick": 3, "request": 1, "command": [0.0] * 6},
    ]
    assert workload.functional_problems(run_of(records, ticks), cell) == []


def test_functional_problems_name_each_failed_check():
    cell = control_cell()
    run = run_of([record(0, outcome="error", n_actions=None)], control_ticks=[])
    problems = workload.functional_problems(run, cell)
    assert "the first request did not succeed" in problems
    assert "no request succeeded" in problems
    assert any(p.startswith("0 control ticks") for p in problems)


def test_functional_problems_need_request_ids_in_order():
    cell = control_cell(frames=1)
    run = run_of([record(1), record(0)], frames_emitted=2)
    assert "request ids are not 0..n-1, each exactly once, in order" in (
        workload.functional_problems(run, cell)
    )


def test_a_dummy_engine_declares_the_policy_shapes_it_is_given():
    settings = config_module.PolicyConfig(
        name="p", type="t", checkpoint="c", cameras={"top": (3, 8, 8)}, state_dim=7
    )
    inputs = DummyEngine(SleepDistribution("constant", 0.0, 0.0, 0)).policy_inputs(settings)
    assert inputs.cameras == {"top": (3, 8, 8)} and inputs.state_dim == 7
    assert inputs.quant == "n/a" and inputs.manifest == {}


def test_the_controller_reaches_engines_only_through_the_protocol():
    """Review finding 5: no concrete engine is imported by the controller."""
    tree = ast.parse(Path(controller.__file__).read_text())
    modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    concrete = {m for m in modules if m.startswith("harness.engines.")} - {"harness.engines.base"}
    assert concrete == set()
