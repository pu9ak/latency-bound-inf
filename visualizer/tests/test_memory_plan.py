from visualizer.memory_plan import blocks, parse


def test_frees_match_by_address_through_in_place_reuse_and_repeated_names():
    g = "0xg"
    events = [
        ("alloc", g, "norm-0", 100, 0, 0, None),  # two tensors share a name
        ("alloc", g, "norm-0", 50, 128, 0, None),
        ("reuse", None, "norm-0", 0, None, None, "Qcur-0"),  # the second writes in place
        ("free", g, "norm-0", 100, 0, 0, None),
        ("free", g, "Qcur-0", 50, 128, 0, None),
        ("alloc", g, "out", 10, 0, 0, None),  # never freed: a graph output
        ("alloc", "0xother", "x", 10, 0, 0, None),  # another buffer
    ]
    rows, steps = blocks(events, g)
    assert steps == 7
    assert rows == [
        ["norm-0", 0, 100, 0, 3],
        ["norm-0 → Qcur-0", 128, 50, 1, 4],
        ["out", 0, 10, 5, None],
    ]


def test_a_log_becomes_plans_with_their_context_and_buffers(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "0.01 I slot   operator(): id  0 | task 5 | cached n_tokens = 1, memory_seq_rm\n"
        "0.02 I ggml_dyn_tallocr_alloc: [talloc=0xa] allocating x (64 bytes) - 0.02 I block 0, "
        "offset 0, chunk 0\n"
        "0.03 I ggml_gallocr_free_node: [talloc=0xa] freeing x at {chunk=0, offset=0} (64 bytes)"
        " - n_free_blocks = 1\n"
        "0.04 I allocdebug_plan: galloc=0xg nodes=3 leafs=1 buffer=0 type=CUDA0 peak=64 "
        "no_alloc=0 talloc=0xa\n"
    )
    [plan] = parse(log)
    assert plan["context"] == "request 5: prompt batch after 1 tokens"
    assert plan["buffers"] == {"0xa": {"type": "CUDA0", "peak": 64}}
    assert blocks(plan["events"], "0xa")[0] == [["x", 0, 64, 0, 1]]
