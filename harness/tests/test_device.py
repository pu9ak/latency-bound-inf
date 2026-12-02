from harness import device


def test_snapshot_keeps_the_boot_sm_mask_and_the_next_boot_one(tmp_path, monkeypatch):
    # The mask sets the SM count and is fixed at boot, so nvpmodel alone does not describe the GPU.
    in_force = tmp_path / "gpu_pg_mask_param"
    in_force.write_text("17353\n")
    monkeypatch.setattr(device, "GPU_PG_MASK", in_force)
    monkeypatch.setattr(device, "GPU_PG_MASK_NEXT_BOOT", tmp_path / "missing")
    snapshot = device.device_snapshot()
    assert snapshot["gpu_pg_mask"] == "17353\n"  # raw text, not parsed
    assert snapshot["gpu_pg_mask_next_boot"] is None  # off a Jetson: missing, not an error
