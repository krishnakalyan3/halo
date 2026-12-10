#!/usr/bin/env python
"""``device_total_bytes``, which the lazy loaders' size check compares a rank's share with: a CUDA device's total
memory, never its free memory, at the index this process gives it; None off CUDA."""

from types import SimpleNamespace

import pytest
import torch

from halo import hardware


@pytest.fixture
def fake_cuda(monkeypatch) -> list[int]:
    """Two visible devices of 80 and 140 GiB, 1 GiB free on each; records the indices asked for."""
    asked: list[int] = []
    totals = {0: 80 * 2**30, 1: 140 * 2**30}

    def properties(device):
        asked.append(torch.device(device).index)
        return SimpleNamespace(total_memory=totals[torch.device(device).index])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**30, totals[torch.device(device).index]))
    return asked


def test_a_cuda_device_reports_its_total_memory_not_its_free_memory(fake_cuda):
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30


def test_the_index_is_the_one_this_process_sees(fake_cuda, monkeypatch):
    """Under ``CUDA_VISIBLE_DEVICES`` remapping ``cuda:1`` is this process's second visible device, physical 5 here."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30
    assert fake_cuda == [1]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_device_off_cuda_has_no_total(fake_cuda, device):
    assert hardware.device_total_bytes(device) is None
    assert not fake_cuda


def test_no_cuda_has_no_total(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.device_total_bytes("cuda:0") is None
    assert not fake_cuda


@pytest.mark.parametrize("v1", [False, True])
def test_process_memory_observes_remaining_parent_quota(monkeypatch, tmp_path, v1):
    proc = tmp_path / "memberships"
    root = tmp_path / "controllers"
    root.mkdir()
    proc.write_text("3:memory:/outer/inner\n2:cpu:/other\n" if v1 else "0::/outer/inner\n")
    outer = root / "memory" / "outer" if v1 else root / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    limit, usage = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
    (outer / limit).write_text("8000")
    (outer / usage).write_text("7400")
    (inner / limit).write_text("4000")
    (inner / usage).write_text("1000")
    monkeypatch.setattr(hardware, "available_host_ram_bytes", lambda: 10000)
    monkeypatch.setattr(hardware, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(hardware, "_PROC_SELF_CGROUP", str(proc))
    assert hardware.available_process_ram_bytes() == 600
    (outer / usage).unlink()
    assert hardware.available_process_ram_bytes() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
