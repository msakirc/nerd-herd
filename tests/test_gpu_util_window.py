"""GPU utilization is a windowed median, not one instant NVML reading.

Live 2026-12-15: /image task #2016262 went to cloud with the GPU otherwise
idle (no LLM loaded, nothing in flight, the image task the only ready one).
fatih_hoca's _gpu_idle gate reads snapshot.gpu_utilization_pct, which was a
single NVML sample: desktop apps (browser, dwm, Sunshine) spike it (live
re-samples: 57, 2, 3, 17), so one spike over 20% made the GPU look busy."""
import asyncio
import time

import pytest

from nerd_herd import NerdHerd
from nerd_herd.gpu import GPUCollector


def _fill(col: GPUCollector, values, *, start_age=20.0, step=2.0):
    now = time.time()
    for i, v in enumerate(values):
        col.record_utilization(v, ts=now - start_age + i * step)


def test_median_ignores_desktop_spikes():
    col = GPUCollector()
    _fill(col, [3, 2, 57, 4, 3, 17, 2])
    assert col.utilization_pct(instant=57) == 3


def test_sustained_load_still_reads_busy():
    col = GPUCollector()
    _fill(col, [60, 65, 70, 58, 62])
    assert col.utilization_pct(instant=0) == 62


def test_samples_older_than_the_window_drop_out():
    col = GPUCollector()
    now = time.time()
    for age in (100, 95, 90, 85):
        col.record_utilization(90, ts=now - age)
    _fill(col, [5, 4, 6], start_age=6.0)
    assert col.utilization_pct(instant=90) == 5


def test_too_few_samples_falls_back_to_the_instant_reading():
    """Sampler not running (in-process callers, tests, first seconds after
    sidecar start): the instant reading is all there is."""
    col = GPUCollector()
    _fill(col, [1, 1])
    assert col.utilization_pct(instant=44) == 44


def test_snapshot_reports_the_window_median(monkeypatch):
    from nerd_herd.types import GPUState
    nh = NerdHerd(metrics_port=0)
    monkeypatch.setattr(nh._gpu, "gpu_state",
                        lambda: GPUState(available=True, vram_free_mb=6000,
                                         gpu_utilization_pct=57))
    _fill(nh._gpu, [3, 3, 4, 2, 3])
    assert nh.snapshot().gpu_utilization_pct == 3


@pytest.mark.asyncio
async def test_sampler_loop_feeds_the_window(monkeypatch):
    nh = NerdHerd(metrics_port=0)
    calls = []
    monkeypatch.setattr(nh._gpu, "sample_utilization", lambda: calls.append(1))
    monkeypatch.setattr("nerd_herd.nerd_herd.UTIL_SAMPLE_S", 0.01)
    task = asyncio.create_task(nh._util_sampler_loop())
    await asyncio.sleep(0.08)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) >= 3


@pytest.mark.asyncio
async def test_sampler_loop_survives_a_failed_read(monkeypatch):
    nh = NerdHerd(metrics_port=0)
    calls = []

    def _flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("nvml hiccup")

    monkeypatch.setattr(nh._gpu, "sample_utilization", _flaky)
    monkeypatch.setattr("nerd_herd.nerd_herd.UTIL_SAMPLE_S", 0.01)
    task = asyncio.create_task(nh._util_sampler_loop())
    await asyncio.sleep(0.08)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) >= 3
