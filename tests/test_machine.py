import pytest

from parseengine import machine, ocr_cpu
from parseengine.engine import WORKER
from parseengine.machine import MB, workers_that_fit


def test_free_memory_is_known_here():
    assert machine.free_memory() > 0


@pytest.mark.parametrize("free, workers", [(None, 8), (32_000, 8), (1000, 3), (200, 1), (0, 1)])
def test_workers_follow_free_memory(monkeypatch, free, workers):
    monkeypatch.setattr(machine, "free_memory", lambda: free if free is None else free * MB)
    assert workers_that_fit(8, WORKER) == workers


@pytest.mark.parametrize("cores, free, readers, processes", [
    (4, 32_000, 4, 4), (8, 32_000, 8, 8), (8, 8_000, 8, 2), (4, 3_000, 4, 1), (4, 1_500, 2, 1), (4, 2_000, 3, 1), (4, 100, 1, 1), (6, 6_000, 6, 1)])
def test_ocr_readers_follow_cores_and_memory(monkeypatch, cores, free, readers, processes):
    pytest.importorskip("openvino")
    monkeypatch.setattr(machine, "cores", lambda: cores)
    monkeypatch.setattr(machine, "free_memory", lambda: free * MB)
    r = ocr_cpu.CpuReaders(16)
    try:
        assert (r.readers, r.processes) == (readers, processes)
    finally:
        r.close()


def test_one_bad_region_does_not_lose_the_others(monkeypatch):
    monkeypatch.setattr(ocr_cpu, "read_region", lambda path, page: 1 // page)
    monkeypatch.setattr(ocr_cpu, "_threads", ocr_cpu.ThreadPoolExecutor(2))
    good, bad, last = ocr_cpu.read_regions([("a", 1), ("a", 0), ("a", 1)], 5)
    assert good == last == 1 and isinstance(bad, ZeroDivisionError)
