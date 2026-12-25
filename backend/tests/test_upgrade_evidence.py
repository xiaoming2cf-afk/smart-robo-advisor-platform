"""Prevent stale or incomplete runs from being counted as current evidence."""
from evaluation.verify_upgrade import _is_current, _performance_passed


START = "2026-01-01T00:00:00Z"
RUNNER = {"returncode": 0, "skipped": False}
CHECKS = dict(cold_start_ok=True, health_p95_ok=True, snapshot_p95_ok=True,
              calendar_p95_ok=True, concurrent_idempotency_ok=True)
REPORT = {"status": "PASS", "started_at": START, "checks": CHECKS}


def test_current_time_requires_an_aware_in_window_stamp():
    assert _is_current({"started_at": "2026-01-01T00:00:00.500+00:00"}, START)
    assert not _is_current({"started_at": "2025-12-31T23:59:59Z"}, START)
    assert not _is_current({"started_at": "2026-01-01T00:00:01"}, START)
    assert not _is_current({"started_at": "9999-12-31T23:59:59Z"}, START)
    assert not _is_current({}, START)


def test_performance_gate_checks_exit_status_time_and_all_metrics():
    assert _performance_passed(RUNNER, REPORT, START)
    for change in ({"returncode": 1}, {"skipped": True}):
        assert not _performance_passed({**RUNNER, **change}, REPORT, START)
    for change in ({"status": "FAIL"}, {"started_at": "2025-12-30T12:00:00Z"},
                   {"checks": {}}, {"checks": {"health_p95_ok": True}},
                   {"checks": {**CHECKS, "cold_start_ok": False}}):
        assert not _performance_passed(RUNNER, {**REPORT, **change}, START)
    assert not _performance_passed(RUNNER, None, START)
