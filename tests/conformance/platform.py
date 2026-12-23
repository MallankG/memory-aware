"""Subclass PlatformConformance in tests/platforms/<name>/ and provide a `platform` fixture."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import Platform

_SLEEPER = "import time; print('up', flush=True); time.sleep(60)"
_STUBBORN = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('up', flush=True); time.sleep(60)"
)


class PlatformConformance:
    @pytest.fixture
    def platform(self, tmp_path: Path) -> Platform:
        raise NotImplementedError

    def test_pools_are_plausible(self, platform: Platform) -> None:
        pools = platform.pools()
        assert pools and len({p.id for p in pools}) == len(pools)
        for pool in pools:
            assert pool.kind in ("unified", "host")
            assert 0 <= pool.used_by_others < pool.total

    def test_reading_matches_the_pools(self, platform: Platform) -> None:
        totals = {p.id: p.total for p in platform.pools()}
        first, second = platform.read_memory(), platform.read_memory()
        assert second.at >= first.at
        assert first.process_bytes is None or first.process_bytes > 0
        assert set(first.available) <= set(totals)
        for pool, value in first.available.items():
            assert 0 <= value <= totals[pool]

    def test_marks_are_ordered(self, platform: Platform) -> None:
        marks = platform.pressure_marks()
        assert 0 < marks.critical < marks.low < marks.recover < 100

    async def test_pressure_events_match_the_declared_source(self, platform: Platform) -> None:
        events = platform.pressure_events()
        if platform.pressure_source == "estimated":
            with pytest.raises(StopAsyncIteration):
                await anext(events)
            return
        event = await asyncio.wait_for(anext(events), timeout=5)
        assert event.level in PressureLevel

    def test_paths_are_absolute_and_distinct(self, platform: Platform) -> None:
        paths = platform.paths()
        every = [paths.config, paths.data, paths.models, paths.logs]
        assert all(p.is_absolute() for p in every)
        assert len(set(every)) == len(every)

    def test_private_files(self, platform: Platform, tmp_path: Path) -> None:
        target = tmp_path / "new" / "secret"
        platform.write_private(target, b"one")
        platform.write_private(target, b"two")
        assert target.read_bytes() == b"two"
        assert platform.is_private(target)
        assert [p.name for p in target.parent.iterdir()] == ["secret"], "left a temporary file"
        ordinary = tmp_path / "ordinary"
        ordinary.write_bytes(b"x")
        if os.name == "posix":
            ordinary.chmod(0o644)
            assert not platform.is_private(ordinary)

    def test_private_write_refuses_links(self, platform: Platform, tmp_path: Path) -> None:
        victim, link = tmp_path / "victim", tmp_path / "link"
        victim.write_bytes(b"safe")
        try:
            link.symlink_to(victim)
        except OSError:
            pytest.skip("links are not allowed for this user")
        with pytest.raises(PermissionError):
            platform.write_private(link, b"bad")
        assert victim.read_bytes() == b"safe"

    @pytest.mark.parametrize("program", [_SLEEPER, _STUBBORN], ids=["polite", "stubborn"])
    def test_stop_process(self, platform: Platform, program: str) -> None:
        with subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE) as child:
            assert child.stdout is not None
            child.stdout.readline()
            platform.stop_process(child.pid, grace_s=0.5)
            child.wait(timeout=5)
            platform.stop_process(child.pid, grace_s=0.1)  # Already gone.
