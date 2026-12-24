"""Runs the platform checks inside a real container with a memory limit.

No image is downloaded. The container starts from an empty one and sees this machine's
libraries, Python and checkout read-only, so the test needs a container runtime but no network.
"""

import io
import os
import shutil
import subprocess
import sys
import tarfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
CHECKS = Path(__file__).with_name("in_container.py")
LIMIT = 4 * 1024**3


def docker(*args: str, data: bytes | None = None, timeout: float = 60) -> tuple[int, str]:
    done = subprocess.run(
        ["docker", *args],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return done.returncode, done.stdout.decode(errors="replace")


def missing_runtime() -> str | None:
    if sys.platform != "linux":
        return "needs Linux"
    if shutil.which("docker") is None:
        return "docker is not installed"
    code, _ = docker("info")
    return "the docker daemon is not reachable" if code else None


@pytest.fixture(scope="module")
def image() -> Iterator[str]:
    if reason := missing_runtime():
        if sys.platform == "linux" and os.environ.get("GITHUB_ACTIONS"):
            pytest.fail(f"CI must run this check, but {reason}")
        pytest.skip(reason)
    empty = io.BytesIO()
    tarfile.open(fileobj=empty, mode="w").close()
    name = f"engine-empty-{uuid.uuid4().hex[:12]}"
    code, output = docker("import", "-", name, data=empty.getvalue())
    assert code == 0, output
    yield name
    docker("image", "rm", "--force", name)


def read_only_folders() -> list[Path]:
    """Libraries of the system, Python itself, the environment and this checkout."""
    system = [p for p in map(Path, ("/usr", "/lib", "/lib64", "/bin")) if p.exists()]
    # The environment names Python by a path that can be a link to a versioned folder.
    python = {Path(sys.base_prefix), Path(sys.base_prefix).resolve()}
    own = {ROOT, Path(sys.prefix), *python}
    return system + sorted(p for p in own if not p.is_relative_to("/usr"))


@pytest.mark.parametrize("namespace", ["private", "host"])
def test_plt_01_and_03_in_a_4_gib_container(image: str, namespace: str) -> None:
    name = f"engine-test-{uuid.uuid4().hex[:12]}"
    options = [f"--volume={folder}:{folder}:ro" for folder in read_only_folders()]
    try:
        code, output = docker(
            "run",
            f"--name={name}",
            f"--memory={LIMIT}",
            f"--cgroupns={namespace}",
            "--network=none",
            "--tmpfs=/tmp",
            "--volume=/cache",
            f"--env=ENGINE_TEST_LIMIT={LIMIT}",
            "--env=HOME=/tmp/home",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            f"--workdir={ROOT}",
            *options,
            image,
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-rs",
            str(CHECKS),
            timeout=180,
        )
    finally:
        docker("rm", "--force", "--volumes", name)
    print(output)
    assert code == 0, output
    assert "skipped" not in output, output
