"""install.sh and uninstall.sh on Linux, with a stand-in for the bundled Python."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from engine_app import __version__

SCRIPTS = Path(__file__).parents[2] / "packaging"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux scripts")


class Package:
    def __init__(self, root: Path) -> None:
        self.root = root / "a package"
        self.home = root / "a home"
        self.home.mkdir()
        program = self.root / "engine"
        (program / "python" / "bin").mkdir(parents=True)
        (program / "bin").mkdir()
        python = program / "python" / "bin" / "python3.12"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        shutil.copy(SCRIPTS / "posix" / "engine", program / "bin")
        shutil.copy(SCRIPTS / "posix" / "uninstall.sh", program)
        shutil.copy(SCRIPTS / "common" / "user_data.py", program)
        shutil.copy(SCRIPTS / "linux" / "install.sh", self.root)
        (program / "build-info.json").write_text("{}")
        self.needs_glibc("2.17")
        self.installed = self.home / ".local" / "lib" / "memory-aware-engine"
        self.command = self.home / ".local" / "bin" / "engine"
        self.models = self.home / ".local" / "share" / "memory-aware-engine" / "models"

    def needs_glibc(self, version: str) -> None:
        (self.root / "glibc-version").write_text(f"{version}\n")

    def run(self, script: Path, *options: str) -> subprocess.CompletedProcess[str]:
        clean = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")}
        return subprocess.run(
            [script, *options],
            env=clean | {"HOME": str(self.home)},
            cwd=self.home,
            capture_output=True,
            text=True,
        )

    def install(self) -> subprocess.CompletedProcess[str]:
        return self.run(self.root / "install.sh")


@pytest.fixture
def package(tmp_path: Path) -> Package:
    if "avx2" not in Path("/proc/cpuinfo").read_text():
        pytest.skip("this processor has no AVX2")
    return Package(tmp_path)


def test_plt_04_install_upgrade_and_remove(package: Package) -> None:
    done = package.install()
    assert done.returncode == 0, done.stderr
    assert package.run(package.command, "version").stdout.strip() == __version__

    package.models.mkdir(parents=True)
    (package.installed / "old-file").touch()
    assert package.install().returncode == 0
    assert not (package.installed / "old-file").exists()

    done = package.run(package.installed / "uninstall.sh")
    assert done.returncode == 0 and str(package.models) in done.stdout
    assert not package.installed.exists() and not package.command.is_symlink()
    assert package.models.exists()


def test_plt_04_models_are_deleted_only_when_asked(package: Package) -> None:
    package.install()
    package.models.mkdir(parents=True)
    keys = package.models.parent / "keys.json"
    keys.touch()
    wrong = package.run(package.installed / "uninstall.sh", "--delete-model")
    assert wrong.returncode != 0 and package.installed.exists()
    assert package.run(package.installed / "uninstall.sh", "--delete-models").returncode == 0
    assert not package.models.exists() and keys.exists()


def test_files_of_others_are_never_replaced(package: Package) -> None:
    package.installed.mkdir(parents=True)
    assert "not an installed engine" in package.install().stderr
    package.installed.rmdir()
    package.command.write_text("another program")
    assert "Another program" in package.install().stderr
    assert package.command.read_text() == "another program"


def test_a_program_that_does_not_start_leaves_the_old_one(package: Package) -> None:
    package.install()
    (package.root / "engine" / "python" / "bin" / "python3.12").write_text("#!/bin/sh\nexit 1\n")
    assert package.install().returncode != 0
    assert package.run(package.command, "version").returncode == 0
    assert not package.installed.with_name("memory-aware-engine.new").exists()


def test_an_old_system_is_refused(package: Package) -> None:
    package.needs_glibc("2.999")
    assert "needs glibc 2.999" in package.install().stderr
    assert not package.installed.exists()


def test_files_in_the_current_folder_are_not_loaded(package: Package) -> None:
    package.install()
    (package.home / "engine_app").mkdir()
    (package.home / "engine_app" / "__init__.py").write_text("raise SystemExit('loaded')")
    (package.home / "json.py").write_text("raise SystemExit('loaded')")
    assert package.run(package.command, "version").stdout.strip() == __version__
