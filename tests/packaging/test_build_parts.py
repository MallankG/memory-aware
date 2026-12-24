"""The parts of the build that need neither a network nor a compiler."""

import importlib
import shutil
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

build: Any = importlib.import_module("build")
bundle: Any = importlib.import_module("bundle")
inventory: Any = importlib.import_module("inventory")
linux: Any = importlib.import_module("linux")
macos: Any = importlib.import_module("macos")
signing: Any = importlib.import_module("signing")


def metadata(**fields: str) -> Message:
    message = Message()
    for name, value in fields.items():
        message[name.replace("_", "-")] = value
    return message


@pytest.mark.parametrize(
    ("fields", "text", "status"),
    [
        ({"License_Expression": "MIT"}, "MIT", "ok"),
        ({"License": "Apache 2.0"}, "Apache-2.0", "ok"),
        ({"Classifier": "License :: OSI Approved :: MIT License"}, "MIT", "ok"),
        ({"License_Expression": "MPL-2.0 AND MIT"}, "MPL-2.0 AND MIT", "review"),
        ({"License_Expression": "GPL-3.0-or-later"}, "GPL-3.0-or-later", "review"),
        ({"Classifier": "License :: OSI Approved :: BSD License"}, "BSD License", "unclear"),
        ({"License": "Permission is granted\nto everybody"}, "Permission is granted", "unclear"),
        ({}, "none given", "missing"),
    ],
)
def test_plt_04_licenses_are_flagged(fields: dict[str, str], text: str, status: str) -> None:
    assert inventory.license_of(metadata(**fields), True) == inventory.License(text, status)


def test_a_missing_license_text_is_flagged() -> None:
    found = inventory.license_of(metadata(License_Expression="MIT"), False)
    assert found.status == "no license text"


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
@pytest.mark.parametrize("target", bundle.TARGETS.values(), ids=bundle.TARGETS)
def test_plt_04_each_system_gets_its_backend(target: Any) -> None:
    system, machine = target.markers
    environment = {"sys_platform": system, "platform_machine": machine}
    names = inventory.locked(bundle.ROOT, target.extra, environment)
    assert ("mlx-metal" in names) == (system == "darwin")
    assert ("llama-cpp-python" in names) == (system != "darwin")
    assert names["fastapi"] and "pytest" not in names


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_a_bundle_that_differs_from_the_lock_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"differs from uv\.lock: .*fastapi"):
        inventory.report(bundle.ROOT, "mlx", ("darwin", "arm64"), tmp_path, cuda=False)


def test_without_identities_nothing_is_signed() -> None:
    for system in signing.VARIABLES:
        assert signing.identities(system, {}) is None
    assert build.package_name("1.0", "macos-arm64", "", "UNSIGNED").endswith("-UNSIGNED")


def test_a_half_configured_signature_is_refused_without_showing_values() -> None:
    names = signing.VARIABLES["darwin"]
    with pytest.raises(signing.SigningProblem) as caught:
        signing.identities("darwin", {names[0]: "private-name"})
    assert names[1] in str(caught.value) and "private-name" not in str(caught.value)
    assert signing.identities("darwin", dict.fromkeys(names, "x")) == ("x", "x", "x")


def test_a_failed_tool_does_not_show_its_arguments() -> None:
    with pytest.raises(bundle.BuildFailed) as caught:
        bundle.run("git", "no-such-command", "private-name")
    assert "private-name" not in str(caught.value)


def test_every_mach_o_file_is_found(tmp_path: Path) -> None:
    (tmp_path / "library.so").write_bytes(b"\xcf\xfa\xed\xfe rest")
    (tmp_path / "script").write_bytes(b"#!/bin/sh")
    assert macos.programs(tmp_path) == [tmp_path / "library.so"]


def test_the_newest_c_library_counts(tmp_path: Path) -> None:
    (tmp_path / "a.so.1").write_bytes(b"GLIBC_2.9\0GLIBC_2.38\0")
    (tmp_path / "b.so").write_bytes(b"GLIBC_2.17\0")
    assert linux.needed_glibc(tmp_path) == "2.38"
