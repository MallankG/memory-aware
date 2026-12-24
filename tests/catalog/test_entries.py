import dataclasses

import pytest
from catalog.support import CONTENT, artifact

from engine_app.catalog import CatalogFile, ModelEntry, builtin_models, default_backend
from engine_app.catalog.entries import parse_models
from engine_app.contracts.requests import ModelProfile

MIB = 1024 * 1024
# PRD section 7: MLX revision, GGUF revision, weights in MiB.
PRD = {
    "coder-1.5b": (
        "b3252a2f97102b1fb1571fec2c9b27219a8536be",
        "f86cb2c1fa58255f8052cc32aeede1b7482d4361",
        828,
        1066,
    ),
    "coder-7b": (
        "019cc73c45c770444708a6dd8690c66243cc5c80",
        "13fb94bfda8c8cf22497dc57b78f391a9acb426a",
        4086,
        4466,
    ),
    "coder-14b": (
        "29efdbab55a161237ab1e432a3abaf6c7ae2b477",
        "d0a692ef765eefbf2fabb130b3cb2e8917e3d225",
        7925,
        8572,
    ),
}


def test_mod_02_builtin_catalog_matches_the_prd() -> None:
    models = {m.alias: m for m in builtin_models()}
    assert models.keys() == PRD.keys()
    assert models["coder-7b"].other_names == ("coder",)
    for alias, (mlx, gguf, mlx_mib, gguf_mib) in PRD.items():
        artifacts = models[alias].artifacts
        assert artifacts["mlx"].revision == mlx
        assert artifacts["llamacpp"].revision == gguf
        weights = sum(f.size for f in artifacts["mlx"].files if f.name.endswith(".safetensors"))
        assert round(weights / MIB) == mlx_mib
        assert round(artifacts["llamacpp"].size / MIB) == gguf_mib
        assert {a.license for a in artifacts.values()} == {"Apache-2.0"}


def test_mod_02_mlx_files_hold_what_the_backend_loads() -> None:
    for entry in builtin_models():
        names = {f.name for f in entry.artifacts["mlx"].files}
        assert {"config.json", "tokenizer.json", "tokenizer_config.json"} <= names


@pytest.mark.parametrize(
    ("system", "backend"), [("darwin", "mlx"), ("win32", "llamacpp"), ("linux", "llamacpp")]
)
def test_mod_02_each_system_has_a_backend(system: str, backend: str) -> None:
    assert default_backend(system) == backend


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../config.json",
        "/etc/passwd",
        "a/b",
        "a\\b",
        "..\\b",
        "C:\\b",
        "C:b",
        "\\\\host\\share",
        "file:stream",
        ".engine-manifest.json",
        "name.",
        "name ",
        "name\n",
        "a\0b",
        "NUL",
        "con.json",
        "COM1.gguf",
        "config.json.part",
        "config.json.PART",
    ],
)
def test_mod_01_unsafe_file_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError):
        CatalogFile(name, 1, "0" * 64)


@pytest.mark.parametrize("alias", ["../x", "a/b", "C:", "..", "Upper", "nul"])
def test_mod_01_unsafe_aliases_are_refused(alias: str) -> None:
    with pytest.raises(ValueError):
        ModelEntry(alias, "", ModelProfile(), {})


def test_mod_01_catalog_mistakes_are_refused() -> None:
    good = artifact(CONTENT, "mlx")
    for change in (
        {"revision": "main"},
        {"repository": "../../other"},
        {"files": ()},
        {"files": (CatalogFile("a", 1, "0" * 64), CatalogFile("A", 1, "0" * 64))},
        {"entry": "not-there"},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(good, **change)  # type: ignore[arg-type]
    for size, digest in ((0, "0" * 64), (1, "0" * 63), (1, "")):
        with pytest.raises(ValueError):
            CatalogFile("a", size, digest)


def test_mod_01_two_models_cannot_share_an_alias() -> None:
    text = """
[[models]]
alias = "one"
title = ""
max_output_tokens = 1
default_output_tokens = 1
temperature = 0.0
top_p = 1.0
artifacts = {}
"""
    assert parse_models(text)[0].alias == "one"
    with pytest.raises(ValueError, match="share"):
        parse_models(text + text)
