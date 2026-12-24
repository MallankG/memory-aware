import os
from collections.abc import Callable
from pathlib import Path

import pytest
from catalog.support import CONTENT, GGUF, Hub, local, model

from engine_app.catalog import CatalogError, Installed, ModelCatalog, store
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.requests import Catalog


@pytest.fixture
def catalog(hub: Hub, tmp_path: Path) -> ModelCatalog:
    catalog = ModelCatalog(tmp_path / "models", [model()], local(hub.server_port))
    catalog.pull("tiny", "mlx")
    hub.requests.clear()
    return catalog


def not_loadable(catalog: Catalog, alias: str = "tiny", backend: str = "mlx") -> str:
    with pytest.raises(ApiError) as caught:
        catalog.resolve(alias, backend)
    assert caught.value.code is ErrorCode.MODEL_NOT_FOUND
    return caught.value.message


def test_mod_01_resolve_uses_no_network(catalog: ModelCatalog, hub: Hub, tmp_path: Path) -> None:
    def refuse(url: str, headers: object) -> None:
        raise AssertionError("network used")

    offline: Catalog = ModelCatalog(tmp_path / "models", [model()], refuse)  # type: ignore[arg-type]
    assert offline.resolve("tiny", "mlx").path.is_dir()
    assert "engine pull tiny" in not_loadable(offline, backend="llamacpp")
    assert hub.requests == []


def test_mod_01_looking_creates_nothing(tmp_path: Path) -> None:
    catalog = ModelCatalog(tmp_path / "models", [model()])
    not_loadable(catalog)
    assert catalog.installed() == [] and catalog.remove("tiny") == []
    assert list(tmp_path.iterdir()) == []


def test_mod_02_the_same_alias_gives_each_backend_its_files(catalog: ModelCatalog) -> None:
    ref = catalog.pull("tiny", "llamacpp")
    assert ref.path.read_bytes() == GGUF["tiny-q4.gguf"]
    assert catalog.resolve("tiny", "mlx").path.is_dir()


def test_mod_02_other_names_share_one_copy(catalog: ModelCatalog) -> None:
    ref, other = catalog.resolve("tiny", "mlx"), catalog.resolve("small", "mlx")
    assert (ref.path, ref.alias, other.alias) == (other.path, "tiny", "small")
    assert catalog.profile("small").max_output_tokens == 7


def test_mod_02_unknown_names_are_not_found(catalog: ModelCatalog) -> None:
    for alias in ("other", "", "../tiny", "TINY", "tiny.mlx"):
        not_loadable(catalog, alias)
        for call in (catalog.profile, catalog.remove):
            with pytest.raises(ApiError):
                call(alias)
    not_loadable(catalog, backend="../mlx")


def rewrite(path: Path) -> None:
    """Same size, other content, later modification time."""
    before = path.stat()
    path.write_bytes(bytes(before.st_size))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**10))


def shorten(path: Path) -> None:
    before = path.stat()
    os.truncate(path, before.st_size - 1)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


CHANGES: dict[str, Callable[[Path], object]] = {
    "rewritten": lambda folder: rewrite(folder / "model.safetensors"),
    "truncated": lambda folder: shorten(folder / "model.safetensors"),
    "missing": lambda folder: (folder / "config.json").unlink(),
    "extra": lambda folder: (folder / "model-2.safetensors").write_bytes(b"x"),
    "no manifest": lambda folder: (folder / store.MANIFEST).unlink(),
    "bad manifest": lambda folder: (folder / store.MANIFEST).write_text("[" * 100_000),
    "other manifest": lambda folder: (folder / store.MANIFEST).write_text("{}"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_mod_01_changed_copy_is_refused_and_repaired(
    catalog: ModelCatalog, hub: Hub, change: str
) -> None:
    folder = catalog.resolve("tiny", "mlx").path
    CHANGES[change](folder)
    assert "changed" in not_loadable(catalog)
    assert not catalog.installed()[0].ready
    catalog.pull("tiny", "mlx")
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.name != store.MANIFEST} == CONTENT
    damaged = {"rewritten": ["model.safetensors"], "truncated": ["model.safetensors"]}
    damaged["missing"] = ["config.json"]
    assert [name for name, _ in hub.requests] == damaged.get(change, [])


def test_mod_01_pull_finds_damage_that_resolve_cannot_see(catalog: ModelCatalog, hub: Hub) -> None:
    """The documented limit: same size and same modification time."""
    weights = catalog.resolve("tiny", "mlx").path / "model.safetensors"
    before = weights.stat()
    weights.write_bytes(bytes(before.st_size))
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    catalog.resolve("tiny", "mlx")
    catalog.pull("tiny", "mlx")
    assert weights.read_bytes() == CONTENT["model.safetensors"]


def test_mod_01_files_of_the_file_manager_do_no_harm(catalog: ModelCatalog) -> None:
    folder = catalog.resolve("tiny", "mlx").path
    (folder / ".DS_Store").write_bytes(b"x")
    assert catalog.resolve("tiny", "mlx").path == folder


def test_mod_01_new_revision_replaces_the_old_copy(
    catalog: ModelCatalog, hub: Hub, tmp_path: Path
) -> None:
    content = {"config.json": b"new", "tokenizer.json": CONTENT["tokenizer.json"]}
    hub.content.update(content)
    newer = ModelCatalog(tmp_path / "models", [model("b" * 40, content)], local(hub.server_port))
    not_loadable(newer)
    ref = newer.pull("tiny", "mlx")
    assert ref.revision == "b" * 40
    assert {p.name for p in ref.path.iterdir()} == {*content, store.MANIFEST}
    assert [name for name, _ in hub.requests] == ["config.json"]


def test_mod_01_remove_deletes_only_its_own_model(catalog: ModelCatalog, tmp_path: Path) -> None:
    catalog.pull("tiny", "llamacpp")
    (tmp_path / "models" / "mine.txt").write_text("keep")
    assert catalog.remove("small", "mlx") == ["mlx"]
    assert catalog.installed() == [Installed("tiny", "llamacpp", 2000, True)]
    assert catalog.remove("tiny") == ["llamacpp"]
    assert catalog.remove("tiny") == []
    assert (tmp_path / "models" / "mine.txt").read_text() == "keep"


def test_mod_01_remove_deletes_an_unfinished_download(hub: Hub, tmp_path: Path) -> None:
    catalog = ModelCatalog(tmp_path / "models", [model()], local(hub.server_port))
    hub.cut_after["model.safetensors"] = 2**21
    with pytest.raises(CatalogError):
        catalog.pull("tiny", "mlx")
    assert catalog.remove("tiny") == ["mlx"]
    assert list((tmp_path / "models").rglob("model.safetensors*")) == []


@pytest.mark.parametrize("place", ["tiny.mlx", ".work", ".work/tiny.mlx.partial"])
def test_mod_01_links_are_refused(hub: Hub, tmp_path: Path, place: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    for name, data in CONTENT.items():
        (outside / name).write_bytes(data)
    before = sorted(outside.iterdir())
    link = tmp_path / "models" / place
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    catalog = ModelCatalog(tmp_path / "models", [model()], local(hub.server_port))
    not_loadable(catalog)
    with pytest.raises(CatalogError, match="link"):
        catalog.pull("tiny", "mlx")
    if place != ".work":
        with pytest.raises(CatalogError, match="link"):
            catalog.remove("tiny")
    assert link.is_symlink() and sorted(outside.iterdir()) == before


def test_mod_01_linked_files_are_never_used(catalog: ModelCatalog, tmp_path: Path) -> None:
    folder = catalog.resolve("tiny", "mlx").path
    outside = tmp_path / "outside.json"
    (folder / "config.json").rename(outside)
    (folder / "config.json").symlink_to(outside)
    not_loadable(catalog)
    catalog.pull("tiny", "mlx")
    assert not (folder / "config.json").is_symlink()
    (folder / "extra").symlink_to(outside)
    assert catalog.remove("tiny") == ["mlx"]
    assert outside.read_bytes() == CONTENT["config.json"]
