import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from config.private_platform import PrivatePlatform

from engine_app.config import private_files
from engine_app.config.errors import SettingsError
from engine_app.config.secret_text import KEY_PREFIX
from engine_app.config.settings import (
    ENV_PREFIX,
    KEYS,
    ModelChoice,
    has_budget,
    load_models,
    load_settings,
    save_settings,
    settings_path,
)
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import MIB, PoolCapacity
from engine_app.contracts.requests import IntakeLimits, Limits, Settings

POOLS = [PoolCapacity("unified", "unified", 16384 * MIB)]
KEY = KEY_PREFIX + "Zq7" * 14
PRD_EXAMPLE = """\
model = "coder"
port = 9000
budget = "auto"          # or whole MiB

[limits]
max_active = 8
max_groups = 3
queue_requests = 32

[queue_timeout_s]
interactive = 30
normal = 120
background = 1800
"""


@pytest.fixture
def platform(tmp_path: Path) -> PrivatePlatform:
    return PrivatePlatform(tmp_path / "root")


def write(platform: PrivatePlatform, text: str) -> Path:
    path = settings_path(platform)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def load(path: Path, environ: dict[str, str] | None = None, **overrides: object) -> Settings:
    return load_settings(path, POOLS, environ=environ or {}, overrides=overrides)


def test_the_example_in_the_prd_equals_the_defaults(platform: PrivatePlatform) -> None:
    assert load(write(platform, PRD_EXAMPLE)) == Settings(model="coder")


def test_a_missing_file_means_defaults(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    assert load(path, model="coder") == Settings(model="coder")
    with pytest.raises(SettingsError, match="No model"):
        load(path)
    assert not path.parent.exists()


def test_each_source_overrides_the_one_before(platform: PrivatePlatform) -> None:
    path = write(platform, 'model = "a"\nport = 1\nbudget = 2048\n[limits]\nmax_active = 2\n')
    assert load(path).port == 1
    environ = {f"{ENV_PREFIX}PORT": "2", f"{ENV_PREFIX}LIMITS__MAX_ACTIVE": "3"}
    from_env = load(path, environ)
    assert (from_env.port, from_env.limits.max_active, from_env.model) == (2, 3, "a")
    final = load_settings(
        path,
        POOLS,
        environ=environ,
        overrides={"port": 4, "model": None, "limits.max_active": "5", "budget": "3000"},
    )
    assert (final.port, final.model, final.limits.max_active) == (4, "a", 5)
    assert final.budget_mib == {"unified": 3000}


def test_all_tables_are_read(platform: PrivatePlatform) -> None:
    path = write(
        platform,
        'model="a"\nshutdown_grace_s=2.5\nbudget={unified=2048}\n[intake]\nbody_bytes=100\n'
        "[queue_timeout_s]\nnormal=1.5\n",
    )
    found = load(path)
    assert found.shutdown_grace_s == 2.5 and found.budget_mib == {"unified": 2048}
    assert found.intake == IntakeLimits(body_bytes=100)
    assert found.limits.queue_timeout_s == {
        **Limits().queue_timeout_s,
        ServiceClass.NORMAL: 1.5,
    }


def test_every_setting_has_a_variable(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    for name in KEYS:
        value = "a" if name == "model" else "2048"
        if name.endswith("_percent"):
            value = "50"
        if name == "limits.constrained_chunk_tokens":
            value = "64"
        load(path, {ENV_PREFIX + name.upper().replace(".", "__"): value}, model="a")


def test_a_budget_per_pool_in_the_environment(platform: PrivatePlatform) -> None:
    variable = {f"{ENV_PREFIX}BUDGET": "unified = 4096"}
    assert load(settings_path(platform), variable, model="a").budget_mib == {"unified": 4096}


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("prot = 1", "prot"),
        ("[limits]\nmax_activ = 1", "limits.max_activ"),
        ("[limits]\nqueue_timeout_s = 1", "limits.queue_timeout_s"),
        ("[intake]\nbody = 1", "intake.body"),
        ("[queue_timeout_s]\nurgent = 1", "queue_timeout_s.urgent"),
        ("[limit]\nmax_active = 1", "limit"),
        ('"limits.max_active" = 1', "limits.max_active"),
    ],
)
def test_unknown_keys_are_named(platform: PrivatePlatform, text: str, name: str) -> None:
    with pytest.raises(SettingsError, match=f"unknown setting '{name}'"):
        load(write(platform, text), model="a")


def test_unknown_names_elsewhere_are_errors(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    with pytest.raises(SettingsError, match=f"{ENV_PREFIX}PROT"):
        load(path, {f"{ENV_PREFIX}PROT": "1"}, model="a")
    with pytest.raises(SettingsError, match="prot"):
        load(path, model="a", prot=1)
    load(path, {"ENGINE_PRESSURE_HELPER": "x", "PORT": "x"}, model="a")


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("port = 0", "port"),
        ("port = 65536", "port"),
        ("port = true", "port"),
        ('port = "9000"', "port"),
        ("port = 9000.0", "port"),
        ("model = 3", "model"),
        ('model = ""', "model"),
        ("limits = 3", "limits"),
        ("[limits]\nmax_active = 0", "limits.max_active"),
        ("[limits]\nmax_padding_percent = 101", "limits.max_padding_percent"),
        ("[limits]\nchunk_tokens = 32", "limits.constrained_chunk_tokens"),
        ("[queue_timeout_s]\nnormal = 0", "queue_timeout_s.normal"),
        ("[queue_timeout_s]\nnormal = nan", "queue_timeout_s.normal"),
        ("shutdown_grace_s = inf", "shutdown_grace_s"),
        ("budget = 1.5", "budget"),
        ('budget = "lots"', "budget"),
        ("budget = {}", "budget"),
        ('budget = {unified = "auto"}', "budget"),
        ("budget = 100", "budget.*1,024 to 12,288 MiB"),
        ("budget = {gpu = 2048}", "budget.*unified"),
    ],
)
def test_wrong_values_name_the_setting(platform: PrivatePlatform, text: str, name: str) -> None:
    with pytest.raises(SettingsError, match=name):
        load(write(platform, text), {f"{ENV_PREFIX}MODEL": "a"} if "model" not in text else {})


@pytest.mark.parametrize(
    "text", ["port = ", "port = 1\nport = 2", "[limits]\n[limits]", "= 1", "port = 1 zebra"]
)
def test_broken_files_are_refused_without_quoting_them(
    platform: PrivatePlatform, text: str
) -> None:
    with pytest.raises(SettingsError, match="not valid TOML") as caught:
        load(write(platform, text), model="a")
    assert "zebra" not in str(caught.value) and str(platform.root) not in str(caught.value)


def test_text_that_is_not_utf8(platform: PrivatePlatform) -> None:
    path = write(platform, "")
    path.write_bytes(b"model = '\xff'")
    with pytest.raises(SettingsError, match="UTF-8"):
        load(path)
    path.write_bytes(b"\xef\xbb\xbfmodel = 'a'\r\n")  # As some Windows editors save it.
    assert load(path).model == "a"


@pytest.mark.parametrize(
    "text",
    [f'model = "{KEY}"', f'api_key = "{KEY}"', f"{KEY} = 1", f"# {KEY}", f'x = "Bearer {KEY}"'],
)
def test_sec_03_a_key_in_the_file_is_refused_and_not_repeated(
    platform: PrivatePlatform, text: str
) -> None:
    with pytest.raises(SettingsError, match=r"line 1 .*Secrets are never stored") as caught:
        load(write(platform, text), model="a")
    assert KEY[4:] not in str(caught.value)


def test_sec_03_keys_are_refused_from_every_source(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    attempts: list[tuple[dict[str, str], dict[str, object]]] = [
        ({f"{ENV_PREFIX}MODEL": KEY}, {}),
        ({f"{ENV_PREFIX}API_KEY": "short"}, {}),
        ({}, {"model": KEY}),
        ({}, {KEY: 1}),
    ]
    for environ, overrides in attempts:
        with pytest.raises(SettingsError, match="Secrets are never stored") as caught:
            load_settings(path, POOLS, environ=environ, overrides=overrides)
        assert KEY[4:] not in str(caught.value) and "short" not in str(caught.value)
    with pytest.raises(SettingsError, match="Secrets are never stored"):
        save_settings(platform, path, {"model": KEY}, POOLS)
    assert not path.exists()


def test_saving_keeps_comments_and_the_rest(platform: PrivatePlatform) -> None:
    path = write(platform, "# My notes\n" + PRD_EXAMPLE)
    save_settings(
        platform, path, {"limits.max_active": 4, "budget": 4096, "intake.body_bytes": 99}, POOLS
    )
    text = path.read_text()
    assert "# My notes" in text and "# or whole MiB" in text and "max_groups = 3" in text
    found = load(path)
    assert (found.limits.max_active, found.intake.body_bytes) == (4, 99)
    assert found.budget_mib == {"unified": 4096}
    assert platform.is_private(path)


def test_a_budget_can_change_its_form(platform: PrivatePlatform) -> None:
    path = write(platform, 'model="a"\n[limits]\nmax_active=2\n[budget]\nunified=2048\n')
    for budget, expected in [
        (3000, {"unified": 3000}),
        ({"unified": 4000}, {"unified": 4000}),
        ("auto", None),
        (5000, {"unified": 5000}),
        (None, None),
    ]:
        save_settings(platform, path, {"budget": budget}, POOLS)
        assert load(path).budget_mib == expected
        assert load(path).limits.max_active == 2


def test_a_refused_save_changes_nothing(platform: PrivatePlatform) -> None:
    path = write(platform, PRD_EXAMPLE)
    for changes in (
        {"port": 0},
        {"nothing": None},
        {"budget": 1},
        {"port": 5, "limits.chunk_tokens": 8},
    ):
        with pytest.raises(SettingsError):
            save_settings(platform, path, changes, POOLS)
    assert path.read_text() == PRD_EXAMPLE


def test_a_failed_write_keeps_the_old_file(
    platform: PrivatePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(platform, PRD_EXAMPLE)

    def full(*_: object) -> None:
        raise OSError(28, "disk full", str(path))

    monkeypatch.setattr(platform, "write_private", full)
    with pytest.raises(SettingsError, match="cannot be written") as caught:
        save_settings(platform, path, {"port": 5}, POOLS)
    assert str(path) not in str(caught.value) and path.read_text() == PRD_EXAMPLE


def test_simultaneous_saves_lose_nothing(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    changes = {
        "port": 1,
        "limits.max_active": 2,
        "limits.max_groups": 3,
        "limits.queue_requests": 4,
        "intake.body_bytes": 5,
        "intake.stream_events": 6,
    }
    with ThreadPoolExecutor(len(changes)) as pool:
        for done in [
            pool.submit(save_settings, platform, path, {k: v}, POOLS) for k, v in changes.items()
        ]:
            done.result()
    found = load(path, model="a")
    assert (found.port, found.limits.max_active, found.limits.max_groups) == (1, 2, 3)
    assert found.limits.queue_requests == 4
    assert (found.intake.body_bytes, found.intake.stream_events) == (5, 6)


def test_a_lock_that_is_held_times_out(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    with private_files.locked(platform, path), ThreadPoolExecutor(1) as pool:

        def wait() -> None:
            with private_files.locked(platform, path, timeout_s=0.05):
                pass

        with pytest.raises(TimeoutError):
            pool.submit(wait).result()


def test_new_files_and_folders_are_private(platform: PrivatePlatform) -> None:
    path = settings_path(platform)
    save_settings(platform, path, {"port": 5}, POOLS)
    assert platform.is_private(path) and platform.is_private(path.parent)
    if sys.platform != "win32":
        for file in path.parent.iterdir():
            assert file.stat().st_mode & 0o077 == 0


def test_a_linked_file_is_not_replaced(platform: PrivatePlatform, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.toml"
    target.write_text("port = 1\n")
    path = settings_path(platform)
    path.parent.mkdir(parents=True)
    try:
        os.symlink(target, path)
    except OSError:  # Windows needs a special right to make links.
        pytest.skip("this account may not make links")
    with pytest.raises(SettingsError, match="not a link"):
        save_settings(platform, path, {"port": 2}, POOLS)
    assert target.read_text() == "port = 1\n"


SEVERAL = """\
[[models]]
alias = "coder"
weight = 3

[[models]]
alias = "small"
"""
CHOSEN = (ModelChoice("coder", 3), ModelChoice("small", 1))


def test_several_models_with_weights(platform: PrivatePlatform) -> None:
    path = write(platform, SEVERAL)
    assert load_models(path, environ={}) == CHOSEN
    assert load(path).model == "coder"
    empty = write(platform, "")
    assert load_models(empty, environ={ENV_PREFIX + "MODELS": "coder=3, small"}) == CHOSEN
    assert load_models(write(platform, 'model = "coder"\n'), environ={}) == (ModelChoice("coder"),)


def test_a_stronger_source_replaces_one_model_or_several(platform: PrivatePlatform) -> None:
    path = write(platform, SEVERAL)
    one = {ENV_PREFIX + "MODEL": "other"}
    assert load_models(path, environ=one) == (ModelChoice("other"),)
    assert load_models(path, environ={}, overrides={"model": "small"}) == (ModelChoice("small"),)
    several = {ENV_PREFIX + "MODELS": "coder=3,small=1"}
    assert load_models(write(platform, 'model = "x"\n'), environ=several) == CHOSEN


@pytest.mark.parametrize(
    ("text", "part"),
    [
        ('model = "a"\nmodels = [{alias = "b"}]', "not both"),
        ("models = []", "1 to 5"),
        ('models = ["coder"]', "table"),
        ('models = [{alias = "a", share = 1}]', "models.share"),
        ("models = [{weight = 1}]", "alias"),
        ('models = [{alias = "a", weight = 0}]', "models.weight"),
        ('models = [{alias = "a", weight = "2"}]', "models.weight"),
        ('models = [{alias = "a"}, {alias = "a"}]', "twice"),
        ("models = [" + ",".join(f'{{alias = "m{n}"}}' for n in range(6)) + "]", "1 to 5"),
    ],
)
def test_wrong_lists_of_models(platform: PrivatePlatform, text: str, part: str) -> None:
    with pytest.raises(SettingsError, match=part):
        load_models(write(platform, text), environ={})


def test_sec_03_a_key_in_the_list_of_models_is_not_repeated(platform: PrivatePlatform) -> None:
    path = write(platform, f'models = [{{alias = "{KEY}"}}]')
    with pytest.raises(SettingsError) as caught:
        load_models(path, environ={})
    assert KEY not in str(caught.value)


def test_the_list_of_models_is_not_saved(platform: PrivatePlatform) -> None:
    path = write(platform, SEVERAL)
    with pytest.raises(SettingsError, match="only be changed in"):
        save_settings(platform, path, {"models": [{"alias": "x"}]}, POOLS)
    assert path.read_text() == SEVERAL


def test_whether_a_budget_was_chosen_is_known_without_the_pools(platform: PrivatePlatform) -> None:
    table = write(platform, '[budget]\n"gpu:0" = 4000\n')
    assert has_budget(table, environ={})
    assert not has_budget(table, environ={}, overrides={"budget": "auto"})
    for text, expected in (("", False), ('budget = "auto"', False), ("budget = 4000", True)):
        assert has_budget(write(platform, text), environ={}) is expected
