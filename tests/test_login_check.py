"""``big5-napari --check-login`` runs the diagnosis instead of a viewer."""

import pytest

from big5_napari import __main__ as entry
from big5_napari import login_check


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    seen: list = []

    def fake_check(scope: list[str] | None = None) -> int:
        seen.append(scope)
        return 7

    monkeypatch.setattr(login_check, "check_login", fake_check)
    return seen


def test_the_flag_runs_the_check_and_returns_its_status(calls: list) -> None:
    assert entry.main(["--check-login"]) == 7
    assert calls == [None]


def test_a_scope_list_is_passed_on(calls: list) -> None:
    entry.main(["--check-login", "--scope=openid,team"])
    assert calls == [["openid", "team"]]


def test_without_siibra_the_check_stops_at_step_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins

    real_import = builtins.__import__

    def no_siibra(name: str, *args, **kwargs):
        if name == "siibra":
            raise ImportError("No module named 'siibra'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_siibra)
    assert login_check.check_login() == 1
    assert "MISSING" in capsys.readouterr().out
