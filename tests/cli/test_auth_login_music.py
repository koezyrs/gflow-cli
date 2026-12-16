"""`gflow auth login --music` signs in to Flow Music instead of Google Flow."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from gflow_cli.cli import main
from gflow_cli.config import get_settings


def test_auth_login_music_uses_the_flow_music_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    pdir = get_settings().profile_subdir("music")
    pdir.mkdir(parents=True, exist_ok=True)
    login = AsyncMock(return_value=pdir)
    flow_login = AsyncMock(return_value=pdir)
    monkeypatch.setattr("gflow_cli.auth.flow_music.login_flow_music_profile", login)
    monkeypatch.setattr("gflow_cli.auth.login", flow_login)
    result = CliRunner().invoke(
        main,
        ["auth", "login", "--music", "--profile", "music", "--browser", "internal"],
    )
    assert result.exit_code == 0, result.output
    login.assert_awaited_once()
    flow_login.assert_not_awaited()
    login.assert_awaited_once_with(pdir, browser="internal")
    assert "Session saved." in result.output


def test_auth_login_music_skips_the_account_assertion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdir = get_settings().profile_subdir("music")
    pdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        "gflow_cli.auth.flow_music.login_flow_music_profile",
        AsyncMock(return_value=pdir),
    )
    monkeypatch.setattr(
        "gflow_cli.profile_store.read_account_mismatch",
        lambda _p: pytest.fail("account assertion should not run"),
    )
    result = CliRunner().invoke(
        main, ["auth", "login", "--music", "--profile", "music", "--browser", "internal"]
    )
    assert result.exit_code == 0, result.output


def test_auth_login_music_refuses_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = CliRunner().invoke(
        main,
        [
            "auth",
            "login",
            "--music",
            "--profile",
            "music",
            "--account",
            "a@example.com",
        ],
    )
    assert result.exit_code == 2
    assert "--account" in result.output


def test_auth_login_music_reports_typed_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from gflow_cli.errors import AuthMissingError

    async def fail(*_args: Any, **_kwargs: Any) -> Path:
        raise AuthMissingError("no session", remediation_hint="run `gflow auth login --music`")

    monkeypatch.setattr("gflow_cli.auth.flow_music.login_flow_music_profile", fail)
    result = CliRunner().invoke(
        main, ["auth", "login", "--music", "--profile", "music", "--browser", "internal"]
    )
    assert result.exit_code == 8
    assert "run `gflow auth login --music`" in result.output
    assert "Session saved" not in result.output
