"""Flow Music browser-backed session and sign-in helpers over fakes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gflow_cli.auth import flow_music
from gflow_cli.auth.flow_music import (
    FlowMusicSession,
    decode_session_value,
    discover_anon_key,
    reset_anon_key_cache,
    session_from_cookies,
)
from gflow_cli.errors import ProfileLockedError


@pytest.mark.parametrize(
    "value",
    [
        "base64-%%%%",
        "base64-" + "\u00e9" * 4,
    ],
)
def test_decode_session_value_rejects_undecodable_base64(value: str) -> None:
    assert decode_session_value(value) is None


def test_session_properties_read_numeric_expiry_and_bad_chunk_names() -> None:
    session = FlowMusicSession(data={"expires_at": 123})
    assert session.expires_at == 123.0
    from gflow_cli.auth.flow_music import _encode_cookie_value

    cookies = [
        {
            "name": "sb-sb-auth-token.x",
            "value": _encode_cookie_value({"access_token": "a"}),
            "domain": "www.flowmusic.app",
        },
        {"name": "sb-sb-auth-token.0", "value": "", "domain": "www.flowmusic.app"},
        {"name": "bad", "value": None, "domain": "www.flowmusic.app"},
    ]
    found = session_from_cookies(cookies)
    assert found is not None and found.access_token == "a"


def test_launch_cookies_context_uses_profile_identity_and_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}
    sentinel = object()

    class Chromium:
        def launch_persistent_context(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return sentinel

    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": "chrome"})
    monkeypatch.setattr(flow_music, "get_settings", lambda: SimpleNamespace(browser_proxy=None))
    pw = SimpleNamespace(chromium=Chromium())
    assert flow_music._launch_cookies_context(tmp_path, pw) is sentinel
    assert captured["user_data_dir"] == str(tmp_path)
    assert captured["headless"] is True
    assert captured["channel"] == "chrome"


def test_read_cookies_via_playwright_returns_cookies_and_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gflow_cli.auth import strategies

    class Ctx:
        closed = False

        async def cookies(self) -> list[Any]:
            return [{"name": "n", "value": "v"}]

        async def close(self) -> None:
            self.closed = True

    ctx = Ctx()
    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": None})
    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(flow_music, "_launch_cookies_context", lambda _p, _pw: _async_value(ctx))
    monkeypatch.setattr(strategies, "async_playwright", lambda: _FakePlaywright(ctx))
    cookies = asyncio.run(flow_music._read_cookies_via_playwright(tmp_path))
    assert cookies == [{"name": "n", "value": "v"}]
    assert ctx.closed is True


def test_read_cookies_via_playwright_maps_profile_in_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gflow_cli.auth import strategies

    locked = ProfileLockedError("locked")

    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("in use")

    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": None})
    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(flow_music, "_launch_cookies_context", lambda p, pw: fail(p, pw))
    monkeypatch.setattr(flow_music, "profile_in_use_error", lambda *_a: locked)
    monkeypatch.setattr(strategies, "async_playwright", lambda: _FakePlaywright(object()))
    with pytest.raises(ProfileLockedError):
        asyncio.run(flow_music._read_cookies_via_playwright(tmp_path))

    monkeypatch.setattr(flow_music, "profile_in_use_error", lambda *_a: None)
    with pytest.raises(RuntimeError):
        asyncio.run(flow_music._read_cookies_via_playwright(tmp_path))


def test_run_sync_reraises_worker_errors() -> None:
    async def fail() -> int:
        raise ValueError("boom")

    async def outer() -> None:
        with pytest.raises(ValueError, match="boom"):
            flow_music._run_sync(fail())

    asyncio.run(outer())


def test_decode_jwt_payload_handles_bad_tokens() -> None:
    assert flow_music._decode_jwt_payload("no-dots") == {}
    assert flow_music._decode_jwt_payload("a.%%%.c") == {}
    token = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYW5vbiJ9.signature123"
    assert flow_music._jwt_candidates(token) == [token]
    assert flow_music._jwt_candidates("not-a-jwt") == []


def test_discover_anon_key_skips_a_failed_script_download() -> None:
    import base64 as _b64
    import json as _json

    reset_anon_key_cache()

    def part(role: str) -> str:
        raw = _json.dumps({"role": role}, separators=(",", ":")).encode()
        return _b64.urlsafe_b64encode(raw).decode().rstrip("=")

    anon = f"{part('anon')}.{part('anon')}.signature"
    header = _b64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    anon = f"{header}.{part('anon')}.signature"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(
                200,
                text='<script src="/_next/broken.js"></script><script src="/_next/ok.js"></script>',
            )
        if request.url.path == "/_next/broken.js":
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, text=f'key="{anon}"')

    assert discover_anon_key(httpx.MockTransport(handler)) == anon
    reset_anon_key_cache()


def _async_value(value: Any) -> Any:
    async def answer() -> Any:
        return value

    return answer()


class _FakePlaywright:
    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def start(self) -> Any:
        return self

    async def stop(self) -> None:
        return None


def _settings(tmp_path: Path) -> Any:
    return SimpleNamespace(home=tmp_path, browser_proxy=None, auth_login_timeout=12)


def test_run_flow_music_login_opens_navigates_and_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gflow_cli.auth import strategies

    profile_dir = tmp_path / "profile_music"
    profile_dir.mkdir()
    events: list[str] = []

    class Ctx:
        pages = [object()]

        def on(self, *_args: Any) -> None:
            return None

    class Chromium:
        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            events.append("launch")
            assert kwargs["headless"] is False
            return Ctx()

    class Pw:
        chromium = Chromium()

        async def stop(self) -> None:
            events.append("stop")

    class Starter:
        async def start(self) -> Any:
            return Pw()

    async def navigate(page: Any, ctx: Any, closed: Any, url: str) -> None:
        events.append(f"navigate:{url}")

    async def wait(ctx: Any, page: Any, closed: Any, timeout: int) -> FlowMusicSession:
        events.append(f"wait:{timeout}")
        return FlowMusicSession(data={"access_token": "a"})

    async def close(ctx: Any, pw: Any) -> tuple[BaseException | None, bool]:
        events.append("close")
        return None, True

    monkeypatch.setattr(flow_music, "get_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(flow_music, "_resolve_open_channel", lambda _p, _b: "chrome")
    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": "chrome"})
    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(flow_music, "ensure_profile_hardened", lambda _p: None)
    monkeypatch.setattr(flow_music, "_persist_chrome_strategy", lambda *_a: None)
    monkeypatch.setattr(flow_music, "_attach_close_listener", lambda _ctx: asyncio.Event())
    monkeypatch.setattr(flow_music, "_navigate_initial_page", navigate)
    monkeypatch.setattr(flow_music, "_wait_for_session", wait)
    monkeypatch.setattr(flow_music, "_close_open_session", close)
    monkeypatch.setattr(flow_music, "login_launch_kwargs", lambda *_a, **_k: {"headless": False})
    monkeypatch.setattr(strategies, "async_playwright", lambda: Starter())

    result = asyncio.run(flow_music.run_flow_music_login(profile_dir, browser="chrome"))
    assert result == profile_dir
    assert events == [
        "launch",
        f"navigate:{flow_music.FLOW_MUSIC_SITE}",
        "wait:12",
        "close",
    ]


def test_run_flow_music_login_maps_in_use_and_re_raises_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gflow_cli.auth import strategies

    profile_dir = tmp_path / "profile_music"
    profile_dir.mkdir()
    monkeypatch.setattr(flow_music, "get_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(flow_music, "_resolve_open_channel", lambda _p, _b: None)
    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": None})
    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(flow_music, "ensure_profile_hardened", lambda _p: None)
    monkeypatch.setattr(flow_music, "login_launch_kwargs", lambda *_a, **_k: {"headless": False})

    class Chromium:
        def __init__(self, outcome: Any) -> None:
            self.outcome = outcome

        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            return self.outcome

    class Pw(SimpleNamespace):
        async def stop(self) -> None:
            return None

    class Starter:
        def __init__(self, chromium: Chromium) -> None:
            self.pw = Pw(chromium=chromium)

        async def start(self) -> Any:
            return self.pw

    locked = ProfileLockedError("locked")
    monkeypatch.setattr(flow_music, "profile_in_use_error", lambda *_a: locked)
    monkeypatch.setattr(
        strategies, "async_playwright", lambda: Starter(Chromium(RuntimeError("busy")))
    )
    with pytest.raises(ProfileLockedError):
        asyncio.run(flow_music.run_flow_music_login(profile_dir))

    monkeypatch.setattr(flow_music, "profile_in_use_error", lambda *_a: None)
    with pytest.raises(RuntimeError, match="busy"):
        asyncio.run(flow_music.run_flow_music_login(profile_dir))
    monkeypatch.setattr(
        strategies, "async_playwright", lambda: Starter(Chromium(RuntimeError("other")))
    )
    with pytest.raises(RuntimeError, match="other"):
        asyncio.run(flow_music.run_flow_music_login(profile_dir))

    class Ctx:
        pages: list[Any] = []

        def on(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr(flow_music, "_persist_chrome_strategy", lambda *_a: None)
    monkeypatch.setattr(flow_music, "_attach_close_listener", lambda _ctx: asyncio.Event())
    page = SimpleNamespace(is_closed=lambda: False)

    class CtxWithPage(Ctx):
        pages = [page]

    async def navigate(page: Any, ctx: Any, closed: Any, url: str) -> None:
        raise asyncio.CancelledError()

    async def close(_ctx: Any, _pw: Any) -> tuple[BaseException | None, bool]:
        return None, True

    monkeypatch.setattr(flow_music, "_navigate_initial_page", navigate)
    monkeypatch.setattr(flow_music, "_close_open_session", close)
    monkeypatch.setattr(strategies, "async_playwright", lambda: Starter(Chromium(CtxWithPage())))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(flow_music.run_flow_music_login(profile_dir))


def test_run_flow_music_login_raises_teardown_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gflow_cli.auth import strategies

    profile_dir = tmp_path / "profile_music"
    profile_dir.mkdir()

    class Ctx:
        pages = [object()]

        def on(self, *_args: Any) -> None:
            return None

    class Chromium:
        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            return Ctx()

    class Starter:
        async def start(self) -> Any:
            return SimpleNamespace(chromium=Chromium())

    async def navigate(*_args: Any) -> None:
        return None

    async def wait(*_args: Any) -> FlowMusicSession:
        return FlowMusicSession(data={"access_token": "a"})

    async def close(_ctx: Any, _pw: Any) -> tuple[BaseException | None, bool]:
        return KeyboardInterrupt(), True

    monkeypatch.setattr(flow_music, "get_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(flow_music, "_resolve_open_channel", lambda _p, _b: None)
    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": None})
    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(flow_music, "ensure_profile_hardened", lambda _p: None)
    monkeypatch.setattr(flow_music, "_persist_chrome_strategy", lambda *_a: None)
    monkeypatch.setattr(flow_music, "_attach_close_listener", lambda _ctx: asyncio.Event())
    monkeypatch.setattr(flow_music, "_navigate_initial_page", navigate)
    monkeypatch.setattr(flow_music, "_wait_for_session", wait)
    monkeypatch.setattr(flow_music, "_close_open_session", close)
    monkeypatch.setattr(flow_music, "login_launch_kwargs", lambda *_a, **_k: {"headless": False})
    monkeypatch.setattr(strategies, "async_playwright", lambda: Starter())
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(flow_music.run_flow_music_login(profile_dir))
