"""Flow Music session storage, bearer renewal and sign-in helpers."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gflow_cli.auth import flow_music
from gflow_cli.auth.flow_music import (
    FlowMusicSession,
    build_session_cookies,
    decode_session_value,
    discover_anon_key,
    load_flow_music_session,
    login_flow_music_profile,
    normalize_cookie,
    refresh_flow_music_session,
    reset_anon_key_cache,
    session_from_cookies,
    write_flow_music_session,
)
from gflow_cli.errors import (
    AuthLoginTimeoutError,
    AuthMissingError,
    ConfigurationError,
    NetworkError,
    RateLimitError,
    SecurityError,
    TransportTimeoutError,
    WireFormatError,
)


def _jwt(role: str) -> str:
    def part(value: dict[str, str]) -> str:
        raw = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{part({'alg': 'HS256'})}.{part({'role': role})}.signature123"


def _encoded(data: Any) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode()
    return "base64-" + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def test_decode_session_value_accepts_base64_json_and_token_arrays() -> None:
    assert decode_session_value(_encoded({"access_token": "a"})) == {"access_token": "a"}
    assert decode_session_value(json.dumps({"access_token": "b"})) == {"access_token": "b"}
    assert decode_session_value(json.dumps(["c", "r"])) == {
        "access_token": "c",
        "refresh_token": "r",
    }
    assert decode_session_value(json.dumps(["c"])) == {"access_token": "c"}
    assert decode_session_value(json.dumps([1, 2])) is None
    assert decode_session_value("base64-%%%") is None
    assert decode_session_value("not json") is None
    assert decode_session_value(json.dumps({"no": "token"})) is None


def test_normalize_cookie_handles_dicts_and_cookie_objects() -> None:
    from_dict = normalize_cookie(
        {
            "name": "sb-sb-auth-token.0",
            "value": "v",
            "domain": ".flowmusic.app",
            "path": "/",
            "expires": 123.0,
            "httpOnly": True,
            "secure": True,
            "sameSite": "Strict",
        }
    )
    assert from_dict == {
        "name": "sb-sb-auth-token.0",
        "value": "v",
        "domain": ".flowmusic.app",
        "path": "/",
        "expires": 123.0,
        "httpOnly": True,
        "secure": True,
        "sameSite": "Strict",
    }

    class Cookie:
        name = "sb-sb-auth-token.1"
        value = "w"
        domain = "www.flowmusic.app"
        expires = None
        path = None
        _rest = {"HttpOnly": True, "SameSite": "None"}

    assert normalize_cookie(Cookie()) == {
        "name": "sb-sb-auth-token.1",
        "value": "w",
        "domain": "www.flowmusic.app",
        "path": "/",
        "expires": -1.0,
        "httpOnly": True,
        "secure": False,
        "sameSite": "None",
    }
    assert normalize_cookie({}) is None
    assert normalize_cookie({"name": "x", "value": None, "domain": "d"}) is None
    assert normalize_cookie({"name": "x", "value": "v", "domain": 3}) is None


def test_session_from_cookies_joins_chunks_in_order() -> None:
    data = {"access_token": "a", "refresh_token": "r", "padding": "x" * 4000}
    base = {
        "name": "sb-sb-auth-token.0",
        "domain": "www.flowmusic.app",
        "path": "/",
        "expires": -1.0,
        "httpOnly": False,
        "secure": False,
        "sameSite": "Lax",
    }
    chunks = build_session_cookies(data, base)
    assert len(chunks) == 2
    keys = ("name", "value", "domain", "path", "expires", "httpOnly", "secure", "sameSite")
    cookie = {k: chunks[0][k] for k in keys}
    session = session_from_cookies(
        [
            {"name": "unrelated", "value": "x", "domain": "www.flowmusic.app"},
            {"name": "sb-sb-auth-token.0", "value": "x", "domain": "elsewhere.test"},
            dict(chunks[1]),
            cookie,
        ]
    )
    assert session is not None
    assert session.access_token == "a"
    assert session.refresh_token == "r"
    assert session.expires_at is None
    assert len(session.chunks) == 2
    assert "refresh_token" not in repr(session)

    bad = [{"name": "sb-sb-auth-token.0", "value": "not-json", "domain": "www.flowmusic.app"}]
    assert session_from_cookies(bad) is None


def test_session_properties_ignore_wrong_types() -> None:
    session = FlowMusicSession(data={"access_token": 1, "refresh_token": None, "expires_at": True})
    assert session.access_token == ""
    assert session.refresh_token == ""
    assert session.expires_at is None


def test_build_session_cookies_creates_numbered_chunks() -> None:
    chunks = build_session_cookies(
        {"access_token": "x" * 4000},
        {
            "name": "sb-sb-auth-token.1",
            "domain": "www.flowmusic.app",
            "path": "/",
            "expires": 10.0,
            "httpOnly": False,
            "secure": False,
            "sameSite": "Lax",
        },
    )
    assert [c["name"] for c in chunks] == ["sb-sb-auth-token.0", "sb-sb-auth-token.1"]
    assert all(c["domain"] == "www.flowmusic.app" for c in chunks)
    assert chunks[0]["value"].startswith("base64-")


def test_read_cookie_file_returns_session_from_browser_cookie3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cookies_file = tmp_path / "Cookies"
    cookies_file.write_bytes(b"")
    monkeypatch.setattr(flow_music, "get_cookies_path", lambda _p: cookies_file)

    class CookieError(Exception):
        pass

    class FakeBrowserCookie3:
        BrowserCookieError = CookieError

        def __init__(self, result: Any = None, error: Exception | None = None) -> None:
            self.result = result
            self.error = error

        def chrome(self, **kwargs: Any) -> list[Any]:
            assert kwargs["cookie_file"] == cookies_file
            if self.error is not None:
                raise self.error
            return self.result

    cookies = [
        {
            "name": "sb-sb-auth-token.0",
            "value": _encoded({"access_token": "a", "refresh_token": "r"}),
            "domain": "www.flowmusic.app",
        }
    ]
    monkeypatch.setattr(flow_music, "_browser_cookie3", lambda: FakeBrowserCookie3(cookies))
    found = flow_music._read_cookie_file(tmp_path)
    assert found is not None and found.access_token == "a"

    monkeypatch.setattr(
        flow_music,
        "_browser_cookie3",
        lambda: FakeBrowserCookie3(error=CookieError("locked")),
    )
    with pytest.raises(PermissionError):
        flow_music._read_cookie_file(tmp_path)

    monkeypatch.setattr(
        flow_music, "_browser_cookie3", lambda: FakeBrowserCookie3(error=RuntimeError("dpapi"))
    )
    with pytest.raises(PermissionError):
        flow_music._read_cookie_file(tmp_path)

    monkeypatch.setattr(
        flow_music, "_browser_cookie3", lambda: FakeBrowserCookie3(error=RuntimeError("other"))
    )
    with pytest.raises(RuntimeError):
        flow_music._read_cookie_file(tmp_path)

    monkeypatch.setattr(
        flow_music, "_browser_cookie3", lambda: FakeBrowserCookie3(error=KeyError("no key"))
    )
    with pytest.raises(PermissionError):
        flow_music._read_cookie_file(tmp_path)


def test_read_cookie_file_returns_none_without_a_cookie_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing(_p: Path) -> Path:
        raise FileNotFoundError("none")

    monkeypatch.setattr(flow_music, "get_cookies_path", missing)
    assert flow_music._read_cookie_file(tmp_path) is None


def test_load_flow_music_session_uses_cookie_file_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert load_flow_music_session(tmp_path / "missing") is None
    session = FlowMusicSession(data={"access_token": "a"})
    monkeypatch.setattr(flow_music, "_read_cookie_file", lambda _p: session)
    assert load_flow_music_session(tmp_path) is session


def test_load_flow_music_session_falls_back_to_playwright(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def deny(_p: Path) -> Any:
        calls.append("file")
        raise PermissionError("locked")

    async def cookies(_p: Path) -> list[dict[str, Any]]:
        calls.append("browser")
        return [
            {
                "name": "sb-sb-auth-token.0",
                "value": _encoded({"access_token": "b"}),
                "domain": "www.flowmusic.app",
            }
        ]

    monkeypatch.setattr(flow_music, "_read_cookie_file", deny)
    monkeypatch.setattr(flow_music, "_read_cookies_via_playwright", cookies)
    found = load_flow_music_session(tmp_path)
    assert found is not None and found.access_token == "b"
    assert calls == ["file", "browser"]

    async def no_browser(_p: Path) -> list[Any]:
        raise FileNotFoundError("no browser")

    monkeypatch.setattr(flow_music, "_read_cookies_via_playwright", no_browser)
    assert load_flow_music_session(tmp_path) is None


def test_load_flow_music_session_returns_none_when_no_cookie_is_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def no_cookies(_p: Path) -> list[Any]:
        return []

    monkeypatch.setattr(flow_music, "_read_cookie_file", lambda _p: None)
    monkeypatch.setattr(flow_music, "_read_cookies_via_playwright", no_cookies)
    assert load_flow_music_session(tmp_path) is None


def test_run_sync_works_inside_a_running_event_loop() -> None:
    async def answer() -> int:
        return 42

    async def outer() -> int:
        return flow_music._run_sync(answer())

    assert asyncio.run(outer()) == 42


class _FakeContext:
    def __init__(self, cookies: list[dict[str, Any]]) -> None:
        self.cookies_data = cookies
        self.cleared: list[tuple[str, str]] = []
        self.added: list[dict[str, Any]] = []
        self.closed = False

    async def cookies(self) -> list[dict[str, Any]]:
        return self.cookies_data

    async def clear_cookies(self, *, name: str, domain: str) -> None:
        self.cleared.append((name, domain))

    async def add_cookies(self, cookies: list[dict[str, Any]]) -> None:
        self.added = cookies

    async def close(self) -> None:
        self.closed = True


class _FakePlaywright:
    def __init__(self, ctx: _FakeContext) -> None:
        self.ctx = ctx

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    @property
    def chromium(self) -> Any:
        raise AssertionError("not used")

    async def start(self) -> Any:
        return self

    async def stop(self) -> None:
        return None


def _patch_browser_write(monkeypatch: pytest.MonkeyPatch, ctx: _FakeContext) -> list[Promise]:
    from gflow_cli.auth import strategies

    monkeypatch.setattr(flow_music, "launch_browser_identity", lambda _p: {"channel": None})
    monkeypatch.setattr(flow_music, "_launch_cookies_context", lambda _p, _pw: _async_value(ctx))

    monkeypatch.setattr(flow_music, "ensure_profile_engine_compatible", lambda *_a, **_k: None)
    monkeypatch.setattr(strategies, "async_playwright", lambda: _FakePlaywright(ctx))
    return []


Promise = Any


def _async_value(value: Any) -> Any:
    async def answer() -> Any:
        return value

    return answer()


def test_write_flow_music_session_replaces_old_cookie_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _FakeContext(
        [
            {
                "name": "sb-sb-auth-token.0",
                "value": "old",
                "domain": "www.flowmusic.app",
                "path": "/",
            },
            {
                "name": "sb-sb-auth-token.1",
                "value": "old2",
                "domain": "www.flowmusic.app",
                "path": "/",
            },
            {"name": "other", "value": "x", "domain": "www.flowmusic.app", "path": "/"},
        ]
    )
    _patch_browser_write(monkeypatch, ctx)
    write_flow_music_session(tmp_path, {"access_token": "new", "expires_at": 1})
    assert ctx.cleared == [
        ("sb-sb-auth-token.0", "www.flowmusic.app"),
        ("sb-sb-auth-token.1", "www.flowmusic.app"),
    ]
    assert [c["name"] for c in ctx.added] == ["sb-sb-auth-token.0"]
    assert ctx.closed is True


def test_write_flow_music_session_requires_an_existing_cookie(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _FakeContext([{"name": "other", "value": "x", "domain": "www.flowmusic.app"}])
    _patch_browser_write(monkeypatch, ctx)
    with pytest.raises(AuthMissingError):
        write_flow_music_session(tmp_path, {"access_token": "new"})


def _session_cookie(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "sb-sb-auth-token.0",
        "value": _encoded(data),
        "domain": "www.flowmusic.app",
        "path": "/",
    }


def test_renew_profile_session_refreshes_and_stores_the_rotated_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stored = {"access_token": "a1", "refresh_token": "r1", "expires_at": 1}
    ctx = _FakeContext([_session_cookie(stored)])
    _patch_browser_write(monkeypatch, ctx)
    refreshed: list[dict[str, Any]] = []

    def refresh(data: Any, *, anon_key: str, transport: Any = None) -> dict[str, Any]:
        refreshed.append(dict(data))
        return {**data, "access_token": "a2", "refresh_token": "r2", "expires_at": 9e18}

    monkeypatch.setattr(flow_music, "refresh_flow_music_session", refresh)
    fresh = flow_music.renew_profile_session(tmp_path, stored, anon_key="k")
    assert refreshed == [stored]
    assert fresh["refresh_token"] == "r2"
    stored_back = decode_session_value(ctx.added[0]["value"])
    assert stored_back is not None and stored_back["refresh_token"] == "r2"
    assert ctx.closed is True


def test_renew_profile_session_adopts_a_session_rotated_by_another_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    newer = {"access_token": "a2", "refresh_token": "r2", "expires_at": 9e18}
    ctx = _FakeContext([_session_cookie(newer)])
    _patch_browser_write(monkeypatch, ctx)
    monkeypatch.setattr(flow_music, "refresh_flow_music_session", pytest.fail)
    mine = {"access_token": "a1", "refresh_token": "r1", "expires_at": 1}
    assert flow_music.renew_profile_session(tmp_path, mine, anon_key="k") == newer
    assert ctx.added == []


def test_renew_profile_session_needs_a_stored_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _FakeContext([])
    _patch_browser_write(monkeypatch, ctx)
    with pytest.raises(AuthMissingError):
        flow_music.renew_profile_session(tmp_path, {"refresh_token": "r"}, anon_key="k")


def test_wait_for_session_ignores_an_expired_session() -> None:
    class Page:
        def is_closed(self) -> bool:
            return False

    class Ctx:
        pages = [object()]

        def __init__(self) -> None:
            self.calls = 0

        async def cookies(self) -> list[dict[str, Any]]:
            self.calls += 1
            expires = 1 if self.calls == 1 else 9e18
            return [_session_cookie({"access_token": f"a{self.calls}", "expires_at": expires})]

    async def no_sleep(_seconds: float) -> None:
        return None

    ctx = Ctx()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(flow_music.asyncio, "sleep", no_sleep)
        found = asyncio.run(flow_music._wait_for_session(ctx, Page(), asyncio.Event(), 5))
    assert found.access_token == "a3"


def test_refresh_flow_music_session_merges_reply_and_preserves_provider_tokens() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "new",
                "refresh_token": "rotated",
                "expires_in": 3600,
                "token_type": "bearer",
            },
        )

    old = {
        "access_token": "old",
        "refresh_token": "r1",
        "provider_token": "google-access",
        "provider_refresh_token": "google-refresh",
        "expires_at": 1.0,
    }
    merged = refresh_flow_music_session(
        old, anon_key="anon-key", transport=httpx.MockTransport(handler)
    )
    assert merged["access_token"] == "new"
    assert merged["refresh_token"] == "rotated"
    assert merged["provider_token"] == "google-access"
    assert merged["provider_refresh_token"] == "google-refresh"
    assert isinstance(merged["expires_at"], int) and merged["expires_at"] > 1.0
    [request] = seen
    assert str(request.url) == "https://sb.flowmusic.app/auth/v1/token?grant_type=refresh_token"
    assert request.headers["apikey"] == "anon-key"
    assert json.loads(request.content) == {"refresh_token": "r1"}


def test_refresh_flow_music_session_keeps_a_stated_expiry() -> None:
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(
            200,
            json={"access_token": "new", "refresh_token": "r2", "expires_at": 999.0},
        )
    )
    merged = refresh_flow_music_session(
        {"refresh_token": "r1", "expires_at": 1.0}, anon_key="k", transport=transport
    )
    assert merged["expires_at"] == 999.0


def test_refresh_flow_music_session_requires_a_refresh_token() -> None:
    with pytest.raises(AuthMissingError, match="refresh token"):
        refresh_flow_music_session({"access_token": "a"}, anon_key="k")


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, AuthMissingError),
        (401, AuthMissingError),
        (403, AuthMissingError),
        (418, ConfigurationError),
        (429, RateLimitError),
        (500, NetworkError),
    ],
)
def test_refresh_flow_music_session_maps_http_errors(
    status: int, error_type: type[Exception]
) -> None:
    transport = httpx.MockTransport(lambda _r: httpx.Response(status, json={}))
    with pytest.raises(error_type):
        refresh_flow_music_session({"refresh_token": "r"}, anon_key="k", transport=transport)


def test_refresh_flow_music_session_handles_transport_errors() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(TransportTimeoutError):
        refresh_flow_music_session(
            {"refresh_token": "r"},
            anon_key="k",
            transport=httpx.MockTransport(timeout),
        )
    with pytest.raises(NetworkError):
        refresh_flow_music_session(
            {"refresh_token": "r"},
            anon_key="k",
            transport=httpx.MockTransport(offline),
        )


def test_refresh_flow_music_session_rejects_bad_replies() -> None:
    with pytest.raises(WireFormatError):
        refresh_flow_music_session(
            {"refresh_token": "r"},
            anon_key="k",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"nope")),
        )
    with pytest.raises(WireFormatError):
        refresh_flow_music_session(
            {"refresh_token": "r"},
            anon_key="k",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
        )
    with pytest.raises(WireFormatError):
        refresh_flow_music_session(
            {"refresh_token": "r"},
            anon_key="k",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"no": "token"})),
        )


def test_discover_anon_key_reads_the_public_bundle() -> None:
    reset_anon_key_cache()
    anon = _jwt("anon")
    service = _jwt("service_role")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/":
            return httpx.Response(200, text='<script src="/_next/app.js"></script>')
        if request.url.path == "/_next/app.js":
            return httpx.Response(200, text=f'const other="{service}"; const key="{anon}";')
        return httpx.Response(404)

    assert discover_anon_key(httpx.MockTransport(handler)) == anon
    assert seen == ["https://www.flowmusic.app/", "https://www.flowmusic.app/_next/app.js"]
    # cached on the second call
    assert discover_anon_key(httpx.MockTransport(_unexpected_request)) == anon
    reset_anon_key_cache()


def test_discover_anon_key_follows_chunk_references_and_skips_failed_chunks() -> None:
    reset_anon_key_cache()
    anon = _jwt("anon")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(
                200,
                text=('<script src="/_next/app.js"></script><script src="/_next/app.js"></script>'),
            )
        if request.url.path == "/_next/app.js":
            return httpx.Response(200, text='load("chunks/chunk.js")')
        if request.url.path == "/_next/chunks/chunk.js":
            return httpx.Response(200, text=f'key="{anon}"')
        if request.url.path == "/_next/missing.js":
            return httpx.Response(500)
        return httpx.Response(200, text="")

    assert discover_anon_key(httpx.MockTransport(handler)) == anon
    reset_anon_key_cache()


def test_discover_anon_key_reports_network_and_parse_failures() -> None:
    reset_anon_key_cache()

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("x", request=request)

    with pytest.raises(NetworkError):
        discover_anon_key(httpx.MockTransport(offline))
    empty = httpx.MockTransport(lambda _r: httpx.Response(200, text="<html></html>"))
    with pytest.raises(ConfigurationError):
        discover_anon_key(empty)
    reset_anon_key_cache()


def _async_value_box(value: Any) -> Any:
    return _async_value(value)


def test_wait_for_session_returns_and_raises() -> None:
    class Page:
        def is_closed(self) -> bool:
            return False

    class Ctx:
        def __init__(self) -> None:
            self.calls = 0

        async def cookies(self) -> list[dict[str, Any]]:
            self.calls += 1
            if self.calls == 1:
                return []
            return [
                {
                    "name": "sb-sb-auth-token.0",
                    "value": _encoded({"access_token": "a"}),
                    "domain": "www.flowmusic.app",
                }
            ]

        pages = [object()]

    found = asyncio.run(flow_music._wait_for_session(Ctx(), Page(), asyncio.Event(), 5))
    assert found.access_token == "a"

    class ClosedCtx:
        pages: list[Any] = []

        async def cookies(self) -> list[dict[str, Any]]:
            return []

    event = asyncio.Event()
    event.set()
    with pytest.raises(AuthLoginTimeoutError, match="Browser closed"):
        asyncio.run(flow_music._wait_for_session(ClosedCtx(), Page(), event, 5))

    event = asyncio.Event()
    with pytest.raises(AuthLoginTimeoutError, match="within"):
        asyncio.run(flow_music._wait_for_session(ClosedCtx(), Page(), event, 0))


def test_login_flow_music_profile_rejects_profiles_outside_home(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    with pytest.raises(SecurityError):
        asyncio.run(login_flow_music_profile(outside))


def test_login_flow_music_profile_creates_and_returns_the_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    profile_dir = tmp_path / "profile_flowmusic-test"
    calls: list[tuple[Path, str]] = []

    async def fake_run(profile: Path, *, browser: str = "auto") -> Path:
        calls.append((profile, browser))
        return profile

    monkeypatch.setattr(flow_music, "get_settings", lambda: SimpleNamespace(home=tmp_path))
    monkeypatch.setattr(flow_music, "run_flow_music_login", fake_run)
    monkeypatch.setattr(flow_music, "ensure_profile_hardened", lambda _p: None)
    result = asyncio.run(login_flow_music_profile(profile_dir, browser="internal"))
    assert result == profile_dir
    assert profile_dir.exists()
    assert calls == [(profile_dir, "internal")]


def test_open_channel_and_profile_boundary_helpers_are_imported() -> None:
    assert flow_music._CHUNK == 3180
    assert flow_music.FLOW_MUSIC_SITE == "https://www.flowmusic.app"
    assert flow_music.FLOW_MUSIC_SUPABASE == "https://sb.flowmusic.app"


def _unexpected_request(request: httpx.Request) -> httpx.Response:
    pytest.fail(f"unexpected request: {request.url}")
