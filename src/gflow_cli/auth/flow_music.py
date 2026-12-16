"""Flow Music sign-in, session storage and bearer renewal (#1539).

Flow Music keeps its own Supabase session in two cookies on ``www.flowmusic.app``
(``sb-<project>-auth-token.0`` and ``.1``): ``base64-`` followed by base64url JSON.
The session renews with the project's public client key and a rotating refresh
token; the rotated session is written back into the profile in the site's own
cookie format so the next run keeps a usable session.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import base64
import json
import re
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, TypeVar, cast
from urllib.parse import unquote, urljoin

import httpx
import structlog
from rich.console import Console

from gflow_cli.browser_manager import (
    browser_proxy_kwargs,
    disable_features_args,
    ensure_profile_engine_compatible,
    launch_browser_identity,
    profile_in_use_error,
)
from gflow_cli.config import BrowserEngine, get_settings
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
from gflow_cli.paths import get_cookies_path
from gflow_cli.profile_lease import ProfileLease
from gflow_cli.winsec import ensure_profile_hardened

from .internal_chromium import login_launch_kwargs
from .open_profile import (
    _attach_close_listener,
    _close_open_session,
    _navigate_initial_page,
    _persist_chrome_strategy,
    _resolve_open_channel,
    _validate_profile_boundary,
)

logger = structlog.get_logger(__name__)
_console = Console()
_T = TypeVar("_T")

FLOW_MUSIC_SITE = "https://www.flowmusic.app"
FLOW_MUSIC_SUPABASE = "https://sb.flowmusic.app"
_COOKIE_DOMAIN = "flowmusic.app"
_CHUNK = 3180  # @supabase/ssr's cookie chunk size
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_SCRIPT_RE = re.compile(r'src="([^"]+\.js)"')
_CHUNK_REF_RE = re.compile(r'["\'`]([A-Za-z0-9_/\-.]*?[A-Za-z0-9_-]+\.js)["\'`]')
_LOGIN_HINT = "Run `gflow auth login --music` on this profile and complete the Google sign-in once."


@dataclass(frozen=True)
class FlowMusicSession:
    """A Flow Music Supabase session; ``data`` holds tokens and is never in ``repr``."""

    data: dict[str, Any] = field(repr=False)
    chunks: tuple[dict[str, Any], ...] = field(default=(), repr=False)
    store: str = "cookie"

    @property
    def access_token(self) -> str:
        token = self.data.get("access_token")
        return token if isinstance(token, str) else ""

    @property
    def refresh_token(self) -> str:
        token = self.data.get("refresh_token")
        return token if isinstance(token, str) else ""

    @property
    def expires_at(self) -> float | None:
        value = self.data.get("expires_at")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None


def decode_session_value(raw: str) -> dict[str, Any] | None:
    """Decode one Supabase cookie value (``base64-`` base64url JSON, or plain JSON)."""
    decoded = unquote(raw)
    if decoded.startswith("base64-"):
        body = decoded[len("base64-") :]
        try:
            padded = body + "=" * (-len(body) % 4)
            decoded = base64.urlsafe_b64decode(padded).decode("utf-8", "replace")
        except (ValueError, TypeError):
            return None
    try:
        data: Any = json.loads(decoded)
    except ValueError:
        return None
    if isinstance(data, list):
        items = cast(list[Any], data)
        if items and isinstance(items[0], str):
            session: dict[str, Any] = {"access_token": items[0]}
            if len(items) > 1 and isinstance(items[1], str):
                session["refresh_token"] = items[1]
            return session
    if isinstance(data, dict):
        mapping = cast(dict[str, Any], data)
        if isinstance(mapping.get("access_token"), str):
            return mapping
    return None


def _cookie_field(cookie: Any, field_name: str) -> Any:
    if isinstance(cookie, Mapping):
        return cast(Mapping[str, Any], cookie).get(field_name)
    return getattr(cookie, field_name, None)


def _is_flow_music_domain(domain: str) -> bool:
    normalized = domain.lstrip(".").lower()
    return normalized == _COOKIE_DOMAIN or normalized.endswith(f".{_COOKIE_DOMAIN}")


def _rest_map(cookie: Any) -> dict[str, Any]:
    rest: Any = getattr(cookie, "_rest", None)
    if not isinstance(rest, Mapping):
        return {}
    return {str(key): value for key, value in cast(Mapping[Any, Any], rest).items()}


def normalize_cookie(cookie: Any) -> dict[str, Any] | None:
    """One cookie as a plain dict with the fields Playwright's ``add_cookies`` needs."""
    name = _cookie_field(cookie, "name")
    value = _cookie_field(cookie, "value")
    domain = _cookie_field(cookie, "domain")
    if not isinstance(name, str) or not name or value is None or not isinstance(domain, str):
        return None
    rest_map = _rest_map(cookie)
    expires = _cookie_field(cookie, "expires")
    expires_value = float(expires) if isinstance(expires, (int, float)) else -1.0
    same_site: Any = rest_map.get("SameSite")
    if same_site not in ("Strict", "Lax", "None"):
        raw_same = _cookie_field(cookie, "sameSite")
        same_site = raw_same if raw_same in ("Strict", "Lax", "None") else "Lax"
    path = _cookie_field(cookie, "path")
    return {
        "name": name,
        "value": str(value),
        "domain": domain,
        "path": path if isinstance(path, str) and path else "/",
        "expires": expires_value,
        "httpOnly": bool(rest_map.get("HttpOnly", _cookie_field(cookie, "httpOnly"))),
        "secure": bool(_cookie_field(cookie, "secure")),
        "sameSite": same_site,
    }


def _chunk_order(chunk: dict[str, Any]) -> tuple[int, int, str]:
    name = str(chunk.get("name", ""))
    suffix = name.rsplit(".", 1)[-1]
    try:
        return (int(suffix), 0, name)
    except ValueError:
        return (1 << 30, 0, name)


def session_from_cookies(cookies: Iterable[Any]) -> FlowMusicSession | None:
    """The Flow Music session in *cookies*, or None when the jar holds none."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for raw in cookies:
        normalized = normalize_cookie(raw)
        if normalized is None:
            continue
        if not _is_flow_music_domain(str(normalized["domain"])):
            continue
        name = str(normalized["name"])
        if "auth-token" not in name:
            continue
        stem = name.split(".", 1)[0]
        groups.setdefault(stem, []).append(normalized)
    for chunks in groups.values():
        chunks.sort(key=_chunk_order)
        joined = "".join(str(chunk.get("value", "")) for chunk in chunks)
        data = decode_session_value(joined)
        if data is not None:
            return FlowMusicSession(data=data, chunks=tuple(chunks), store="cookie")
    return None


def _browser_cookie3() -> Any:
    sys.modules.setdefault("shadowcopy", None)  # type: ignore[assignment]
    import browser_cookie3  # pyright: ignore[reportMissingTypeStubs]

    browser_cookie3.shadowcopy = None
    return browser_cookie3


def _read_cookie_file(profile_dir: Path) -> FlowMusicSession | None:
    try:
        cookies_file = get_cookies_path(profile_dir)
    except FileNotFoundError:
        return None
    browser_cookie3 = _browser_cookie3()
    key_file = profile_dir / "Local State" if sys.platform == "win32" else None
    try:
        cookies = list(
            browser_cookie3.chrome(
                cookie_file=cookies_file,
                key_file=key_file if (key_file and key_file.exists()) else None,
            )
        )
    except browser_cookie3.BrowserCookieError as exc:
        raise PermissionError(f"Failed to decrypt Flow Music cookies: {exc}") from exc
    except RuntimeError as exc:
        if "dpapi" in str(exc).lower():
            raise PermissionError(f"Failed to decrypt Flow Music cookies (DPAPI): {exc}") from exc
        raise
    except KeyError as exc:
        raise PermissionError(f"Failed to read Chrome keyring key: {exc}") from exc
    return session_from_cookies(cookies)


def _launch_cookies_context(profile_dir: Path, pw: Any) -> Any:
    identity = launch_browser_identity(profile_dir)
    settings = get_settings()
    return pw.chromium.launch_persistent_context(
        user_data_dir=str(profile_dir),
        **identity,
        headless=True,
        args=["--password-store=basic", *disable_features_args(BrowserEngine.PLAYWRIGHT)],
        **browser_proxy_kwargs(settings.browser_proxy),
    )


async def _read_cookies_via_playwright(profile_dir: Path) -> list[Any]:
    from .strategies import async_playwright

    identity = launch_browser_identity(profile_dir)
    async with ProfileLease(profile_dir), async_playwright() as pw:
        await asyncio.to_thread(
            ensure_profile_engine_compatible,
            profile_dir,
            identity.get("channel"),
            engine=BrowserEngine.PLAYWRIGHT,
            executable_path=identity.get("executable_path"),
        )
        try:
            ctx = await _launch_cookies_context(profile_dir, pw)
        except Exception as exc:
            if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                raise in_use from exc
            raise
        try:
            return list(await ctx.cookies())
        finally:
            await ctx.close()


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run *coro* from sync code, even when the caller already owns a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    outcome: dict[str, Any] = {}

    def worker() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            outcome["error"] = exc

    thread = threading.Thread(target=worker, name="gflow-flow-music-session", daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise cast(BaseException, outcome["error"])
    return cast(_T, outcome["value"])


def load_flow_music_session(profile_dir: Path) -> FlowMusicSession | None:
    """Read the profile's Flow Music session without launching a browser when possible."""
    if not profile_dir.exists():
        return None
    try:
        found = _read_cookie_file(profile_dir)
    except PermissionError:
        found = None
    if found is not None:
        return found
    try:
        cookies = _run_sync(_read_cookies_via_playwright(profile_dir))
    except FileNotFoundError:
        return None
    return session_from_cookies(cookies)


def _encode_cookie_value(session_data: Mapping[str, Any]) -> str:
    raw = json.dumps(dict(session_data), separators=(",", ":")).encode("utf-8")
    return "base64-" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def build_session_cookies(
    session_data: Mapping[str, Any], base_cookie: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The ``<stem>.<i>`` cookie chunks in the site's format, copying *base_cookie*'s scope."""
    stem = str(base_cookie.get("name", "sb-sb-auth-token")).split(".", 1)[0]
    encoded = _encode_cookie_value(session_data)
    parts = [encoded[i : i + _CHUNK] for i in range(0, len(encoded), _CHUNK)] or [""]
    keep = ("domain", "path", "expires", "httpOnly", "secure", "sameSite")
    scope = {key: base_cookie[key] for key in keep if key in base_cookie}
    return [{"name": f"{stem}.{index}", "value": part, **scope} for index, part in enumerate(parts)]


def write_flow_music_session(profile_dir: Path, session_data: Mapping[str, Any]) -> None:
    """Persist *session_data* in the profile cookies the way the site stores it."""

    async def store(ctx: Any, cookies: list[dict[str, Any]]) -> None:
        await _replace_session_cookies(ctx, cookies, session_data)

    _run_sync(_with_cookie_context(profile_dir, store))


def renew_profile_session(
    profile_dir: Path,
    session_data: Mapping[str, Any],
    *,
    anon_key: str,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Renew the profile's session and store the rotated one, all under the profile lease.

    The refresh token rotates on use, so renewing without storing the result would leave the
    profile holding a spent token. Holding the lease for both steps keeps a second run from
    spending the same token; when another run already rotated it, its stored session is used.
    """

    async def renew(ctx: Any, cookies: list[dict[str, Any]]) -> dict[str, Any]:
        stored = session_from_cookies(cookies)
        if stored is None:
            raise AuthMissingError(
                "The profile has no Flow Music session cookie to update.",
                remediation_hint=_LOGIN_HINT,
            )
        rotated_elsewhere = stored.refresh_token != session_data.get("refresh_token")
        if rotated_elsewhere and stored.refresh_token and not session_expired(stored):
            return dict(stored.data)
        fresh = await asyncio.to_thread(
            refresh_flow_music_session, stored.data, anon_key=anon_key, transport=transport
        )
        await _replace_session_cookies(ctx, cookies, fresh)
        return fresh

    return _run_sync(_with_cookie_context(profile_dir, renew))


def session_expired(session: FlowMusicSession, *, skew_seconds: float = 60.0) -> bool:
    """True when the session's access token expires within *skew_seconds*."""
    expires_at = session.expires_at
    return expires_at is not None and expires_at <= time.time() + skew_seconds


async def _with_cookie_context(
    profile_dir: Path,
    action: Callable[[Any, list[dict[str, Any]]], Awaitable[_T]],
) -> _T:
    from .strategies import async_playwright

    identity = launch_browser_identity(profile_dir)
    async with ProfileLease(profile_dir), async_playwright() as pw:
        await asyncio.to_thread(
            ensure_profile_engine_compatible,
            profile_dir,
            identity.get("channel"),
            engine=BrowserEngine.PLAYWRIGHT,
            executable_path=identity.get("executable_path"),
        )
        try:
            ctx = await _launch_cookies_context(profile_dir, pw)
        except Exception as exc:
            if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                raise in_use from exc
            raise
        try:
            raw_cookies: Any = await ctx.cookies()
            cookies: list[dict[str, Any]] = [
                cast(dict[str, Any], c) for c in cast(list[Any], raw_cookies) if isinstance(c, dict)
            ]
            return await action(ctx, cookies)
        finally:
            await ctx.close()


async def _replace_session_cookies(
    ctx: Any, cookies: list[dict[str, Any]], session_data: Mapping[str, Any]
) -> None:
    old = sorted(
        (
            c
            for c in cookies
            if _is_flow_music_domain(str(c.get("domain", "")))
            and "auth-token" in str(c.get("name", ""))
        ),
        key=_chunk_order,
    )
    if not old:
        raise AuthMissingError(
            "The profile has no Flow Music session cookie to update.",
            remediation_hint=_LOGIN_HINT,
        )
    new_cookies = build_session_cookies(session_data, old[0])
    for cookie in old:
        await ctx.clear_cookies(
            name=str(cookie.get("name", "")), domain=str(cookie.get("domain", ""))
        )
    await ctx.add_cookies(new_cookies)


def refresh_flow_music_session(
    session_data: Mapping[str, Any],
    *,
    anon_key: str,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Exchange the rotating refresh token, preserving fields the reply omits."""
    refresh = session_data.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise AuthMissingError(
            "The Flow Music session has no refresh token.",
            remediation_hint=_LOGIN_HINT,
        )
    response = _request_token_refresh(refresh, anon_key=anon_key, transport=transport)
    if response.status_code != 200:
        _raise_refresh_status(response.status_code)
    data = _refresh_reply_data(response)
    merged = {**dict(session_data), **data}
    if data.get("expires_at") is None and isinstance(data.get("expires_in"), (int, float)):
        merged["expires_at"] = int(time.time() + float(data["expires_in"]))
    return merged


def _request_token_refresh(
    refresh: str, *, anon_key: str, transport: httpx.BaseTransport | None
) -> httpx.Response:
    try:
        with httpx.Client(
            timeout=httpx.Timeout(30.0), follow_redirects=False, transport=transport
        ) as client:
            return client.post(
                f"{FLOW_MUSIC_SUPABASE}/auth/v1/token",
                params={"grant_type": "refresh_token"},
                headers={"apikey": anon_key, "accept": "application/json"},
                json={"refresh_token": refresh},
            )
    except httpx.TimeoutException as exc:
        raise TransportTimeoutError("Flow Music session renewal timed out.", charged="no") from exc
    except httpx.HTTPError as exc:
        raise NetworkError(
            "Flow Music session renewal could not be reached.", charged="no"
        ) from exc


def _raise_refresh_status(status: int) -> NoReturn:
    if status == 429:
        raise RateLimitError("Flow Music session renewal rate limit reached.", charged="no")
    if status >= 500:
        raise NetworkError(f"Flow Music session renewal failed (HTTP {status}).", charged="no")
    if status in (400, 401, 403):
        raise AuthMissingError(
            f"Flow Music sign-in expired or was revoked (HTTP {status}).",
            remediation_hint=_LOGIN_HINT,
        )
    raise ConfigurationError(
        f"Flow Music session renewal failed (HTTP {status}).",
        charged="no",
        remediation_hint="Check connectivity to sb.flowmusic.app and try again.",
    )


def _refresh_reply_data(response: httpx.Response) -> dict[str, Any]:
    try:
        body: Any = response.json()
    except ValueError as exc:
        raise WireFormatError(
            "Flow Music session renewal returned an unreadable reply.", charged="no"
        ) from exc
    if not isinstance(body, dict):
        raise WireFormatError(
            "Flow Music session renewal returned an unreadable reply.", charged="no"
        )
    data = dict(cast(dict[str, Any], body))
    if not isinstance(data.get("access_token"), str):
        raise WireFormatError("Flow Music session renewal returned no access token.", charged="no")
    return data


_ANON_KEY_CACHE: dict[str, str] = {}


def reset_anon_key_cache() -> None:
    _ANON_KEY_CACHE.clear()


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    try:
        segment = token.split(".")[1]
        padded = segment + "=" * (-len(segment) % 4)
        payload: Any = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8", "replace"))
    except (IndexError, ValueError):
        return {}
    return cast(dict[str, Any], payload) if isinstance(payload, dict) else {}


def _jwt_candidates(text: str) -> list[str]:
    found: list[str] = []
    for match in _JWT_RE.finditer(text):
        token = match.group(0)
        if _decode_jwt_payload(token).get("role") == "anon":
            found.append(token)
    return found


def discover_anon_key(transport: httpx.BaseTransport | None = None) -> str:
    """Read the project's public ``anon`` client key from flowmusic.app's public bundle."""
    cached = _ANON_KEY_CACHE.get("key")
    if cached:
        return cached
    try:
        with httpx.Client(follow_redirects=True, timeout=30.0, transport=transport) as client:
            html = client.get(FLOW_MUSIC_SITE + "/").text
            candidates = _jwt_candidates(html)
            pending = [urljoin(FLOW_MUSIC_SITE + "/", src) for src in _SCRIPT_RE.findall(html)]
            seen: set[str] = set()
            while pending and not candidates and len(seen) < 120:
                url = pending.pop(0)
                if url in seen:
                    continue
                seen.add(url)
                try:
                    text = client.get(url).text
                except httpx.HTTPError:
                    continue
                candidates = _jwt_candidates(text)
                if candidates:
                    break
                for ref in _CHUNK_REF_RE.findall(text):
                    nxt = urljoin(url, ref)
                    if "flowmusic" in nxt and nxt not in seen:
                        pending.append(nxt)
    except httpx.HTTPError as exc:
        raise NetworkError(
            "Could not reach flowmusic.app to read its public client key.", charged="no"
        ) from exc
    if not candidates:
        raise ConfigurationError(
            "Could not read the Flow Music public client key from flowmusic.app.",
            charged="no",
            remediation_hint="Check connectivity to flowmusic.app and run the plan again.",
        )
    _ANON_KEY_CACHE["key"] = candidates[0]
    return candidates[0]


async def run_flow_music_login(profile_dir: Path, *, browser: str = "auto") -> Path:
    """Open Flow Music in a headed profile browser; close once its session appears."""
    from .strategies import async_playwright

    settings = get_settings()
    _validate_profile_boundary(profile_dir, settings)
    async with ProfileLease(profile_dir):
        channel = _resolve_open_channel(profile_dir, browser)
        identity = launch_browser_identity(profile_dir)
        identity["channel"] = channel if identity.get("executable_path") is None else None
        await asyncio.to_thread(
            ensure_profile_engine_compatible,
            profile_dir,
            identity.get("channel"),
            engine=BrowserEngine.PLAYWRIGHT,
            executable_path=identity.get("executable_path"),
        )
        ensure_profile_hardened(profile_dir)
        pw = await async_playwright().start()
        ctx: Any = None
        cancelled: BaseException | None = None
        try:
            try:
                ctx = await pw.chromium.launch_persistent_context(
                    **login_launch_kwargs(
                        profile_dir,
                        False,
                        channel=identity.get("channel"),
                        executable_path=identity.get("executable_path"),
                        proxy=settings.browser_proxy,
                    ),
                )
            except Exception as exc:
                if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                    raise in_use from exc
                raise
            _persist_chrome_strategy(profile_dir, channel)
            closed = _attach_close_listener(ctx)
            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
            await _navigate_initial_page(page, ctx, closed, FLOW_MUSIC_SITE)
            _console.print(
                "\n[bold]Sign in to Flow Music[/bold] in the open window "
                "([cyan]https://www.flowmusic.app[/cyan]).\n"
                "Click [bold]Log in[/bold] and finish Google sign-in; gflow closes the "
                "browser once the Flow Music session is saved.\n"
            )
            await _wait_for_session(ctx, page, closed, settings.auth_login_timeout)
        finally:
            cancelled, _ = await _close_open_session(ctx, pw)
            if cancelled is not None:
                raise cancelled
    return profile_dir


async def _wait_for_session(
    ctx: Any, page: Any, closed: asyncio.Event, timeout_seconds: int
) -> FlowMusicSession:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    interval = 1.0
    while asyncio.get_running_loop().time() < deadline:
        cookies = await ctx.cookies()
        found = session_from_cookies(cookies)
        if found is not None and not session_expired(found):
            await asyncio.sleep(1.0)
            settled = session_from_cookies(await ctx.cookies())
            if settled is not None and not session_expired(settled):
                return settled
            continue
        if closed.is_set() or page.is_closed() or not ctx.pages:
            raise AuthLoginTimeoutError(
                "Browser closed before the Flow Music sign-in was completed.",
                remediation_hint=_LOGIN_HINT,
            )
        await asyncio.sleep(interval)
    raise AuthLoginTimeoutError(
        f"Flow Music sign-in not completed within {timeout_seconds}s.",
        remediation_hint=(
            "Run `gflow auth login --music` again and finish the Google sign-in. "
            "Set GFLOW_CLI_AUTH_LOGIN_TIMEOUT higher if needed "
            f"(current: {timeout_seconds}s)."
        ),
    )


async def login_flow_music_profile(profile_dir: Path, *, browser: str = "auto") -> Path:
    """Validate and harden *profile_dir*, then run the interactive Flow Music sign-in."""
    settings = get_settings()
    home = settings.home.resolve()
    if not profile_dir.resolve().is_relative_to(home):
        msg = f"Profile directory {profile_dir} is outside of GFLOW_CLI_HOME ({home})."
        raise SecurityError(msg)
    profile_dir.mkdir(parents=True, exist_ok=True)
    ensure_profile_hardened(profile_dir)
    logger.info("auth_music_login_started", profile_dir=str(profile_dir))
    result = await run_flow_music_login(profile_dir, browser=browser)
    logger.info("auth_music_login_saved", profile_dir=str(profile_dir))
    return result
