"""Flow Music (flowmusic.app) text-to-music adapter (#1539).

Measured in docs/superpowers/spikes/2026-12-06-flow-music-generation-wire.md and
2026-12-06-flow-music-open-questions.md: a direct ``audio__create_song`` tool call creates one
instrumental clip, the balance drops 60 tokens (5 credits) by clip completion, the requested
length marker is only a hint, and the clip record offers a public ``wav_url``. The adapter
trims or loops the downloaded WAV to the requested length with the standard library.
"""

from __future__ import annotations

import io
import json
import math
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import httpx
import structlog

from gflow_cli import profile_store
from gflow_cli.api._retry import parse_retry_after
from gflow_cli.auth import flow_music as flow_auth
from gflow_cli.auth.flow_music import FlowMusicSession
from gflow_cli.config import Settings, get_settings
from gflow_cli.errors import (
    AuthMissingError,
    Charged,
    ConfigurationError,
    GFlowError,
    MediaDownloadError,
    NetworkError,
    RateLimitError,
    TransportTimeoutError,
    WireFormatError,
    clear_uncharged,
)
from gflow_cli.services.sound_plan import Cost, Provenance, Sound
from gflow_cli.services.speech_ports import GeneratedSound

logger = structlog.get_logger(__name__)

SITE = flow_auth.FLOW_MUSIC_SITE
_TOOL_NAME = "audio__create_song"
_INSTRUMENTAL = "[Instrumental]"
_LYRICS_NS = uuid.UUID("b8f9e3a1-7c2d-4f5e-9a8b-1c3d5e7f9a2b")
_CREDITS_PER_SONG = 5  # measured: 60 tokens = 5 credits per song
_TOKENS_PER_CREDIT = 12
_EXPIRY_SKEW_SECONDS = 60.0
_LICENCE = (
    "Google Terms of Service and Generative AI Prohibited Use Policy "
    "(Google does not claim ownership; you are responsible for lawful use and third-party rights)"
)
_LOGIN_HINT = "Run `gflow auth login --music --profile <name>` and complete the Flow sign-in once."
_HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
_DOWNLOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
_STREAM_MAX_SECONDS = 480.0


@dataclass
class FlowMusicSoundGenerator:
    """Generate a sound with Flow Music using a profile's saved session."""

    profile: str | None = None
    allow_public_clips: bool = False
    settings: Settings | None = field(default=None, repr=False)
    profile_dir: Path | None = field(default=None, repr=False)
    session: FlowMusicSession | None = field(default=None, repr=False)
    transport: httpx.BaseTransport | None = field(default=None, repr=False)
    anon_key: str | None = field(default=None, repr=False)
    poll_interval: float = 5.0
    poll_timeout: float = 600.0
    clip_interval: float = 5.0
    clip_timeout: float = 180.0
    balance_interval: float = 3.0
    balance_timeout: float = 30.0
    _resolved_profile_dir: Path | None = field(default=None, init=False, repr=False)

    def check(self, sound: Sound) -> None:
        if self.profile is not None and Path(self.profile).name != self.profile:
            raise ConfigurationError(
                f"Profile {self.profile!r} is not a profile name.",
                charged="no",
                remediation_hint="Pass the name of a profile from `gflow auth list`.",
            )
        if not self.allow_public_clips:
            raise ConfigurationError(
                "Flow Music keeps generated clips reachable by public URL; "
                "allow_public_clips is required.",
                charged="no",
                remediation_hint=(
                    "Pass --allow-public-clips on the CLI (allow_public_clips in MCP) to "
                    "acknowledge that generated clips get a public URL."
                ),
            )
        if sound.influence is not None:
            raise ConfigurationError(
                f"{sound.id}: Flow Music does not accept influence.",
                charged="no",
                remediation_hint=('Remove influence from this sound or use source = "elevenlabs".'),
            )
        if not math.isfinite(sound.seconds):
            raise ConfigurationError(
                f"{sound.id}: Flow Music needs a finite length in seconds.",
                charged="no",
                remediation_hint="Set the sound's seconds to a positive finite number.",
            )

    def expected_cost(self, sound: Sound) -> int:
        return _CREDITS_PER_SONG

    def generate(self, sound: Sound) -> GeneratedSound:
        self.check(sound)
        session, profile_dir = self._session_and_dir()
        if not session.access_token:
            raise AuthMissingError(
                "The profile's Flow Music session has no access token.",
                remediation_hint=_LOGIN_HINT,
            )
        with httpx.Client(
            timeout=_HTTP_TIMEOUT, follow_redirects=False, transport=self.transport
        ) as client:
            call = _Call(self, client, session, profile_dir)
            call.ensure_fresh()
            before = _read_balance(call)
            reply = call.send(
                "POST",
                "/__api/producer/tool-call",
                json=_tool_call_body(sound),
                charged="maybe",
                label="the song request",
            )
            _check_success(reply, context="song request", charged="maybe")
            progress = _Progress()
            try:
                return self._finish(call, sound, reply, before, progress)
            except GFlowError as exc:
                _mark_after_submit(exc, progress)
                raise

    def _finish(
        self,
        call: _Call,
        sound: Sound,
        reply: httpx.Response,
        before: tuple[float | None, float | None],
        progress: _Progress,
    ) -> GeneratedSound:
        reply_body = _json_object(reply, context="song request", charged="maybe")
        job_id = reply_body.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise WireFormatError(
                "Flow Music accepted the song request but returned no job id.",
                charged="maybe",
            )
        lines = call.follow_stream(job_id)
        parsed = _parse_sse(lines)
        ret = _tool_return(parsed.parts)
        if ret is None:
            raise ConfigurationError(
                "Flow Music did not return a song for the request.",
                charged="maybe",
                remediation_hint="Run the plan again; sounds already made are kept.",
            )
        _check_tool_return(ret)
        operation_id = ret.get("operation_id")
        clip_id = ret.get("clip_id")
        if (
            not isinstance(operation_id, str)
            or not operation_id
            or not isinstance(clip_id, str)
            or not clip_id
        ):
            raise WireFormatError("Flow Music returned an incomplete song result.", charged="maybe")
        progress.clip_id = clip_id
        self._wait_for_song(call, operation_id)
        clip = self._fetch_clip(call, clip_id)
        wav_url = clip.get("wav_url")
        if not isinstance(wav_url, str) or not wav_url:
            raise ConfigurationError(
                "Flow Music returned no WAV download URL for the clip.",
                charged="maybe",
                remediation_hint=(
                    "Run the plan again; if it persists, the Flow Music clip format changed."
                ),
            )
        audio_url = clip.get("audio_url")
        public_url = audio_url if isinstance(audio_url, str) and audio_url else wav_url
        progress.url = public_url
        raw = self._download(wav_url)
        audio, delivered = fit_wav(raw, sound.seconds)
        cost = self._measured_cost(call, before)
        return GeneratedSound(
            audio,
            Provenance(
                source="flow-music",
                prompt=sound.prompt,
                licence=_LICENCE,
                attribution="",
                cost=cost,
                requested_seconds=sound.seconds,
                delivered_seconds=delivered,
                public_url=public_url,
            ),
        )

    def _session_and_dir(self) -> tuple[FlowMusicSession, Path | None]:
        if self.session is not None:
            return self.session, self.profile_dir
        profile_dir = self._resolve_profile_dir()
        loaded = flow_auth.load_flow_music_session(profile_dir)
        if loaded is None:
            raise AuthMissingError(
                "No Flow Music session was found in the profile.",
                remediation_hint=_LOGIN_HINT,
            )
        return loaded, profile_dir

    def _resolve_profile_dir(self) -> Path:
        if self.profile_dir is not None:
            return self.profile_dir
        if self._resolved_profile_dir is not None:
            return self._resolved_profile_dir
        settings = self.settings or get_settings()
        try:
            name = profile_store.resolve_profile(self.profile)
        except profile_store.NoProfilesError as exc:
            raise AuthMissingError(
                "No profile exists for Flow Music.",
                remediation_hint=_LOGIN_HINT,
            ) from exc
        except profile_store.NoDefaultProfileError as exc:
            raise AuthMissingError(
                "Cannot pick a default profile for Flow Music.",
                remediation_hint=f"{_LOGIN_HINT} Pass --profile NAME to choose one.",
            ) from exc
        profile_dir = settings.profile_subdir(name)
        self._resolved_profile_dir = profile_dir
        return profile_dir

    def _wait_for_song(self, call: _Call, operation_id: str) -> None:
        deadline = time.monotonic() + self.poll_timeout
        while True:
            response = call.send(
                "GET",
                f"/__api/audio-create-song-status/{quote(operation_id, safe='')}",
                charged="maybe",
                label="the song status poll",
            )
            _check_success(response, context="song status poll", charged="maybe")
            body = _json_object(response, context="song status poll", charged="maybe")
            status = body.get("status")
            if status is None and isinstance(body.get("data"), dict):
                data = cast(dict[str, Any], body["data"])
                status = data.get("status")
            if status in ("complete", "completed", "success"):
                return
            if status in ("failed", "error"):
                raise ConfigurationError(
                    f"Flow Music could not create the song ({status}).",
                    charged="maybe",
                    remediation_hint="Check the sound's prompt and run the plan again.",
                )
            if time.monotonic() >= deadline:
                raise TransportTimeoutError(
                    f"Flow Music song creation did not finish within {self.poll_timeout:g}s.",
                    charged="maybe",
                    remediation_hint="Retry the run; the clip may still be available later.",
                )
            time.sleep(self.poll_interval)

    def _fetch_clip(self, call: _Call, clip_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.clip_timeout
        while True:
            response = call.send(
                "POST",
                "/__api/clips",
                json={"clip_ids": [clip_id]},
                charged="maybe",
                label="the clip record read",
            )
            _check_success(response, context="clip record read", charged="maybe")
            body = _json_object(response, context="clip record read", charged="maybe")
            clip = _find_clip(body, clip_id)
            if clip is not None and _clip_ready(clip):
                return clip
            if time.monotonic() >= deadline:
                raise TransportTimeoutError(
                    f"Flow Music clip record was not ready within {self.clip_timeout:g}s.",
                    charged="maybe",
                    remediation_hint="Retry the run; the clip may still be available later.",
                )
            time.sleep(self.clip_interval)

    def _measured_cost(self, call: _Call, before: tuple[float | None, float | None]) -> Cost | None:
        """The balance drop for the song; Flow Music books it shortly after the clip is ready."""
        deadline = time.monotonic() + self.balance_timeout
        while True:
            try:
                cost = _cost_from_balance(before, _read_balance(call))
            except GFlowError:
                return None
            if cost is not None or time.monotonic() >= deadline:
                return cost
            time.sleep(self.balance_interval)

    def _download(self, url: str) -> bytes:
        try:
            with httpx.Client(
                timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True, transport=self.transport
            ) as client:
                response = client.get(url)
        except httpx.TimeoutException as exc:
            raise TransportTimeoutError(
                "Downloading the Flow Music clip timed out.",
                charged="maybe",
                remediation_hint="Retry the download; the clip may still be public.",
            ) from exc
        except httpx.HTTPError as exc:
            raise MediaDownloadError(
                "Could not download the Flow Music clip.",
                charged="maybe",
                remediation_hint="Check connectivity and retry; the clip may still be public.",
            ) from exc
        if response.status_code != 200:
            raise MediaDownloadError(
                f"Could not download the Flow Music clip (HTTP {response.status_code}).",
                charged="maybe",
                remediation_hint="Retry the download; the clip may still be public.",
            )
        if not response.content:
            raise MediaDownloadError("Flow Music returned an empty clip download.", charged="maybe")
        return response.content


@dataclass
class _Progress:
    """What is known about the paid clip once Flow Music accepted the request."""

    clip_id: str | None = None
    url: str | None = None


def _mark_after_submit(exc: GFlowError, progress: _Progress) -> None:
    """Once Flow Music accepted the song request, a later failure may follow a charge."""
    if exc.charged == "no":
        exc.charged = "maybe"
        clear_uncharged(exc)
    if progress.url:
        note = (
            f"The clip may already be paid for and is still public at {progress.url}; "
            "download it instead of running the plan again."
        )
    elif progress.clip_id:
        note = (
            f"The clip {progress.clip_id} may already be paid for; check the Flow Music "
            "library before running the plan again."
        )
    else:
        return
    exc.remediation_hint = f"{exc.remediation_hint} {note}".strip()


class _Call:
    """One HTTP session with bearer renewal and rotation write-back."""

    def __init__(
        self,
        generator: FlowMusicSoundGenerator,
        client: httpx.Client,
        session: FlowMusicSession,
        profile_dir: Path | None,
    ) -> None:
        self.generator = generator
        self.client = client
        self.session = session
        self.profile_dir = profile_dir

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.session.access_token}",
            "Referer": SITE + "/",
            "Origin": SITE,
            "Accept": "application/json",
        }

    def refresh(self) -> None:
        anon_key = self.generator.anon_key
        if not anon_key:
            anon_key = flow_auth.discover_anon_key(transport=self.generator.transport)
        if self.profile_dir is None:
            data = flow_auth.refresh_flow_music_session(
                self.session.data,
                anon_key=anon_key,
                transport=self.generator.transport,
            )
        else:
            data = flow_auth.renew_profile_session(
                self.profile_dir,
                self.session.data,
                anon_key=anon_key,
                transport=self.generator.transport,
            )
        self.session = FlowMusicSession(
            data=data, chunks=self.session.chunks, store=self.session.store
        )
        self.generator.session = self.session

    def ensure_fresh(self) -> None:
        if flow_auth.session_expired(self.session, skew_seconds=_EXPIRY_SKEW_SECONDS):
            self.refresh()

    def send(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, str] | None = None,
        charged: Charged = "no",
        label: str = "the request",
    ) -> httpx.Response:
        url = path if path.startswith("http") else SITE + path
        response: httpx.Response | None = None
        for attempt in range(2):
            try:
                response = self.client.request(
                    method, url, headers=self._headers(), json=json, params=params
                )
            except httpx.TimeoutException as exc:
                raise TransportTimeoutError(
                    f"Flow Music timed out during {label}.",
                    charged="no" if isinstance(exc, httpx.ConnectTimeout) else charged,
                    remediation_hint="Check the network connection and run the plan again.",
                ) from exc
            except httpx.HTTPError as exc:
                raise NetworkError(
                    "Flow Music could not be reached.",
                    charged="no"
                    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                    else charged,
                    remediation_hint=(
                        "Check connectivity to flowmusic.app and run the plan again."
                    ),
                ) from exc
            if response.status_code == 401 and attempt == 0:
                self.refresh()
                continue
            return response
        if response is None:
            raise NetworkError("Flow Music could not be reached.", charged="no")
        return response

    def follow_stream(self, job_id: str) -> list[str]:
        url = f"{SITE}/__api/messages/{quote(job_id, safe='')}/stream"
        deadline = time.monotonic() + _STREAM_MAX_SECONDS
        for attempt in range(2):
            try:
                with self.client.stream(
                    "GET",
                    url,
                    params={"last_id": "0", "tool_progress": "true"},
                    headers=self._headers(),
                    timeout=_STREAM_TIMEOUT,
                ) as response:
                    if response.status_code == 401 and attempt == 0:
                        self.refresh()
                        continue
                    if response.status_code >= 300:
                        response.read()
                        _check_success(response, context="song stream", charged="maybe")
                    lines: list[str] = []
                    current = ""
                    for line in response.iter_lines():
                        lines.append(line)
                        if line.startswith("event:"):
                            current = line[6:].strip()
                        if current == "final" and line == "":
                            break
                        if time.monotonic() > deadline:
                            raise TransportTimeoutError(
                                "Flow Music stream took too long to finish.",
                                charged="maybe",
                                remediation_hint="Retry the run; the clip may still be public.",
                            )
                    return lines
            except httpx.TimeoutException as exc:
                raise TransportTimeoutError(
                    "Flow Music timed out while waiting for the song.",
                    charged="maybe",
                    remediation_hint="Retry the run; the clip may still be public.",
                ) from exc
            except httpx.HTTPError as exc:
                raise NetworkError(
                    "Flow Music stream could not be reached.",
                    charged="maybe",
                    remediation_hint="Retry the run; the clip may still be public.",
                ) from exc
        raise NetworkError(
            "Flow Music stream could not be reached.",
            charged="maybe",
            remediation_hint="Retry the run; the clip may still be public.",
        )


def _tool_call_body(sound: Sound) -> dict[str, Any]:
    lyrics = _lyrics_text(sound.seconds)
    lyrics_id = str(uuid.uuid5(_LYRICS_NS, lyrics))
    return {
        "part": {
            "tool_name": _TOOL_NAME,
            "args": {
                "sound_prompt": sound.prompt,
                "lyrics_id": lyrics_id,
                "title": sound.id,
                "seed": None,
                "image_id": None,
            },
            "part_kind": "tool-call",
            "tool_call_id": str(uuid.uuid4()),
        },
        "client_context": {
            "song_queue": [],
            "selected_model": "Lyria 3.5",
            "lyrics_id_map": {lyrics_id: lyrics},
            "ghostwriter_version": "standard",
            "onboarding_variant": None,
            "client_platform": "web",
        },
    }


def _lyrics_text(seconds: float) -> str:
    total = max(1, math.ceil(seconds))
    return f"{_INSTRUMENTAL}\n[End - {total // 60}:{total % 60:02d}]"


def _check_success(response: httpx.Response, *, context: str, charged: Charged = "no") -> None:
    status = response.status_code
    if 200 <= status < 300:
        return
    reason = _error_detail(response)
    suffix = f", {reason}" if reason else ""
    if status == 401:
        raise AuthMissingError(
            f"Flow Music refused the {context} (HTTP 401{suffix}).",
            remediation_hint=_LOGIN_HINT,
        )
    if status == 429:
        raise RateLimitError(
            f"Flow Music rate limit reached during {context}.",
            retry_after=parse_retry_after(response),
            charged="no",
            remediation_hint="Wait, then run the plan again; sounds already made are kept.",
        )
    if status >= 500:
        raise NetworkError(
            f"Flow Music failed during {context} (HTTP {status}).",
            charged=charged,
            remediation_hint="Run the plan again after a moment; sounds already made are kept.",
        )
    if 300 <= status < 400:
        raise ConfigurationError(
            f"Flow Music redirected the {context}; it was not followed.",
            charged="no",
            remediation_hint="Check network proxies between this machine and flowmusic.app.",
        )
    if status == 403:
        raise ConfigurationError(
            f"Flow Music refused the {context} (HTTP 403{suffix}).",
            charged="no",
            remediation_hint=(
                "Check that the Flow Music session is signed in and allowed to create clips, "
                "then retry."
            ),
        )
    raise ConfigurationError(
        f"Flow Music refused the {context} (HTTP {status}{suffix}).",
        charged="no",
        remediation_hint=(
            "Check the Flow Music session (run `gflow auth login --music` if needed) "
            "or the sound's prompt and try again."
        ),
    )


def _error_detail(response: httpx.Response) -> str:
    try:
        body: Any = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    body_map = cast(dict[str, Any], body)
    for key in ("detail", "message", "error"):
        value = body_map.get(key)
        if isinstance(value, str) and value:
            return value[:200]
        if isinstance(value, dict):
            inner = cast(dict[str, Any], value)
            for inner_key in ("message", "detail", "error"):
                inner_value = inner.get(inner_key)
                if isinstance(inner_value, str) and inner_value:
                    return inner_value[:200]
    return ""


def _json_object(response: httpx.Response, *, context: str, charged: Charged) -> dict[str, Any]:
    try:
        body: Any = response.json()
    except ValueError as exc:
        raise WireFormatError(
            f"Flow Music returned an unreadable {context} reply.",
            status=response.status_code,
            charged=charged,
        ) from exc
    if not isinstance(body, dict):
        raise WireFormatError(
            f"Flow Music returned an unexpected {context} reply.",
            status=response.status_code,
            charged=charged,
        )
    return cast(dict[str, Any], body)


@dataclass(frozen=True)
class _SseResult:
    events: tuple[str, ...]
    parts: tuple[dict[str, Any], ...]
    text: str


def _parse_sse(lines: list[str]) -> _SseResult:
    events: list[str] = []
    parts: list[dict[str, Any]] = []
    texts: list[str] = []
    name = "message"
    data_lines: list[str] = []
    for raw in [*lines, ""]:
        line = raw.rstrip("\r")
        if line.startswith(":") or line.startswith("id:"):
            continue
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
        elif line == "" and data_lines:
            _add_sse_data(name, "\n".join(data_lines), events, parts, texts)
            data_lines = []
            name = "message"
    return _SseResult(tuple(events), tuple(parts), "".join(texts))


def _add_sse_data(
    name: str,
    raw_data: str,
    events: list[str],
    parts: list[dict[str, Any]],
    texts: list[str],
) -> None:
    events.append(name)
    try:
        parsed: Any = json.loads(raw_data)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return
    data = cast(dict[str, Any], parsed)
    part = data.get("part")
    if isinstance(part, dict) and data.get("status") == "final":
        _add_sse_part(cast(dict[str, Any], part), parts, texts)
    raw_parts = data.get("parts")
    if name != "suggestion" and isinstance(raw_parts, list):
        for item in cast(list[Any], raw_parts):
            if isinstance(item, dict):
                _add_sse_part(cast(dict[str, Any], item), parts, texts)


def _add_sse_part(part: dict[str, Any], parts: list[dict[str, Any]], texts: list[str]) -> None:
    parts.append(part)
    if part.get("part_kind") == "text":
        texts.append(str(part.get("content", "")))


def _tool_return(parts: tuple[dict[str, Any], ...]) -> dict[str, Any] | None:
    for part in parts:
        if part.get("part_kind") == "tool-return" and part.get("tool_name") == _TOOL_NAME:
            content = part.get("content")
            if isinstance(content, str):
                try:
                    parsed: Any = json.loads(content)
                except ValueError:
                    parsed = content
                content = parsed
            return cast(dict[str, Any], content) if isinstance(content, dict) else {"raw": content}
    return None


def _check_tool_return(ret: dict[str, Any]) -> None:
    status = ret.get("status")
    if status in (None, "success"):
        return
    detail = ret.get("error") or ret.get("message") or status
    raise ConfigurationError(
        f"Flow Music could not create the song ({detail}).",
        charged="no",
        remediation_hint="Check the sound's prompt and run the plan again.",
    )


def _find_clip(body: dict[str, Any], clip_id: str) -> dict[str, Any] | None:
    clips = body.get("clips")
    if isinstance(clips, dict):
        clip = cast(dict[str, Any], clips).get(clip_id)
        return cast(dict[str, Any], clip) if isinstance(clip, dict) else None
    if isinstance(clips, list):
        for item in cast(list[Any], clips):
            if isinstance(item, dict):
                clip = cast(dict[str, Any], item)
                if clip.get("id") == clip_id:
                    return clip
    return None


def _clip_ready(clip: dict[str, Any]) -> bool:
    duration = clip.get("duration")
    status = cast(dict[str, Any], duration).get("status") if isinstance(duration, dict) else None
    has_url = bool(clip.get("wav_url") or clip.get("audio_url"))
    return has_url and status in (None, "completed")


def _read_balance(call: _Call) -> tuple[float | None, float | None]:
    try:
        response = call.send(
            "GET", "/__api/billing/credits", charged="no", label="the balance read"
        )
    except AuthMissingError:
        raise
    except GFlowError:
        return None, None
    if response.status_code == 401:
        raise AuthMissingError(
            "Flow Music refused the session (HTTP 401).", remediation_hint=_LOGIN_HINT
        )
    if not 200 <= response.status_code < 300:
        return None, None
    try:
        body: Any = response.json()
    except ValueError:
        return None, None
    if not isinstance(body, dict):
        return None, None
    body_map = cast(dict[str, Any], body)
    data = body_map.get("data")
    source = cast(dict[str, Any], data) if isinstance(data, dict) else body_map
    return _number(source.get("tokens_remaining")), _number(source.get("credits_remaining"))


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _cost_from_balance(
    before: tuple[float | None, float | None],
    after: tuple[float | None, float | None],
) -> Cost | None:
    before_tokens, before_credits = before
    after_tokens, after_credits = after
    if before_credits is not None and after_credits is not None:
        delta_credits = before_credits - after_credits
        if delta_credits > 0:
            return Cost(max(1, int(round(delta_credits))), "credits")
    if before_tokens is not None and after_tokens is not None:
        delta_tokens = before_tokens - after_tokens
        if delta_tokens > 0:
            return Cost(max(1, int(round(delta_tokens / _TOKENS_PER_CREDIT))), "credits")
    return None


def fit_wav(data: bytes, seconds: float) -> tuple[bytes, float]:
    """Trim or loop a PCM WAV to *seconds*; return the WAV bytes and its measured length."""
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            channels = source.getnchannels()
            sample_width = source.getsampwidth()
            framerate = source.getframerate()
            raw_frames = source.readframes(source.getnframes())
    except (wave.Error, EOFError, ValueError) as exc:
        raise WireFormatError(
            "Flow Music returned audio that is not a readable WAV file.",
            charged="maybe",
            remediation_hint="Run the plan again; if it persists, the clip format changed.",
        ) from exc
    bytes_per_frame = channels * sample_width
    if channels <= 0 or sample_width <= 0 or framerate <= 0 or bytes_per_frame <= 0:
        raise WireFormatError(
            "Flow Music returned a WAV file with invalid audio parameters.",
            charged="maybe",
        )
    whole = len(raw_frames) - (len(raw_frames) % bytes_per_frame)
    if whole <= 0:
        raise WireFormatError("Flow Music returned an empty WAV file.", charged="maybe")
    total_frames = whole // bytes_per_frame
    target_frames = max(1, round(seconds * framerate))
    if total_frames >= target_frames:
        selected = raw_frames[: target_frames * bytes_per_frame]
    else:
        repeats, remainder = divmod(target_frames, total_frames)
        selected = raw_frames[:whole] * repeats + raw_frames[: remainder * bytes_per_frame]
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(framerate)
        target.writeframes(selected)
    return output.getvalue(), target_frames / framerate
