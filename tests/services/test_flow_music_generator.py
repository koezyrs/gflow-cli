"""The Flow Music sound-generation adapter over a mocked HTTP transport."""

from __future__ import annotations

import io
import json
import wave
from typing import Any

import httpx
import pytest

from gflow_cli.auth.flow_music import FlowMusicSession
from gflow_cli.errors import (
    AuthMissingError,
    ConfigurationError,
    MediaDownloadError,
    NetworkError,
    ProfileLockedError,
    RateLimitError,
    TransportTimeoutError,
    WireFormatError,
)
from gflow_cli.services.sound_generators.flow_music import (
    FlowMusicSoundGenerator,
    fit_wav,
)
from gflow_cli.services.sound_plan import Cost, Sound

_SOUND = Sound("bgm", "calm looping adventure music", 2.0, source="flow-music")
_SESSION = FlowMusicSession(
    data={
        "access_token": "access-secret",
        "refresh_token": "refresh-secret",
        "expires_at": 9_999_999_999,
    }
)


def _wav(seconds: float, *, rate: int = 8000, channels: int = 1) -> bytes:
    frames = b"\x01\x02" * channels * round(seconds * rate)
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(frames)
    return output.getvalue()


def _sse(operation_id: str = "op-1", clip_id: str = "clip-1") -> bytes:
    ret = {"operation_id": operation_id, "clip_id": clip_id}
    lines = [
        "event: conversation_id",
        'data: {"id":"c1"}',
        "",
        "event: part",
        "data: "
        + json.dumps(
            {
                "status": "final",
                "part": {
                    "part_kind": "tool-return",
                    "tool_name": "audio__create_song",
                    "content": json.dumps(ret),
                },
            }
        ),
        "",
        "event: part",
        'data: {"status":"final","part":{"part_kind":"text","content":"made it"}}',
        "",
        "event: final",
        "data: {}",
        "",
    ]
    return ("\r".join(lines) + "\r\n").encode()


class FakeFlowMusic:
    """Answers the Flow Music wire: balance, tool call, stream, status, clip and download."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.balance: list[dict[str, Any]] = [
            {"data": {"credits_remaining": 90, "tokens_remaining": 1080}},
            {"data": {"credits_remaining": 85, "tokens_remaining": 1020}},
        ]
        self.status: dict[str, Any] = {"status": "complete"}
        self.clip: dict[str, Any] = {
            "clips": {
                "clip-1": {
                    "id": "clip-1",
                    "audio_url": "https://cdn.example/clip.m4a",
                    "wav_url": "https://cdn.example/clip.wav",
                    "duration": {"status": "completed", "seconds": 4.0},
                    "privacy": "unlisted",
                    "allow_public_use": True,
                }
            }
        }
        self.wav = _wav(4.0)
        self.tool_reply: dict[str, Any] = {"job_id": "job-1"}
        self.stream = _sse()
        self.download_status = 200

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.endswith("/__api/billing/credits"):
            body = self.balance.pop(0) if len(self.balance) > 1 else self.balance[0]
            return httpx.Response(200, json=body)
        if url.endswith("/__api/producer/tool-call"):
            return httpx.Response(200, json=self.tool_reply)
        if "/__api/messages/job-1/stream" in url:
            return httpx.Response(200, content=self.stream)
        if "/__api/audio-create-song-status/" in url:
            return httpx.Response(200, json=self.status)
        if url.endswith("/__api/clips"):
            return httpx.Response(200, json=self.clip)
        if url.startswith("https://cdn.example/"):
            return httpx.Response(self.download_status, content=self.wav)
        if url.endswith("/__api/user"):
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"detail": "unexpected"})

    def paths(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]


def _generator(
    fake: FakeFlowMusic,
    *,
    allow: bool = True,
    **kwargs: Any,
) -> FlowMusicSoundGenerator:
    kwargs.setdefault("session", _SESSION)
    kwargs.setdefault("balance_interval", 0.0)
    kwargs.setdefault("balance_timeout", 0.0)
    return FlowMusicSoundGenerator(
        allow_public_clips=allow,
        transport=httpx.MockTransport(fake),
        anon_key="anon-key",
        poll_interval=0.0,
        clip_interval=0.0,
        **kwargs,
    )


def test_missing_allow_public_clips_is_refused_before_any_request() -> None:
    fake = FakeFlowMusic()
    generator = _generator(fake, allow=False)
    with pytest.raises(ConfigurationError) as caught:
        generator.check(_SOUND)
    assert caught.value.charged == "no"
    assert "allow_public_clips" in caught.value.detail
    assert "--allow-public-clips" in (caught.value.remediation_hint or "")
    with pytest.raises(ConfigurationError):
        generator.generate(_SOUND)
    assert fake.requests == []


def test_influence_and_non_finite_length_are_refused() -> None:
    generator = FlowMusicSoundGenerator(allow_public_clips=True)
    with pytest.raises(ConfigurationError, match="influence"):
        generator.check(Sound("x", "x", 2.0, influence=0.2, source="flow-music"))
    with pytest.raises(ConfigurationError, match="finite"):
        generator.check(Sound("x", "x", float("inf"), source="flow-music"))


def test_expected_cost_is_five_credits_per_song() -> None:
    assert FlowMusicSoundGenerator().expected_cost(_SOUND) == 5


def test_a_song_is_created_downloaded_trimmed_and_recorded() -> None:
    fake = FakeFlowMusic()
    result = _generator(fake).generate(_SOUND)
    assert fake.paths() == [
        "GET /__api/billing/credits",
        "POST /__api/producer/tool-call",
        "GET /__api/messages/job-1/stream",
        "GET /__api/audio-create-song-status/op-1",
        "POST /__api/clips",
        "GET /clip.wav",
        "GET /__api/billing/credits",
    ]
    with wave.open(io.BytesIO(result.audio_bytes), "rb") as wav_file:
        assert wav_file.getnframes() == 2 * 8000  # trimmed from 4 s to 2 s
    record = result.provenance
    assert record.source == "flow-music"
    assert record.cost == Cost(5, "credits")
    assert record.requested_seconds == 2.0
    assert record.delivered_seconds == 2.0
    assert record.public_url == "https://cdn.example/clip.m4a"
    assert record.attribution == ""
    assert "Google Terms" in record.licence


def test_the_tool_call_carries_the_instrumental_lyrics_and_timestamp() -> None:
    fake = FakeFlowMusic()
    _generator(fake).generate(Sound("bgm", "space music", 75.0, source="flow-music"))
    call = next(r for r in fake.requests if r.url.path.endswith("/tool-call"))
    body = json.loads(call.content)
    assert body["part"]["tool_name"] == "audio__create_song"
    assert body["part"]["args"]["sound_prompt"] == "space music"
    assert body["part"]["args"]["title"] == "bgm"
    lyrics = body["client_context"]["lyrics_id_map"][body["part"]["args"]["lyrics_id"]]
    assert lyrics == "[Instrumental]\n[End - 1:15]"
    assert call.headers["authorization"] == "Bearer access-secret"


def test_a_short_clip_is_looped_to_the_requested_length() -> None:
    fake = FakeFlowMusic()
    fake.wav = _wav(1.0)
    result = _generator(fake).generate(Sound("bgm", "loop", 2.5, source="flow-music"))
    with wave.open(io.BytesIO(result.audio_bytes), "rb") as wav_file:
        assert wav_file.getnframes() == 2 * 8000 + 4000
    assert result.provenance.delivered_seconds == 2.5


def test_balance_delta_without_credits_uses_tokens() -> None:
    fake = FakeFlowMusic()
    fake.balance = [
        {"data": {"tokens_remaining": 1000}},
        {"data": {"tokens_remaining": 940}},
    ]
    result = _generator(fake).generate(_SOUND)
    assert result.provenance.cost == Cost(5, "credits")


def test_unknown_balance_leaves_cost_unstated() -> None:
    fake = FakeFlowMusic()
    fake.balance = [{}]
    result = _generator(fake).generate(_SOUND)
    assert result.provenance.cost is None


def test_public_url_falls_back_to_the_wav_url() -> None:
    fake = FakeFlowMusic()
    fake.clip["clips"]["clip-1"].pop("audio_url")
    result = _generator(fake).generate(_SOUND)
    assert result.provenance.public_url == "https://cdn.example/clip.wav"


def test_a_clip_without_wav_url_is_a_configuration_error() -> None:
    fake = FakeFlowMusic()
    fake.clip["clips"]["clip-1"].pop("wav_url")
    with pytest.raises(ConfigurationError, match="WAV") as caught:
        _generator(fake).generate(_SOUND)
    assert caught.value.charged == "maybe"


def test_a_failed_status_halts_with_a_configuration_error() -> None:
    fake = FakeFlowMusic()
    fake.status = {"status": "failed"}
    with pytest.raises(ConfigurationError, match="failed"):
        _generator(fake).generate(_SOUND)


def test_status_inside_data_is_read() -> None:
    fake = FakeFlowMusic()
    fake.status = {"data": {"status": "complete"}}
    assert _generator(fake).generate(_SOUND).provenance.source == "flow-music"


def test_a_status_poll_timeout_is_a_transport_timeout() -> None:
    fake = FakeFlowMusic()
    fake.status = {"status": "running"}
    generator = _generator(fake, poll_timeout=0.0)
    with pytest.raises(TransportTimeoutError):
        generator.generate(_SOUND)


def test_clip_polling_waits_for_completion_then_times_out() -> None:
    fake = FakeFlowMusic()
    fake.clip = {"clips": {"clip-1": {"duration": {"status": "processing"}}}}
    generator = _generator(fake, clip_timeout=0.0)
    with pytest.raises(TransportTimeoutError):
        generator.generate(_SOUND)


def test_clip_list_reply_is_accepted() -> None:
    fake = FakeFlowMusic()
    clip = fake.clip["clips"]["clip-1"]
    fake.clip = {"clips": [clip]}
    assert _generator(fake).generate(_SOUND).provenance.source == "flow-music"


def test_missing_tool_return_is_a_configuration_error() -> None:
    fake = FakeFlowMusic()
    fake.stream = b"event: final\r\ndata: {}\r\n\r\n"
    with pytest.raises(ConfigurationError, match="did not return a song"):
        _generator(fake).generate(_SOUND)


def test_tool_return_error_status_is_reported() -> None:
    fake = FakeFlowMusic()
    content = {"status": "error", "error": "blocked prompt"}
    lines = [
        "event: part",
        "data: "
        + json.dumps(
            {
                "status": "final",
                "part": {
                    "part_kind": "tool-return",
                    "tool_name": "audio__create_song",
                    "content": content,
                },
            }
        ),
        "",
        "event: final",
        "data: {}",
        "",
    ]
    fake.stream = ("\r".join(lines) + "\r\n").encode()
    with pytest.raises(ConfigurationError, match="blocked prompt"):
        _generator(fake).generate(_SOUND)


def test_incomplete_tool_return_is_a_wire_error() -> None:
    fake = FakeFlowMusic()
    fake.stream = _sse(clip_id="")
    with pytest.raises(WireFormatError, match="incomplete"):
        _generator(fake).generate(_SOUND)


def test_missing_job_id_is_a_wire_error() -> None:
    fake = FakeFlowMusic()
    fake.tool_reply = {}
    with pytest.raises(WireFormatError, match="job id"):
        _generator(fake).generate(_SOUND)


def test_download_failure_and_empty_download_are_media_download_errors() -> None:
    fake = FakeFlowMusic()
    fake.download_status = 404
    with pytest.raises(MediaDownloadError):
        _generator(fake).generate(_SOUND)
    fake = FakeFlowMusic()
    fake.wav = b""
    with pytest.raises(MediaDownloadError, match="empty"):
        _generator(fake).generate(_SOUND)


def test_download_transport_errors_map_to_typed_errors() -> None:
    fake = FakeFlowMusic()
    base = fake.__call__

    def boom(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example":
            raise httpx.ConnectError("down", request=request)
        return base(request)

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(boom),
        anon_key="anon-key",
        poll_interval=0.0,
        clip_interval=0.0,
    )
    with pytest.raises(MediaDownloadError):
        generator.generate(_SOUND)


def test_download_timeout_is_a_transport_timeout() -> None:
    fake = FakeFlowMusic()
    base = fake.__call__

    def slow(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example":
            raise httpx.ReadTimeout("slow", request=request)
        return base(request)

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(slow),
        anon_key="anon-key",
        poll_interval=0.0,
        clip_interval=0.0,
    )
    with pytest.raises(TransportTimeoutError):
        generator.generate(_SOUND)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, AuthMissingError),
        (403, ConfigurationError),
        (404, ConfigurationError),
        (429, RateLimitError),
        (500, NetworkError),
    ],
)
def test_http_refusals_map_to_typed_errors(status: int, error_type: type[Exception]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/billing/credits"):
            return httpx.Response(200, json={"data": {"credits_remaining": 10}})
        return httpx.Response(status, json={"detail": "nope"})

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(handler),
        anon_key="anon-key",
    )
    with pytest.raises(error_type):
        generator.generate(_SOUND)


def test_a_redirect_is_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/billing/credits"):
            return httpx.Response(200, json={})
        return httpx.Response(302, headers={"location": "https://elsewhere"})

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(handler),
        anon_key="anon-key",
    )
    with pytest.raises(ConfigurationError, match="redirect"):
        generator.generate(_SOUND)


def test_unreadable_json_is_a_wire_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/billing/credits"):
            return httpx.Response(200, json={})
        return httpx.Response(200, content=b"not json")

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(handler),
        anon_key="anon-key",
    )
    with pytest.raises(WireFormatError):
        generator.generate(_SOUND)


def test_a_request_timeout_is_a_transport_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(handler),
        anon_key="anon-key",
    )
    with pytest.raises(TransportTimeoutError) as caught:
        generator.generate(_SOUND)
    assert caught.value.charged == "no"


def test_a_stream_http_error_is_a_network_error() -> None:
    fake = FakeFlowMusic()
    base = fake.__call__

    def broken(request: httpx.Request) -> httpx.Response:
        if "/stream" in request.url.path:
            raise httpx.ReadError("reset", request=request)
        return base(request)

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(broken),
        anon_key="anon-key",
    )
    with pytest.raises(NetworkError):
        generator.generate(_SOUND)


def test_an_expired_session_is_refreshed_before_the_first_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    fake = FakeFlowMusic()
    session = FlowMusicSession(
        data={"access_token": "old", "refresh_token": "r1", "expires_at": 1.0}
    )
    written: list[dict[str, Any]] = []

    def refresh(data: Any, *, anon_key: str, transport: Any = None) -> dict[str, Any]:
        assert anon_key == "anon-key"
        return {**data, "access_token": "new", "refresh_token": "r2", "expires_at": 9e18}

    monkeypatch.setattr(flow_auth, "refresh_flow_music_session", refresh)
    monkeypatch.setattr(
        flow_auth,
        "write_flow_music_session",
        lambda _dir, data: written.append(dict(data)),
    )
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=session,
        profile_dir=None,
        transport=httpx.MockTransport(fake),
        anon_key="anon-key",
        poll_interval=0.0,
        clip_interval=0.0,
    )
    generator.generate(_SOUND)
    tool_call = next(r for r in fake.requests if r.url.path.endswith("/tool-call"))
    assert tool_call.headers["authorization"] == "Bearer new"


def test_a_401_triggers_one_refresh_and_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    fake = FakeFlowMusic()
    base = fake.__call__
    calls = {"n": 0}

    def expire_once(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/producer/tool-call") and calls["n"] == 0:
            calls["n"] += 1
            return httpx.Response(401, json={"detail": "expired"})
        return base(request)

    monkeypatch.setattr(
        flow_auth,
        "refresh_flow_music_session",
        lambda data, *, anon_key, transport=None: {
            **data,
            "access_token": "new",
            "expires_at": 9e18,
        },
    )
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(expire_once),
        anon_key="anon-key",
        poll_interval=0.0,
        clip_interval=0.0,
    )
    assert generator.generate(_SOUND).provenance.source == "flow-music"
    assert calls["n"] == 1


def test_a_persistent_401_is_an_auth_missing_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "expired"})

    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=_SESSION,
        transport=httpx.MockTransport(handler),
        anon_key="anon-key",
    )
    with pytest.raises(AuthMissingError):
        generator.generate(_SOUND)


def test_missing_session_names_the_login_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    monkeypatch.setattr(flow_auth, "load_flow_music_session", lambda _dir: None)
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        profile_dir=tmp_path,
        transport=httpx.MockTransport(_unexpected_request),
    )
    with pytest.raises(AuthMissingError) as caught:
        generator.generate(_SOUND)
    assert "gflow auth login --music" in (caught.value.remediation_hint or "")


def test_a_session_without_access_token_is_refused() -> None:
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=FlowMusicSession(data={"refresh_token": "r"}),
        transport=httpx.MockTransport(_unexpected_request),
    )
    with pytest.raises(AuthMissingError, match="access token"):
        generator.generate(_SOUND)


def test_profile_resolution_errors_are_auth_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from gflow_cli import profile_store
    from gflow_cli.config import get_settings

    def none(*_args: Any, **_kwargs: Any) -> str:
        raise profile_store.NoProfilesError("none")

    monkeypatch.setattr(profile_store, "resolve_profile", none)
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        settings=get_settings(),
        transport=httpx.MockTransport(_unexpected_request),
    )
    with pytest.raises(AuthMissingError, match="No profile"):
        generator.generate(_SOUND)

    def ambiguous(*_args: Any, **_kwargs: Any) -> str:
        raise profile_store.NoDefaultProfileError(["a", "b"])

    monkeypatch.setattr(profile_store, "resolve_profile", ambiguous)
    with pytest.raises(AuthMissingError, match="default profile"):
        generator.generate(_SOUND)


def test_a_profile_session_renews_under_the_profile_lease(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    fake = FakeFlowMusic()
    renewed: list[tuple[Any, dict[str, Any]]] = []

    def renew(profile_dir: Any, data: Any, *, anon_key: str, transport: Any = None) -> Any:
        renewed.append((profile_dir, dict(data)))
        return {**data, "access_token": "new", "expires_at": 9e18}

    monkeypatch.setattr(flow_auth, "renew_profile_session", renew)
    monkeypatch.setattr(flow_auth, "refresh_flow_music_session", pytest.fail)
    session = FlowMusicSession(
        data={"access_token": "old", "refresh_token": "r", "expires_at": 1.0}
    )
    generator = _generator(fake, session=session, profile_dir=tmp_path)
    generator.generate(_SOUND)
    assert renewed == [(tmp_path, {"access_token": "old", "refresh_token": "r", "expires_at": 1.0})]
    tool_call = next(r for r in fake.requests if r.url.path.endswith("/tool-call"))
    assert tool_call.headers["authorization"] == "Bearer new"


def test_a_failed_renewal_stops_before_the_song_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    fake = FakeFlowMusic()

    def locked(*_args: Any, **_kwargs: Any) -> Any:
        raise ProfileLockedError("profile in use")

    monkeypatch.setattr(flow_auth, "renew_profile_session", locked)
    session = FlowMusicSession(
        data={"access_token": "old", "refresh_token": "r", "expires_at": 1.0}
    )
    generator = _generator(fake, session=session, profile_dir=tmp_path)
    with pytest.raises(ProfileLockedError):
        generator.generate(_SOUND)
    assert not any(r.url.path.endswith("/tool-call") for r in fake.requests)


def test_a_failure_after_the_request_is_accepted_may_be_charged() -> None:
    fake = FakeFlowMusic()
    base = fake.__call__

    def handler(request: httpx.Request) -> httpx.Response:
        if "/__api/audio-create-song-status/" in str(request.url):
            fake.requests.append(request)
            return httpx.Response(429, json={"detail": "slow down"})
        return base(request)

    generator = _generator(fake)
    generator.transport = httpx.MockTransport(handler)
    with pytest.raises(RateLimitError) as caught:
        generator.generate(_SOUND)
    assert caught.value.charged == "maybe"
    assert "clip-1" in caught.value.remediation_hint


def test_an_unreadable_download_points_at_the_paid_clip() -> None:
    fake = FakeFlowMusic()
    fake.wav = b"not a wav file"
    with pytest.raises(WireFormatError) as caught:
        _generator(fake).generate(_SOUND)
    assert caught.value.charged == "maybe"
    assert "https://cdn.example/clip.m4a" in caught.value.remediation_hint


def test_a_failed_balance_read_after_download_keeps_the_sound() -> None:
    fake = FakeFlowMusic()
    base = fake.__call__
    reads = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/__api/billing/credits"):
            reads["n"] += 1
            if reads["n"] > 1:
                fake.requests.append(request)
                return httpx.Response(500, json={})
        return base(request)

    generator = _generator(fake)
    generator.transport = httpx.MockTransport(handler)
    result = generator.generate(_SOUND)
    assert result.provenance.cost is None


def test_a_profile_path_is_refused_before_any_request() -> None:
    fake = FakeFlowMusic()
    generator = _generator(fake, profile="x/../../other")
    with pytest.raises(ConfigurationError, match="not a profile name"):
        generator.generate(_SOUND)
    assert fake.requests == []


def test_anon_key_is_discovered_when_not_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gflow_cli.auth.flow_music as flow_auth

    fake = FakeFlowMusic()
    monkeypatch.setattr(flow_auth, "discover_anon_key", lambda transport=None: "discovered")

    def refresh(data: Any, *, anon_key: str, transport: Any = None) -> dict[str, Any]:
        assert anon_key == "discovered"
        return {**data, "access_token": "new", "expires_at": 9e18}

    monkeypatch.setattr(flow_auth, "refresh_flow_music_session", refresh)
    session = FlowMusicSession(
        data={"access_token": "old", "refresh_token": "r", "expires_at": 1.0}
    )
    generator = FlowMusicSoundGenerator(
        allow_public_clips=True,
        session=session,
        transport=httpx.MockTransport(fake),
        poll_interval=0.0,
        clip_interval=0.0,
    )
    assert generator.generate(_SOUND).provenance.source == "flow-music"


def test_fit_wav_rejects_invalid_audio() -> None:
    with pytest.raises(WireFormatError):
        fit_wav(b"not a wav", 2.0)
    empty = io.BytesIO()
    with wave.open(empty, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(8000)
    with pytest.raises(WireFormatError, match="empty"):
        fit_wav(empty.getvalue(), 2.0)
    broken_header = bytearray(_wav(1.0))
    broken_header[22] = 0  # zero channels
    with pytest.raises(WireFormatError):
        fit_wav(bytes(broken_header), 2.0)


def test_error_detail_shapes_are_read() -> None:
    from gflow_cli.services.sound_generators.flow_music import _error_detail

    request = httpx.Request("GET", "https://example.test")
    assert _error_detail(httpx.Response(400, json={"detail": "bad"}, request=request)) == "bad"
    assert (
        _error_detail(httpx.Response(400, json={"error": {"message": "inner"}}, request=request))
        == "inner"
    )
    assert _error_detail(httpx.Response(400, json=["nope"], request=request)) == ""
    assert _error_detail(httpx.Response(400, content=b"plain", request=request)) == ""


def test_parse_sse_ignores_comments_and_suggestions() -> None:
    from gflow_cli.services.sound_generators.flow_music import _parse_sse

    lines = [
        ": keepalive",
        "id: 7",
        "event: suggestion",
        'data: {"parts":[{"part_kind":"text","content":"chip"}]}',
        "",
        "event: part",
        "data: not-json",
        "",
    ]
    parsed = _parse_sse(lines)
    assert parsed.parts == ()
    assert parsed.text == ""


def test_check_sound_plan_refuses_flow_music_without_allow_flag(tmp_path: Any) -> None:
    from gflow_cli.errors import ConfigurationError as Err
    from gflow_cli.services.sound_generation import check_sound_plan

    plan = tmp_path / "plan.toml"
    plan.write_text(
        'out = "sounds"\n[[sounds]]\nid = "bgm"\nprompt = "music"\nseconds = 2\n'
        'source = "flow-music"\n',
        encoding="utf-8",
    )
    with pytest.raises(Err) as caught:
        check_sound_plan(plan)
    assert caught.value.charged == "no"
    assert "allow_public_clips" in caught.value.detail


def _unexpected_request(request: httpx.Request) -> httpx.Response:
    pytest.fail(f"unexpected request: {request.url}")


def test_a_late_booked_charge_is_still_measured() -> None:
    fake = FakeFlowMusic()
    fake.balance = [
        {"data": {"credits_remaining": 90, "tokens_remaining": 1080}},
        {"data": {"credits_remaining": 90, "tokens_remaining": 1080}},
        {"data": {"credits_remaining": 85, "tokens_remaining": 1020}},
    ]
    generator = _generator(fake, balance_timeout=5.0)
    assert generator.generate(_SOUND).provenance.cost == Cost(5, "credits")
    balance_reads = [r for r in fake.requests if r.url.path.endswith("/billing/credits")]
    assert len(balance_reads) == 3
