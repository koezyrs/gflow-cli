"""Live `gflow audio generate` with Flow Music, through the installed CLI and MCP (#1539).

Opt-in: each test spends about 5 Flow Music credits (not Google Flow credits) and needs a
profile holding a Flow Music session (`gflow auth login --music`).

    GFLOW_CLI_E2E_RUN_MUSIC=1 GFLOW_CLI_E2E_PROFILE=<name> pytest -m e2e_music
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from tests.e2e.conftest import InstalledGFlow

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.e2e_music,
    pytest.mark.skipif(
        os.environ.get("GFLOW_CLI_E2E_RUN_MUSIC") != "1",
        reason="spends Flow Music credits: set GFLOW_CLI_E2E_RUN_MUSIC=1 and GFLOW_CLI_E2E_PROFILE",
    ),
]

_SECONDS = 8.0
_ID = "loop_bgm"


@pytest.fixture
def music_case(request: pytest.FixtureRequest) -> dict[str, Any]:
    installed = request.getfixturevalue("installed_gflow")
    env = request.getfixturevalue("e2e_env")
    assert isinstance(installed, InstalledGFlow)
    env.pop("GFLOW_MCP_NO_SPEND", None)  # an explicit paid opt-in; no-spend would hide the tool
    root = Path(env["GFLOW_CLI_OUTPUT_DIR"])
    plan = root / "plan.toml"
    plan.write_text(
        f'out = "sounds"\n[[sounds]]\nid = "{_ID}"\n'
        'prompt = "short calm looping village theme for a pixel art RPG, instrumental"\n'
        f'seconds = {_SECONDS}\nsource = "flow-music"\n',
        encoding="utf-8",
    )
    return {"installed": installed, "env": env, "root": root, "plan": plan}


def _assert_delivered(root: Path, report: dict[str, Any]) -> None:
    [sound] = report["sounds"]
    assert sound["status"] == "made", report
    assert sound["source"] == "flow-music"
    assert sound["cost"] == {"amount": 5, "unit": "credits"}  # the measured balance drop
    assert report["spent"] == 5
    assert report["spent_is_lower_bound"] is False
    assert sound["public_url"].startswith("https://")
    with wave.open(str(root / "sounds" / f"{_ID}.wav"), "rb") as clip:
        assert clip.getnchannels() >= 1
        assert abs(clip.getnframes() / clip.getframerate() - _SECONDS) <= 0.01
    manifest = json.loads((root / "sounds" / "manifest.json").read_text(encoding="utf-8"))
    record = manifest["sounds"][_ID]
    assert record["status"] == "made"
    assert record["requested_seconds"] == _SECONDS
    assert record["delivered_seconds"] == _SECONDS
    assert record["cost"] == sound["cost"]


def test_the_installed_cli_generates_a_flow_music_loop(music_case: dict[str, Any]) -> None:
    installed: InstalledGFlow = music_case["installed"]
    result = subprocess.run(
        [
            str(installed.gflow),
            "audio",
            "generate",
            str(music_case["plan"]),
            "--allow-public-clips",
            "--max-credits",
            "5",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=music_case["env"],
        timeout=900,
    )
    assert result.returncode == 0, result.stderr
    assert f"{_ID}.wav" in result.stderr  # progress goes to stderr, stdout stays JSON
    _assert_delivered(music_case["root"], json.loads(result.stdout))
    assert "access_token" not in result.stdout + result.stderr


def test_the_installed_mcp_tool_generates_a_flow_music_loop(music_case: dict[str, Any]) -> None:
    installed: InstalledGFlow = music_case["installed"]
    params = StdioServerParameters(
        command=str(installed.gflow), args=["mcp", "run"], env=music_case["env"]
    )

    async def call() -> dict[str, Any]:
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool(
                    "gflow_generate_audio",
                    {"plan": "plan.toml", "allow_public_clips": True, "max_credits": 5},
                )
                assert not result.is_error, result
                [content] = result.content
                assert isinstance(content, TextContent), content
                return json.loads(content.text)

    report = asyncio.run(call())
    assert report["status"] == "ok", report
    _assert_delivered(music_case["root"], report)
