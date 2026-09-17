"""CUJs: configure against a managed workspace, where an admin publishes the setup.

These run against the managed e2e workspace (`E2E_ADMIN_WORKSPACE`), which publishes a
CodingAgentConfig. They are the only journeys that exercise the managed config fetch end to end:
`ug configure` applies the admin config to every enabled agent without the personal agent
selector. The published config currently selects the `system.ai` Unity Catalog location, so the
generated agent configs carry that parent schema and let each agent discover models natively.
"""

import json
import tomllib

import pytest
from utils.terminal import AgentTerminal

MANAGED_PARENT_SCHEMA = "system.ai"


@pytest.mark.managed
@pytest.mark.claude
def test_ug_configure_managed_claude(live_session, workspace):
    """Scenario: run `ug configure` on a workspace that publishes a managed config.

    Expected: ug applies the admin config to every enabled agent without showing the
    personal agent selector, Claude's generated settings carry the admin's Unity Catalog parent
    schema without a static picker allow-list, and launching Claude reaches a real gateway prompt
    rather than the account-login flow.
    """
    session = live_session
    result = session.run("configure", "--workspace", workspace, "--skip-upgrade", timeout=240)
    assert "Select coding agents to configure:" not in result.stdout, result.stdout

    settings = json.loads((session.home / ".claude" / "ucode-settings.json").read_text())
    headers = settings["env"]["ANTHROPIC_CUSTOM_HEADERS"]
    assert f"Databricks-Model-Service-Parent-Schema: {MANAGED_PARENT_SCHEMA}" in headers
    assert "availableModels" not in settings
    assert "modelPicker" not in settings

    # Drive the real agent: with the managed models in place it must reach a usable
    # gateway prompt, not Claude's own login flow (boot asserts the latter never appears).
    with AgentTerminal(session, "claude", [str(session.binary), "claude"], "managed-claude") as tui:
        tui.boot()
        tui.check_input_and_exit()


@pytest.mark.managed
@pytest.mark.codex
def test_ug_configure_managed_codex(live_session, workspace):
    """Scenario: run `ug configure` on a workspace that publishes a managed config.

    Expected: ug applies the admin config to every enabled agent without showing the
    personal agent selector, Codex's generated provider config carries the admin's Unity Catalog
    parent schema without a static catalog, and launching Codex reaches a real gateway prompt
    rather than the account-login flow.
    """
    session = live_session
    result = session.run("configure", "--workspace", workspace, "--skip-upgrade", timeout=240)
    assert "Select coding agents to configure:" not in result.stdout, result.stdout

    config = tomllib.loads((session.home / ".codex" / "ucode.config.toml").read_text())
    headers = config["model_providers"]["Databricks"]["http_headers"]
    assert headers["Databricks-Model-Service-Parent-Schema"] == MANAGED_PARENT_SCHEMA
    assert not (session.home / ".ucode" / "codex-model-catalog.json").exists()

    with AgentTerminal(session, "codex", [str(session.binary), "codex"], "managed-codex") as tui:
        tui.boot()
        tui.check_input_and_exit()


@pytest.mark.managed
@pytest.mark.claude
def test_ug_configure_managed_is_idempotent(live_session, workspace):
    """Scenario: run the managed `ug configure` twice in the same session.

    Expected: each run, with no personal agent selector, applies the admin config identically, so
    a repeat configure neither duplicates, drops, nor rewrites Claude's managed source.
    """
    session = live_session
    runs = []
    for _ in range(2):
        result = session.run("configure", "--workspace", workspace, "--skip-upgrade", timeout=240)
        assert "Select coding agents to configure:" not in result.stdout, result.stdout
        settings = json.loads((session.home / ".claude" / "ucode-settings.json").read_text())
        runs.append(settings["env"]["ANTHROPIC_CUSTOM_HEADERS"])

    expected = f"Databricks-Model-Service-Parent-Schema: {MANAGED_PARENT_SCHEMA}"
    assert all(expected in headers for headers in runs)
    assert runs[0] == runs[1]


@pytest.mark.managed
@pytest.mark.claude
def test_ug_managed_config_launch_reuses_cache_within_ttl(live_session, workspace):
    """Scenario: after a managed `ug configure`, launch Claude within the cache TTL, then again
    after the cached read is backdated past it.

    Expected: configure stamps managed-config.json with a `published` outcome and a `retrieved_at`;
    a launch within the TTL is served from that cache and leaves the stamp untouched (no
    control-plane re-read), and once the stamp is backdated past the TTL the next launch reads fresh
    and advances it.
    """
    session = live_session
    cache = session.home / ".ucode" / "managed-config.json"

    session.run("configure", "--workspace", workspace, "--skip-upgrade", timeout=240)
    fresh = json.loads(cache.read_text())
    assert fresh["outcome"] == "published", fresh
    stamped = fresh["retrieved_at"]

    # A launch within the TTL reuses the cached read: the stamp must not move.
    with AgentTerminal(session, "claude", [str(session.binary), "claude"], "ttl-cache-hit") as tui:
        tui.boot()
        tui.check_input_and_exit()
    assert json.loads(cache.read_text())["retrieved_at"] == stamped

    # Backdate the stamp past the TTL; the next launch reads fresh and advances it.
    backdated = "2000-01-01T00:00:00+00:00"
    cache.write_text(json.dumps({**json.loads(cache.read_text()), "retrieved_at": backdated}))
    with AgentTerminal(session, "claude", [str(session.binary), "claude"], "ttl-expired") as tui:
        tui.boot()
        tui.check_input_and_exit()
    assert json.loads(cache.read_text())["retrieved_at"] != backdated
