"""Tests for openpurr.main CLI flags and config subcommands."""

from __future__ import annotations

from typer.testing import CliRunner

from openpurr.main import app

runner = CliRunner()


class TestCLI:
    def test_version_flag(self):
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "openpurr " in result.stdout

    def test_config_set_key_equals_value(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / ".openpurr"
        monkeypatch.setattr("openpurr.config.CONFIG_PATH", cfg_file)
        monkeypatch.setattr("openpurr.config._find_local_config_path", lambda: None)

        result = runner.invoke(app, ["config", "set", "OPO_OLLAMA_THINK=true"])
        assert result.exit_code == 0
        assert "OPO_OLLAMA_THINK=true" in cfg_file.read_text()

    def test_config_set_key_space_value(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / ".openpurr"
        monkeypatch.setattr("openpurr.config.CONFIG_PATH", cfg_file)
        monkeypatch.setattr("openpurr.config._find_local_config_path", lambda: None)

        result = runner.invoke(app, ["config", "set", "reasoning_effort", "low"])
        assert result.exit_code == 0
        assert "OPO_REASONING_EFFORT=low" in cfg_file.read_text()

    def test_config_set_local_flag(self, monkeypatch, tmp_path):
        global_cfg = tmp_path / "global.openpurr"
        local_cfg = tmp_path / "repo" / ".openpurr"
        local_cfg.parent.mkdir()
        monkeypatch.setattr("openpurr.config.CONFIG_PATH", global_cfg)
        monkeypatch.setattr(
            "openpurr.config._target_local_config_path", lambda: local_cfg
        )

        result = runner.invoke(
            app, ["config", "set", "--local", "OPO_BASE=develop"]
        )
        assert result.exit_code == 0
        assert not global_cfg.exists()
        assert "OPO_BASE=develop" in local_cfg.read_text()

    def test_config_set_rejects_invalid_value(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / ".openpurr"
        monkeypatch.setattr("openpurr.config.CONFIG_PATH", cfg_file)
        result = runner.invoke(app, ["config", "set", "ollama_think=nope"])
        assert result.exit_code == 1

    def test_config_describe_shows_source_column(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / ".openpurr"
        cfg_file.write_text("OPO_MODEL=qwen3\n")
        monkeypatch.setattr("openpurr.config.CONFIG_PATH", cfg_file)
        monkeypatch.setattr("openpurr.config._find_local_config_path", lambda: None)
        monkeypatch.setenv("OPO_OLLAMA_THINK", "true")

        result = runner.invoke(app, ["config", "describe"])
        assert result.exit_code == 0
        assert "Source" in result.stdout
        assert "ollama_think" in result.stdout
        assert "reasoning_effort" in result.stdout
