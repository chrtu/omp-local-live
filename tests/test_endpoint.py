import sys

from omp_local_live import main


def endpoint_url(monkeypatch, capsys, tmp_path, host: str, *flags: str) -> str:
    config = tmp_path / "config.toml"
    config.write_text(f'[server]\nhost = "{host}"\nport = 8765\n')
    monkeypatch.setattr(sys, "argv", ["omp-local-live", "--config", str(config), "endpoint", *flags])
    main()
    return capsys.readouterr().out.strip()


def test_endpoint_uses_the_configured_host(monkeypatch, capsys, tmp_path):
    assert endpoint_url(monkeypatch, capsys, tmp_path, "::1") == "http://[::1]:8765/v1"


def test_launchd_endpoint_is_always_the_loopback_socket(monkeypatch, capsys, tmp_path):
    assert endpoint_url(monkeypatch, capsys, tmp_path, "::1", "--launchd") == "http://127.0.0.1:8765/v1"
