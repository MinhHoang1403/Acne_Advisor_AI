"""Hợp đồng cấu hình deploy công khai qua Cloudflare Tunnel (xem docs/DEPLOYMENT.md)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_tunnel_runs_only_in_public_profile_and_reads_token_from_env() -> None:
    service = _compose()["services"]["cloudflared"]

    # Không bật profile "public" thì `docker compose up` không chạy tunnel.
    assert service["profiles"] == ["public"]
    assert re.search(r"@sha256:[0-9a-f]{64}$", service["image"])
    assert ":latest" not in service["image"]
    # Token chỉ được lấy từ .env; không có giá trị cứng trong file đã commit.
    assert service["environment"]["TUNNEL_TOKEN"] == "${CLOUDFLARE_TUNNEL_TOKEN:-}"
    assert "ports" not in service
    assert service["depends_on"]["frontend"]["condition"] == "service_healthy"
    assert service["read_only"] is True and service["cap_drop"] == ["ALL"]


def test_other_services_are_never_published_beyond_localhost() -> None:
    for name, service in _compose()["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), name


def test_nginx_uses_cloudflare_client_ip_and_hides_api_docs() -> None:
    conf = (ROOT / "src" / "frontend" / "nginx.conf").read_text(encoding="utf-8")

    assert "set_real_ip_from 172.16.0.0/12;" in conf
    assert "real_ip_header CF-Connecting-IP;" in conf
    assert re.search(r"location ~ \^/api/\(docs\|redoc\|openapi\\\.json\)", conf)


def test_env_example_documents_public_deploy_settings_without_secrets() -> None:
    env = (ROOT / ".env.example").read_text(encoding="utf-8")

    for key in ("CLOUDFLARE_TUNNEL_TOKEN=", "GOOGLE_OAUTH_REDIRECT_URIS=", "COMPOSE_PROFILES="):
        assert key in env
    assert re.search(r"^CLOUDFLARE_TUNNEL_TOKEN=\s*$", env, flags=re.MULTILINE)
