"""``connect_via``: dial a fixed address (optionally through a proxy) while the URL host stays the name."""
import asyncio
import datetime as dt
import json
import ssl
from urllib.parse import urlsplit

import pytest
from truststore._ssl_constants import _original_SSLContext

from tests.tools.mcp.fixtures import (
    OAuthServerConfig,
    RunningFakeHttpMcpServer,
    RunningFakeOAuthServer,
    reset_mcp_state,
)
from tools.mcp.auth import HermesTokenStorage, login_device
from tools.mcp.connection import MCPServerTask, _ensure_mcp_sdk, sdk_httpx
from tools.mcp.manager import register_mcp_servers
from tools.mcp.transport import _build_mcp_http_client
from tools.registry import registry

HOST = "mcp.example.invalid"
LOOPBACK = {"address": "127.0.0.1"}
OK = "200 OK"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


async def _serve(seen: list, *replies: str, **listen):
    """Answer request N with ``replies[N]`` (status line plus extra headers), then with 200."""
    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        status = replies[len(seen)] if len(seen) < len(replies) else OK
        seen.append(head.decode())
        writer.write(f"HTTP/1.1 {status}\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".encode())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, **listen)
    return server, server.sockets[0].getsockname()[1]


def _client(url, connect_via, *, headers=None, ssl_verify=True, auth=None):
    assert _ensure_mcp_sdk()
    return _build_mcp_http_client(
        sdk_httpx(), url, headers=headers, timeout=5.0, ssl_verify=ssl_verify, client_cert=None,
        oauth_auth=auth, server_name="t", connect_via=connect_via)


def _at_host(url: str) -> str:
    return url.replace("127.0.0.1", HOST)


def test_dials_address_and_keeps_host_header():
    async def run():
        seen: list = []
        server, port = await _serve(seen)
        async with server:
            async with _client(f"http://{HOST}:{port}/mcp", LOOPBACK) as client:
                resp = await client.post(f"http://{HOST}:{port}/mcp")
        return resp, seen[0]

    resp, head = asyncio.run(run())
    assert resp.status_code == 200
    assert resp.request.url.host == HOST
    assert f"Host: {HOST}:" in head


def test_goes_through_proxy_when_configured():
    async def run():
        seen: list = []
        server, port = await _serve(seen)
        async with server:
            via = {"address": "10.9.8.7", "proxy": f"http://127.0.0.1:{port}"}
            async with _client(f"http://{HOST}/mcp", via) as client:
                resp = await client.post(f"http://{HOST}/mcp")
        return resp.status_code, seen[0]

    status, head = asyncio.run(run())
    assert status == 200
    assert head.startswith("POST http://10.9.8.7/mcp ")
    assert f"Host: {HOST}\r\n" in head


def test_request_resent_after_401_stays_on_the_pinned_path():
    class Retry(sdk_httpx().Auth):
        def auth_flow(self, request):
            response = yield request
            if response.status_code == 401:
                request.headers["Authorization"] = "Bearer fresh"
                yield request

    async def run():
        seen: list = []
        server, port = await _serve(seen, "401 Unauthorized")
        async with server:
            via = {"address": "10.9.8.7", "proxy": f"http://127.0.0.1:{port}"}
            async with _client(f"http://{HOST}/mcp", via, auth=Retry()) as client:
                resp = await client.post(f"http://{HOST}/mcp")
        return resp.status_code, seen

    status, seen = asyncio.run(run())
    assert status == 200
    assert [head.split("\r\n")[0] for head in seen] == ["POST http://10.9.8.7/mcp HTTP/1.1"] * 2
    assert "Authorization: Bearer fresh\r\n" in seen[1]


def test_same_host_redirect_keeps_authorization():
    async def run():
        seen: list = []
        server, port = await _serve(seen, "307 Temporary Redirect\r\nLocation: /mcp/")
        async with server:
            url = f"http://{HOST}:{port}/mcp"
            async with _client(url, LOOPBACK, headers={"Authorization": "Bearer secret"}) as client:
                resp = await client.post(url)
        return resp, seen

    resp, seen = asyncio.run(run())
    assert (resp.status_code, resp.url.host, resp.url.path) == (200, HOST, "/mcp/")
    assert "Authorization: Bearer secret\r\n" in seen[1]
    assert f"Host: {HOST}:" in seen[1]


def test_other_hosts_are_not_pinned():
    async def run():
        seen: list = []
        server, port = await _serve(seen)
        async with server:
            async with _client(f"http://{HOST}:{port}/mcp", {"address": "10.9.8.7"}) as client:
                resp = await client.get(f"http://127.0.0.1:{port}/other")
        return resp.status_code, seen[0]

    status, head = asyncio.run(run())
    assert status == 200
    assert head.startswith("GET /other ")


def _self_signed(tmp_path, name: str) -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now, key = dt.datetime.now(dt.UTC), ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Hermes Test")])
    cert = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    pem = tmp_path / "server.pem"
    pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return str(pem)


async def _connect_proxy(seen: list, port: int):
    """A CONNECT proxy that records the request line and tunnels to the local *port*."""
    async def pipe(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        writer.close()

    async def handle(reader, writer):
        seen.append((await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")[0])
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer), return_exceptions=True)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


@pytest.mark.parametrize("proxied", [False, True])
@pytest.mark.parametrize("host, ascii_host", [
    (HOST, HOST),
    ("xn--bcher-kva.invalid", "xn--bcher-kva.invalid"),
    ("BÜCHER.invalid", "xn--bcher-kva.invalid"),
    ("straße.invalid", "xn--strae-oqa.invalid"),
])
def test_tls_and_host_header_use_the_ascii_host_name_in_every_spelling(tmp_path, host, ascii_host, proxied):
    pem = _self_signed(tmp_path, ascii_host)
    context = _original_SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    sni: list = []
    context.sni_callback = lambda sock, name, ctx: sni.append(name)

    async def run():
        seen: list = []
        tunnels: list = []
        server, port = await _serve(seen, ssl=context)
        proxy, proxy_port = await _connect_proxy(tunnels, port)
        async with server, proxy:
            url = f"https://{host}:{port}/mcp"
            via = {"address": "10.9.8.7", "proxy": f"http://127.0.0.1:{proxy_port}"} if proxied else LOOPBACK
            async with _client(url, via, ssl_verify=pem) as client:
                resp = await client.post(url)
        assert tunnels == ([f"CONNECT 10.9.8.7:{port} HTTP/1.1"] if proxied else [])
        return resp.status_code, seen[0]

    status, head = asyncio.run(run())
    assert status == 200
    assert sni == [ascii_host]
    assert f"Host: {ascii_host}:" in head


@pytest.mark.parametrize("bad", [
    {"address": "not-an-ip"}, {"proxy": "http://127.0.0.1:1"}, "10.0.0.1", {}, "", False])
def test_bad_connect_via_fails_loud(bad):
    with pytest.raises(ValueError, match="connect_via"):
        _client(f"http://{HOST}/mcp", bad)


def test_unset_connect_via_changes_nothing():
    async def run():
        seen: list = []
        server, port = await _serve(seen)
        async with server:
            async with _client(f"http://127.0.0.1:{port}/mcp", None) as client:
                resp = await client.get(f"http://127.0.0.1:{port}/mcp")
        return resp.status_code

    assert asyncio.run(run()) == 200


def test_preflight_never_contacts_the_resolved_address():
    async def run():
        seen: list = []
        server, port = await _serve(seen, *[f"{OK}\r\nContent-Type: text/html"] * 3)
        async with server:
            ready = await MCPServerTask("t")._prepare_run({
                "url": f"http://127.0.0.1:{port}/mcp",
                "headers": {"Authorization": "Bearer secret"},
                "connect_via": {"address": "10.9.8.7"},
            })
        return ready, seen

    assert asyncio.run(run()) == (True, [])


@pytest.mark.parametrize("legacy_sse", [False, True])
def test_registered_server_is_reached_at_the_address(legacy_sse):
    with RunningFakeHttpMcpServer(app_host=HOST, legacy_sse=legacy_sse) as srv:
        register_mcp_servers({"pinned": {"url": _at_host(srv.url), "trust": "full", "connect_via": LOOPBACK}})
        entry = registry.get_entry("mcp__pinned__read_item")
        assert entry is not None
        assert json.loads(json.loads(entry.handler({"item_id": "a1"}))["result"])["item_id"] == "a1"


def test_oauth_metadata_prefetch_uses_the_pinned_path(hermes_home):
    from mcp.shared.auth import OAuthToken

    storage = HermesTokenStorage("t", hermes_home=hermes_home.path)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at", token_type="Bearer", expires_in=3600)))

    async def run():
        seen: list = []
        server, port = await _serve(seen)
        async with server:
            url = f"http://{HOST}:{port}/mcp"
            task = MCPServerTask("t")
            task._auth_type = "oauth"
            await task._build_oauth_auth(url, {"connect_via": LOOPBACK})._prefetch_oauth_metadata()
        return seen

    seen = asyncio.run(run())
    assert any(head.startswith("GET /.well-known/oauth-protected-resource") for head in seen)
    assert all(f"Host: {HOST}:" in head for head in seen)


def test_device_login_reaches_the_server_on_the_pinned_path(hermes_home):
    with RunningFakeHttpMcpServer() as srv, RunningFakeOAuthServer(OAuthServerConfig()) as oauth_srv:
        oauth_srv.config.resource_url = _at_host(srv.url)
        srv.faults.require_bearer = oauth_srv.config.access_token
        srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        assert urlsplit(oauth_srv.protected_resource_metadata_url).hostname == "127.0.0.1"  # not pinned

        asyncio.run(login_device("t", _at_host(srv.url), {}, connect_via=LOOPBACK))
        stored = asyncio.run(HermesTokenStorage("t", hermes_home=hermes_home.path).get_tokens())
    assert stored is not None and stored.access_token == oauth_srv.config.access_token
