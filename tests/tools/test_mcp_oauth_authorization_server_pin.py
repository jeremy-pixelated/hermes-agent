"""``oauth.authorization_server`` and ``oauth.include_resource``: two opt-in per-server OAuth keys.

Microsoft Entra servers advertise the shared authority ``https://login.example/organizations/v2.0`` in
their RFC 9728 metadata, and that authority's document names the template issuer
``https://login.example/{tenantid}/v2.0``, which the exact-string check (RFC 8414 §3.3) rightly rejects. A
tenant authority publishes an exact issuer. ``oauth.authorization_server`` pins one: it must share the
HTTPS origin of an advertised server, and the pinned value is then the only issuer accepted (strict, with
none of the origin-based leniency of the default path). Entra v2 also derives the audience from the scope and
rejects an RFC 8707 ``resource`` that does not match it, so ``oauth.include_resource: false`` omits that
parameter for the one server.

With neither key set nothing changes; those tests pin today's behaviour. Every server here is a fake behind
an ``httpx.MockTransport``; nothing leaves the process.
"""
from __future__ import annotations

import json
import re
import time
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

RESOURCE = "https://mcp.example/mcp"
PRM_URL = "https://mcp.example/.well-known/oauth-protected-resource/mcp"
HOST = "https://login.example"
TENANT = "00000000-0000-0000-0000-000000000000"
OTHER_TENANT = "other-tenant"
SHARED = f"{HOST}/organizations/v2.0"  # what the resource advertises
PINNED = f"{HOST}/{TENANT}/v2.0"  # what the user pins
TEMPLATE_ISSUER = f"{HOST}/{{tenantid}}/v2.0"  # what the shared authority's document names
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


def _asm(issuer, segment):
    base = f"{HOST}/{segment}"
    return {"issuer": issuer, "authorization_endpoint": f"{base}/oauth2/v2.0/authorize",
            "token_endpoint": f"{base}/oauth2/v2.0/token", "registration_endpoint": f"{base}/register",
            "device_authorization_endpoint": f"{base}/oauth2/v2.0/devicecode",
            "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"],
            "grant_types_supported": ["authorization_code", "refresh_token", DEVICE_GRANT],
            "authorization_response_iss_parameter_supported": True}


def _entra_docs(tenant_issuer=PINNED):
    """Entra's two authorities, each document served at the OIDC well-known location of its authority."""
    return {"/organizations/v2.0/.well-known/openid-configuration": _asm(TEMPLATE_ISSUER, "organizations"),
            f"/{TENANT}/v2.0/.well-known/openid-configuration": _asm(tenant_issuer, TENANT)}


class _World:
    """The resource, its protected-resource metadata and the authorization server(s), behind one transport."""

    def __init__(self, httpx, docs=None, advertised=(SHARED,), authority_down=False):
        self.httpx, self.docs, self.advertised = httpx, docs if docs is not None else _entra_docs(), list(advertised)
        self.authority_down = authority_down  # the authorization server's host raises instead of answering
        self.hits = []  # (method, url, parsed body)

    def urls(self, method=None):
        return [url for m, url, _ in self.hits if method in (None, m)]

    def bodies(self, suffix):
        return [body for _, url, body in self.hits if urlsplit(url).path.endswith(suffix)]

    def __call__(self, request):
        url, path = str(request.url), urlsplit(str(request.url)).path
        content = request.content.decode() if request.content else ""
        body = json.loads(content) if content.startswith("{") else {k: v[0] for k, v in parse_qs(content).items()}
        self.hits.append((request.method, url, body))
        j = lambda status, doc, **headers: self.httpx.Response(status, json=doc, headers=headers, request=request)
        if url == RESOURCE:
            if request.headers.get("Authorization") in ("Bearer AT-1", "Bearer AT-2"):
                return j(200, {"ok": True})
            return j(401, {}, **{"WWW-Authenticate": f'Bearer resource_metadata="{PRM_URL}"'})
        if url == PRM_URL:
            return j(200, {"resource": RESOURCE, "authorization_servers": self.advertised})
        if urlsplit(url).netloc == "login.example":
            if self.authority_down:
                raise RuntimeError("authorization server unreachable")
            if path in self.docs and request.method == "GET":
                return j(200, self.docs[path])
            if path.endswith("/register"):
                return j(201, {"client_id": "dcr-1", "redirect_uris": ["http://127.0.0.1:1/cb"],
                               "token_endpoint_auth_method": "none", "response_types": [],
                               "grant_types": ["authorization_code", "refresh_token", DEVICE_GRANT]})
            if path.endswith("/devicecode"):
                return j(200, {"device_code": "dev-1", "user_code": "ABCD-EFGH", "interval": 0.01, "expires_in": 30,
                               "verification_uri": f"{HOST}/device"})
            if path.endswith("/token"):
                refreshed = body.get("grant_type") == "refresh_token"
                return j(200, {"access_token": "AT-2" if refreshed else "AT-1", "token_type": "Bearer",
                               "expires_in": 3600, "refresh_token": "RT-2" if refreshed else "RT-1"})
        return j(404, {})


@pytest.fixture
def httpx():
    from tools.mcp_tool import sdk_httpx
    return sdk_httpx()


@pytest.fixture
def home(tmp_path, monkeypatch):
    from tools.mcp_oauth_manager import reset_manager_for_tests
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()
    return tmp_path


def _client_metadata():
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl
    return OAuthClientMetadata(redirect_uris=[AnyUrl("http://127.0.0.1:1/cb")], client_name="Hermes Agent")


def _provider(home, **kwargs):
    from tools.mcp_oauth import HermesTokenStorage
    from tools.mcp_oauth_manager import _HERMES_PROVIDER_CLS
    return _HERMES_PROVIDER_CLS(server_name="srv", server_url=RESOURCE, storage=HermesTokenStorage("srv"),
                                client_metadata=_client_metadata(), **kwargs)


async def _run_flow(home, world, *, iss=PINNED, **provider_kwargs):
    """One browser login through the SDK auth flow; returns the response, the redirect it asked for, the provider."""
    from tools.mcp_oauth import _authorization_code_result
    seen = {}

    async def redirect(url):
        seen["authorize_url"] = url
        seen["state"] = parse_qs(urlsplit(url).query)["state"][0]

    async def callback():
        return _authorization_code_result("code-1", seen["state"], iss=iss)

    provider = _provider(home, redirect_handler=redirect, callback_handler=callback, **provider_kwargs)
    httpx = world.httpx
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(world)) as client:
        response = await client.get(RESOURCE)
    return response, seen, provider


def _authorize_query(seen):
    return parse_qs(urlsplit(seen["authorize_url"]).query)


# ---------------------------------------------------------------------------
# Configuration values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [
    pytest.param(f"http://login.example/{TENANT}/v2.0", id="http"),
    pytest.param(f"login.example/{TENANT}/v2.0", id="no-scheme"),
    pytest.param("https:///v2.0", id="no-host"),
    pytest.param(f"https://user@login.example/{TENANT}/v2.0", id="username"),
    pytest.param(f"https://:secret@login.example/{TENANT}/v2.0", id="password"),
    pytest.param(f"{PINNED}?tenant=x", id="query"),
    pytest.param(f"{PINNED}#frag", id="fragment"),
    pytest.param("", id="empty"),
    pytest.param(42, id="not-a-string"),
])
def test_invalid_authorization_server_raises(home, value):
    with pytest.raises(ValueError, match="oauth.authorization_server"):
        _provider(home, authorization_server=value)


@pytest.mark.parametrize("value", ["false", "no", 0, 1, [], {}])
def test_non_boolean_include_resource_raises(home, value):
    with pytest.raises(ValueError, match="oauth.include_resource must be a boolean"):
        _provider(home, include_resource=value)


def test_valid_values_are_accepted(home):
    provider = _provider(home, authorization_server=PINNED, include_resource=False)
    assert provider._hermes_authorization_server == PINNED
    assert provider._hermes_include_resource is False


def test_provider_kwargs_carry_both_keys_from_the_oauth_block(home):
    from tools.mcp_oauth_provider import build_provider_kwargs, prepare_oauth_config
    cfg, storage = prepare_oauth_config("srv", RESOURCE, {"authorization_server": PINNED, "include_resource": False})
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
    assert (kwargs["authorization_server"], kwargs["include_resource"]) == (PINNED, False)
    cfg, storage = prepare_oauth_config("srv", RESOURCE, {})
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
    assert (kwargs["authorization_server"], kwargs["include_resource"]) == (None, True)


def _oauth_block_kwargs(oauth_block):
    from tools.mcp_oauth_provider import build_provider_kwargs, prepare_oauth_config
    cfg, storage = prepare_oauth_config("srv", RESOURCE, oauth_block)
    return build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)


def test_non_boolean_include_resource_in_the_oauth_block_reaches_the_provider_unchanged_and_raises(home):
    """The browser/connect path: a string such as "false" must not be coerced to the default on the way."""
    kwargs = _oauth_block_kwargs({"include_resource": "false"})
    assert kwargs["include_resource"] == "false"
    from tools.mcp_oauth_manager import _HERMES_PROVIDER_CLS
    with pytest.raises(ValueError, match="oauth.include_resource must be a boolean"):
        _HERMES_PROVIDER_CLS(server_name="srv", server_url=RESOURCE, **kwargs)


def test_null_include_resource_in_the_oauth_block_means_the_default(home):
    """``include_resource:`` with no value in YAML is None; sibling oauth keys treat that as unset."""
    from tools.mcp_oauth_manager import _HERMES_PROVIDER_CLS
    provider = _HERMES_PROVIDER_CLS(server_name="srv", server_url=RESOURCE,
                                    **_oauth_block_kwargs({"include_resource": None}))
    assert provider._hermes_include_resource is True
    assert "should_include_resource_param" not in vars(provider.context)  # the SDK's own rule stays in force


# ---------------------------------------------------------------------------
# Selecting the pinned authority
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("advertised", [
    pytest.param([SHARED], id="advertised-origin"),
    pytest.param(["https://elsewhere.example/", SHARED], id="second-of-several"),
    pytest.param([f"{HOST}:443/organizations/v2.0"], id="explicit-default-port"),
])
def test_pinned_authority_on_an_advertised_origin_is_selected(home, advertised):
    assert _provider(home, authorization_server=PINNED)._select_authorization_server(advertised) == PINNED


@pytest.mark.parametrize("advertised", [
    pytest.param(["https://elsewhere.example/organizations/v2.0"], id="other-host"),
    pytest.param([f"{HOST}:8443/organizations/v2.0"], id="other-port"),
    pytest.param(["http://login.example/organizations/v2.0"], id="other-scheme"),
    pytest.param(["https://user@login.example/organizations/v2.0"], id="userinfo"),
    pytest.param(["https://sub.login.example/organizations/v2.0"], id="subdomain"),
])
def test_pinned_authority_on_another_origin_is_not_selected(home, advertised):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="must share an advertised authorization server's HTTPS origin"):
        _provider(home, authorization_server=PINNED)._select_authorization_server(advertised)


def test_without_a_pin_the_first_advertised_server_is_selected(home):
    assert _provider(home)._select_authorization_server(["https://a.example/x", SHARED]) == "https://a.example/x"


# ---------------------------------------------------------------------------
# Browser flow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_authority_with_template_issuer_is_still_rejected_without_a_pin(home, httpx):
    """Today's behaviour, unchanged: the SDK's exact check refuses the template issuer."""
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    world = _World(httpx)
    with pytest.raises((OAuthFlowError, OAuthRegistrationError), match="issuer mismatch"):
        await _run_flow(home, world, iss=TEMPLATE_ISSUER)
    assert not (home / "mcp-tokens" / "srv.json").exists()


@pytest.mark.asyncio
async def test_pinned_tenant_authority_completes_login_where_the_shared_authority_fails(home, httpx):
    world = _World(httpx)
    response, seen, provider = await _run_flow(home, world, authorization_server=PINNED)

    assert response.status_code == 200
    assert seen["authorize_url"].startswith(f"{HOST}/{TENANT}/oauth2/v2.0/authorize?")
    assert str(provider.context.oauth_metadata.issuer) == PINNED
    assert provider.context.auth_server_url == PINNED
    # Discovery went to the pinned authority only; the shared one was never asked.
    assert not [url for url in world.urls() if "/organizations/" in url]
    assert ("POST", f"{HOST}/{TENANT}/oauth2/v2.0/token") in [(m, u) for m, u, _ in world.hits]
    # SEP-2352: credentials and tokens are bound to the pinned issuer, so the next 401 reuses them.
    assert json.loads((home / "mcp-tokens" / "srv.client.json").read_text())["issuer"] == PINNED
    assert json.loads((home / "mcp-tokens" / "srv.json").read_text())["access_token"] == "AT-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [
    pytest.param("https://login.other.example/" + TENANT + "/v2.0", id="different-host"),
    pytest.param("https://login.example:8443/" + TENANT + "/v2.0", id="different-port"),
])
async def test_pinned_authority_on_another_origin_than_any_advertised_server_is_rejected(home, httpx, pinned):
    from mcp.client.auth.exceptions import OAuthFlowError
    world = _World(httpx)
    with pytest.raises(OAuthFlowError, match="must share an advertised authorization server's HTTPS origin"):
        await _run_flow(home, world, authorization_server=pinned)
    # Nothing was sent to the pinned host and no client was registered.
    assert not [url for url in world.urls() if urlsplit(url).netloc != "mcp.example"]
    assert not (home / "mcp-tokens" / "srv.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("tenant_issuer", [
    pytest.param(f"{HOST}/{OTHER_TENANT}/v2.0", id="other-tenant"),
    pytest.param(f"{PINNED}/", id="trailing-slash"),
    pytest.param(HOST, id="origin-only"),
    pytest.param(TEMPLATE_ISSUER, id="template"),
])
async def test_pinned_authority_whose_document_names_another_issuer_is_rejected(home, httpx, tenant_issuer):
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    world = _World(httpx, _entra_docs(tenant_issuer))
    with pytest.raises((OAuthFlowError, OAuthRegistrationError), match="issuer mismatch"):
        await _run_flow(home, world, iss=tenant_issuer, authorization_server=PINNED)
    assert not [url for url in world.urls("POST") if url.endswith("/register")]
    assert not (home / "mcp-tokens" / "srv.json").exists()


@pytest.mark.asyncio
async def test_pinning_the_advertised_shared_authority_does_not_bypass_the_issuer_check(home, httpx):
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    with pytest.raises((OAuthFlowError, OAuthRegistrationError), match="issuer mismatch"):
        await _run_flow(home, _World(httpx), iss=TEMPLATE_ISSUER, authorization_server=SHARED)


PATH_SCOPED = f"{HOST}/mcp-issuer"
PATH_DOCS = {"/.well-known/oauth-authorization-server/mcp-issuer": _asm(HOST, "mcp-issuer")}


@pytest.mark.asyncio
async def test_without_a_pin_a_path_scoped_server_naming_its_origin_is_still_accepted(home, httpx):
    """The default path keeps its origin-based leniency (a document naming the origin of the advertised path)."""
    world = _World(httpx, PATH_DOCS, advertised=[PATH_SCOPED])
    response, _, provider = await _run_flow(home, world, iss=HOST)
    assert response.status_code == 200
    assert str(provider.context.oauth_metadata.issuer).rstrip("/") == HOST


@pytest.mark.asyncio
async def test_pinned_authority_gets_no_origin_based_leniency(home, httpx):
    """The same document is refused once the server is pinned: with a key set the issuer must match exactly."""
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    world = _World(httpx, PATH_DOCS, advertised=[PATH_SCOPED])
    with pytest.raises((OAuthFlowError, OAuthRegistrationError), match="issuer mismatch"):
        await _run_flow(home, world, iss=HOST, authorization_server=PATH_SCOPED)
    assert not (home / "mcp-tokens" / "srv.json").exists()


# ---------------------------------------------------------------------------
# include_resource (browser flow)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resource_is_sent_by_default_in_the_authorization_and_token_requests(home, httpx):
    world = _World(httpx)
    _, seen, provider = await _run_flow(home, world, authorization_server=PINNED)
    assert _authorize_query(seen)["resource"] == [RESOURCE]
    assert [b["resource"] for b in world.bodies("/token")] == [RESOURCE]
    assert "should_include_resource_param" not in vars(provider.context)  # the SDK's own rule, untouched


@pytest.mark.asyncio
async def test_include_resource_false_omits_resource_from_the_authorization_and_token_requests(home, httpx):
    world = _World(httpx)
    response, seen, _ = await _run_flow(home, world, authorization_server=PINNED, include_resource=False)
    assert response.status_code == 200
    assert "resource" not in _authorize_query(seen)
    token_bodies = world.bodies("/token")
    assert len(token_bodies) == 1 and "resource" not in token_bodies[0]
    assert token_bodies[0]["grant_type"] == "authorization_code"


@pytest.mark.asyncio
@pytest.mark.parametrize("include_resource", [True, False])
async def test_include_resource_applies_to_the_refresh_request_too(home, httpx, include_resource):
    """A restored session whose access token is stale refreshes against the pinned authority's token endpoint."""
    storage = await _seed_tokens(PINNED, expires_in=0)
    await _seed_client(storage, PINNED)
    storage.save_oauth_metadata(_metadata(_asm(PINNED, TENANT)))
    world = _World(httpx)
    provider = _provider(home, authorization_server=PINNED, include_resource=include_resource)
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(world)) as client:
        # A protocol version of 2025-06-18 or later is what makes the SDK send ``resource`` on a cold refresh.
        assert (await client.get(RESOURCE, headers={"MCP-Protocol-Version": "2025-06-18"})).status_code == 200
    (refresh,) = world.bodies("/token")
    assert refresh["grant_type"] == "refresh_token"
    assert ("resource" in refresh) is include_resource


def _metadata(doc):
    from mcp.shared.auth import OAuthMetadata
    return OAuthMetadata.model_validate(doc)


# ---------------------------------------------------------------------------
# Cold start: stored state versus the pinned authority
# ---------------------------------------------------------------------------


async def _seed_tokens(issuer, *, expires_in=3600):
    from mcp.shared.auth import OAuthToken
    from tools.mcp_oauth import HermesTokenStorage
    storage = HermesTokenStorage("srv")
    storage.bind_issuer(issuer)
    await storage.set_tokens(OAuthToken(access_token="AT-0", token_type="Bearer", expires_in=expires_in,
                                        refresh_token="RT-0"))
    return storage


async def _seed_client(storage, issuer):
    from mcp.shared.auth import OAuthClientInformationFull
    await storage.set_client_info(OAuthClientInformationFull.model_validate({
        "client_id": "stored-client", "redirect_uris": ["http://127.0.0.1:1/cb"], "token_endpoint_auth_method": "none",
        "issuer": issuer}))


@pytest.fixture
def sdk_world(httpx, monkeypatch):
    """Route every ``AsyncClient`` the OAuth code opens for itself (and any the test opens) into a fake world."""
    real = httpx.AsyncClient

    def install(world):
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(world), **kw))
        return world
    return install


@pytest.mark.asyncio
async def test_stored_metadata_of_another_issuer_is_dropped_and_rediscovered_from_the_pinned_authority(
        home, httpx, sdk_world):
    storage = await _seed_tokens(f"{HOST}/{OTHER_TENANT}/v2.0")
    storage.save_oauth_metadata(_metadata(_asm(f"{HOST}/{OTHER_TENANT}/v2.0", OTHER_TENANT)))
    world = sdk_world(_World(httpx))
    provider = _provider(home, authorization_server=PINNED)

    await provider._initialize()

    assert str(provider.context.oauth_metadata.issuer) == PINNED
    assert provider.context.auth_server_url == PINNED
    assert not [url for url in world.urls() if OTHER_TENANT in url]
    # The refresh token was minted under the other issuer: Hermes' own binding strips it.
    assert provider.context.current_tokens.refresh_token is None
    assert "refresh_token" not in json.loads((home / "mcp-tokens" / "srv.json").read_text())


@pytest.mark.asyncio
async def test_stored_client_bound_to_another_issuer_is_dropped_with_its_tokens(home, httpx, sdk_world):
    storage = await _seed_tokens(f"{HOST}/{OTHER_TENANT}/v2.0")
    await _seed_client(storage, f"{HOST}/{OTHER_TENANT}/v2.0")
    sdk_world(_World(httpx))
    provider = _provider(home, authorization_server=PINNED)

    await provider._initialize()

    assert provider.context.client_info is None
    assert provider.context.current_tokens is None
    # Excluded from the running process only: the files are still there for a later sign-in to replace.
    assert (home / "mcp-tokens" / "srv.client.json").exists()
    assert json.loads((home / "mcp-tokens" / "srv.json").read_text())["refresh_token"] == "RT-0"


@pytest.mark.asyncio
async def test_stored_client_bound_to_the_pinned_issuer_is_kept(home, httpx, sdk_world):
    storage = await _seed_tokens(PINNED)
    await _seed_client(storage, PINNED)
    storage.save_oauth_metadata(_metadata(_asm(PINNED, TENANT)))
    world = sdk_world(_World(httpx))
    provider = _provider(home, authorization_server=PINNED)

    await provider._initialize()

    assert provider.context.client_info.client_id == "stored-client"
    assert provider.context.current_tokens.refresh_token == "RT-0"
    assert provider.context.auth_server_url == PINNED
    assert world.hits == []  # nothing to rediscover


@pytest.mark.asyncio
async def test_without_a_pin_stored_state_is_left_for_the_sdk_to_judge(home, httpx, sdk_world):
    """Today's behaviour: ``_initialize`` keeps a client bound to another issuer; the SDK's 401 branch decides."""
    storage = await _seed_tokens(f"{HOST}/{OTHER_TENANT}/v2.0")
    await _seed_client(storage, f"{HOST}/{OTHER_TENANT}/v2.0")
    storage.save_oauth_metadata(_metadata(_asm(f"{HOST}/{OTHER_TENANT}/v2.0", OTHER_TENANT)))
    sdk_world(_World(httpx))
    provider = _provider(home)

    await provider._initialize()

    assert provider.context.client_info.client_id == "stored-client"
    assert provider.context.current_tokens.access_token == "AT-0"
    assert str(provider.context.oauth_metadata.issuer) == f"{HOST}/{OTHER_TENANT}/v2.0"


@pytest.mark.asyncio
async def test_pinned_cold_start_discovers_the_pinned_authority_and_refreshes_against_it(home, httpx, sdk_world):
    await _seed_client(await _seed_tokens(PINNED, expires_in=0), PINNED)
    world = sdk_world(_World(httpx))
    provider = _provider(home, authorization_server=PINNED)
    async with httpx.AsyncClient(auth=provider) as client:
        assert (await client.get(RESOURCE)).status_code == 200
    assert f"{HOST}/{TENANT}/oauth2/v2.0/token" in world.urls("POST")
    assert not [url for url in world.urls() if "/organizations/" in url]


@pytest.mark.asyncio
@pytest.mark.parametrize("world_kwargs", [
    pytest.param({"docs": {}}, id="no-document"),
    pytest.param({"docs": _entra_docs(f"{HOST}/{OTHER_TENANT}/v2.0")}, id="issuer-mismatch"),
    pytest.param({"authority_down": True}, id="authority-unreachable"),
])
async def test_pinned_cold_start_never_refreshes_against_guessed_endpoints(home, httpx, sdk_world, world_kwargs):
    """With a pin, a failed pre-flight discovery is an error, not a silent fall back to ``{server}/token``."""
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    await _seed_client(await _seed_tokens(PINNED, expires_in=0), PINNED)  # refreshable: only discovery stands in the way
    world = sdk_world(_World(httpx, **world_kwargs))
    provider = _provider(home, authorization_server=PINNED)
    with pytest.raises((OAuthFlowError, OAuthRegistrationError, RuntimeError)):  # never a refresh instead
        async with httpx.AsyncClient(auth=provider) as client:
            await client.get(RESOURCE)
    assert not world.urls("POST")
    # A document naming another issuer is not kept for the next start either.
    from tools.mcp_oauth import HermesTokenStorage
    assert HermesTokenStorage("srv").load_oauth_metadata() is None


@pytest.mark.asyncio
async def test_without_a_pin_a_failed_cold_start_discovery_stays_non_fatal(home, httpx, sdk_world):
    """Today's behaviour: ``_initialize`` shrugs the failed pre-flight discovery off and lets the SDK carry on."""
    await _seed_tokens(PINNED)
    sdk_world(_World(httpx, authority_down=True))
    provider = _provider(home)

    await provider._initialize()  # no raise

    assert provider.context.oauth_metadata is None
    assert provider.context.current_tokens.access_token == "AT-0"


# ---------------------------------------------------------------------------
# Device flow (``hermes mcp login --flow device``)
# ---------------------------------------------------------------------------


async def _login_device(home, httpx, sdk_world, oauth_config, docs=None, advertised=(SHARED,)):
    from tools.mcp_oauth_device import login_device
    world = sdk_world(_World(httpx, docs, advertised))
    await login_device("srv", RESOURCE, oauth_config)
    return world


@pytest.mark.asyncio
async def test_device_login_with_a_pinned_tenant_authority_succeeds_where_the_shared_one_fails(home, httpx, sdk_world):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="issuer mismatch"):  # today's behaviour, no key set
        await _login_device(home, httpx, sdk_world, {})
    assert not (home / "mcp-tokens" / "srv.json").exists()

    world = await _login_device(home, httpx, sdk_world, {"authorization_server": PINNED})

    assert not [url for url in world.urls() if "/organizations/" in url]
    assert f"{HOST}/{TENANT}/oauth2/v2.0/devicecode" in world.urls("POST")
    assert json.loads((home / "mcp-tokens" / "srv.json").read_text())["access_token"] == "AT-1"
    assert json.loads((home / "mcp-tokens" / "srv.client.json").read_text())["issuer"] == PINNED


@pytest.mark.asyncio
async def test_device_login_rejects_a_pinned_authority_on_another_origin(home, httpx, sdk_world):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="must share an advertised authorization server's HTTPS origin"):
        await _login_device(home, httpx, sdk_world, {"authorization_server": f"https://login.other.example/{TENANT}/v2.0"})
    assert not (home / "mcp-tokens" / "srv.json").exists()


TRAILING_SLASH_DOCS = {f"/{TENANT}/v2.0/.well-known/openid-configuration": _asm(f"{PINNED}/", TENANT)}


@pytest.mark.asyncio
async def test_device_login_without_a_pin_tolerates_a_trailing_slash_on_the_issuer(home, httpx, sdk_world):
    """Today's behaviour: the default device path compares issuers root-slash-normalized."""
    world = await _login_device(home, httpx, sdk_world, {}, TRAILING_SLASH_DOCS, advertised=[PINNED])
    assert f"{HOST}/{TENANT}/oauth2/v2.0/devicecode" in world.urls("POST")
    assert json.loads((home / "mcp-tokens" / "srv.json").read_text())["access_token"] == "AT-1"


@pytest.mark.asyncio
async def test_device_login_with_a_pin_compares_the_issuer_exactly(home, httpx, sdk_world):
    """The very document the default path tolerates is refused once the server is pinned."""
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        await _login_device(home, httpx, sdk_world, {"authorization_server": PINNED}, TRAILING_SLASH_DOCS,
                            advertised=[PINNED])
    assert not (home / "mcp-tokens" / "srv.json").exists()


@pytest.mark.asyncio
async def test_device_login_sends_resource_by_default(home, httpx, sdk_world):
    world = await _login_device(home, httpx, sdk_world, {"authorization_server": PINNED})
    (authorization,) = world.bodies("/devicecode")
    (poll,) = world.bodies("/token")
    assert authorization["resource"] == RESOURCE and poll["resource"] == RESOURCE
    assert poll["grant_type"] == DEVICE_GRANT


@pytest.mark.asyncio
async def test_device_login_omits_resource_from_the_authorization_and_token_requests(home, httpx, sdk_world):
    world = await _login_device(home, httpx, sdk_world, {"authorization_server": PINNED, "include_resource": False})
    (authorization,) = world.bodies("/devicecode")
    (poll,) = world.bodies("/token")
    assert "resource" not in authorization and "resource" not in poll
    assert poll["grant_type"] == DEVICE_GRANT and poll["device_code"] == "dev-1"


@pytest.mark.asyncio
async def test_device_login_rejects_a_non_boolean_include_resource(home, httpx, sdk_world):
    with pytest.raises(ValueError, match="oauth.include_resource must be a boolean"):
        await _login_device(home, httpx, sdk_world, {"include_resource": "false"})


@pytest.mark.asyncio
async def test_device_login_treats_a_null_include_resource_as_the_default(home, httpx, sdk_world):
    world = await _login_device(home, httpx, sdk_world, {"authorization_server": PINNED, "include_resource": None})
    (authorization,) = world.bodies("/devicecode")
    assert authorization["resource"] == RESOURCE



# ===========================================================================
# The pin is an invariant: nothing secret leaves unless the metadata names the pinned issuer
# ===========================================================================
#
# The SDK picks several paths itself (no protected-resource metadata, no authorization-server metadata, a retry
# after a failed initialization) and falls back to endpoints guessed on the MCP origin. Every test below uses a
# PRE-REGISTERED client (client_id + client_secret from the oauth block, no dynamic registration) because that
# is the Entra case and the one where nothing else stands in the way, and asserts that no request carrying the
# client secret, an authorization code, a PKCE verifier or a refresh token reached any host.

SECRET = "SYNTHETIC-SECRET"
SENSITIVE_FIELDS = {"client_secret", "code", "code_verifier", "refresh_token"}
ORIGIN = "https://mcp.example"
PREREGISTERED = {"client_id": "configured-client", "client_secret": SECRET, "authorization_server": PINNED}
KINDS = [pytest.param("manager", id="manager-provider"), pytest.param("legacy", id="build_oauth_auth")]


class _Hit:
    def __init__(self, method, url, body, content, headers):
        self.method, self.url, self.body, self.content, self.headers = method, url, body, content, headers

    def __repr__(self):
        return f"{self.method} {self.url} fields={sorted(self.body)}"


class _LeakWorld:
    """A hostile-capable world: the resource's discovery documents can be missing, broken or its own, the
    authorization server can lack a registration endpoint or be down, and every token/registration POST would
    succeed, so a request that should not have been made shows up as a hit."""

    def __init__(self, httpx, *, prm="valid", prm_resource=RESOURCE, asm="valid", registration=False,
                 origin_asm=False, docs=None):
        self.httpx, self.prm, self.prm_resource, self.asm = httpx, prm, prm_resource, asm
        self.registration, self.origin_asm = registration, origin_asm
        self.docs = docs if docs is not None else _entra_docs()
        self.hits = []

    def urls(self, method=None):
        return [h.url for h in self.hits if method in (None, h.method)]

    def carrying_secrets(self):
        return [h for h in self.hits if set(h.body) & SENSITIVE_FIELDS or SECRET in h.content + h.url
                or h.headers.get("authorization", "").startswith("Basic")]

    def __call__(self, request):
        url, path, host = str(request.url), request.url.path, request.url.host
        content = request.content.decode() if request.content else ""
        body = json.loads(content) if content.startswith("{") else {k: v[0] for k, v in parse_qs(content).items()}
        self.hits.append(_Hit(request.method, url, body, content, dict(request.headers)))
        httpx = self.httpx
        j = lambda status, doc=None, **headers: httpx.Response(status, json=doc if doc is not None else {},
                                                                headers=headers, request=request)
        if request.method == "POST":
            if path.endswith("/token"):
                refreshed = body.get("grant_type") == "refresh_token"
                return j(200, {"access_token": "AT-2" if refreshed else "AT-1", "token_type": "Bearer",
                               "expires_in": 3600, "refresh_token": "RT-2" if refreshed else "RT-1"})
            if path.endswith("/register"):
                return j(201, {"client_id": "dcr-1", "redirect_uris": ["http://127.0.0.1:1/cb"],
                               "token_endpoint_auth_method": "none", "response_types": [], "grant_types": ["authorization_code"]})
            return j(404)
        if url == RESOURCE:
            if request.headers.get("Authorization") in ("Bearer AT-1", "Bearer AT-2"):
                return j(200, {"ok": True})
            return j(401, **{"WWW-Authenticate": f'Bearer resource_metadata="{PRM_URL}"'})
        if host == "mcp.example":
            if path.startswith("/.well-known/oauth-protected-resource"):
                return self._prm(j)
            if self.origin_asm and path in ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"):
                # ``origin_asm="claims-pin"``: the MCP origin names the pinned issuer but keeps its own endpoints
                return j(200, {"issuer": PINNED if self.origin_asm == "claims-pin" else ORIGIN, "authorization_endpoint": f"{ORIGIN}/authorize",
                               "token_endpoint": f"{ORIGIN}/token", "registration_endpoint": f"{ORIGIN}/register",
                               "response_types_supported": ["code"]})
            return j(404)
        if host == "login.example":
            if self.asm == "connect-error":
                raise httpx.ConnectError("authorization server unreachable", request=request)
            if self.asm == "5xx":
                return j(500)
            if self.asm == "valid" and path in self.docs:
                doc = dict(self.docs[path])
                if not self.registration:
                    doc.pop("registration_endpoint", None)
                return j(200, doc)
        return j(404)

    def _prm(self, j):
        if self.prm == "absent":
            return j(404)
        if self.prm == "5xx":
            return j(500)
        if self.prm == "invalid":
            return j(200, {"resource": RESOURCE})
        servers = [] if self.prm == "empty" else [SHARED]
        return j(200, {"resource": self.prm_resource, "authorization_servers": servers})


def _build(monkeypatch, kind, oauth_block=PREREGISTERED):
    """The provider exactly as production builds it: the manager for runtime, ``build_oauth_auth`` for the legacy API."""
    monkeypatch.setattr("tools.mcp_oauth._is_interactive", lambda: True)
    if kind == "legacy":
        from tools.mcp_oauth import build_oauth_auth
        from tools.mcp_oauth_manager import HermesMCPOAuthProvider
        provider = build_oauth_auth("srv", RESOURCE, dict(oauth_block))
        assert not isinstance(provider, HermesMCPOAuthProvider)  # the legacy MRO: mixin + SDK provider only
        return provider
    from tools.mcp_oauth_manager import get_manager
    return get_manager().get_or_build_provider("srv", RESOURCE, dict(oauth_block))


def _fake_login(provider, iss=None):
    """Redirect and callback handlers that never touch a browser. The callback carries no ``iss`` by default:
    the authorization response a relay or an authorization server that omits it would deliver, so the SDK's
    RFC 9207 check does not stand in the way and only the pin can."""
    from tools.mcp_oauth import _authorization_code_result
    seen = {}

    async def redirect(url):
        seen["authorize_url"] = url
        seen["state"] = parse_qs(urlsplit(url).query)["state"][0]

    async def callback():
        return _authorization_code_result("code-1", seen["state"], iss=iss)

    provider.context.redirect_handler, provider.context.callback_handler = redirect, callback
    return seen


async def _get(provider, httpx):
    async with httpx.AsyncClient(auth=provider) as client:  # routed into the world by ``sdk_world``
        return await client.get(RESOURCE)


async def _attempt(awaitable):
    """The exception the request ended in, or its response. Lets a test look at what was SENT before it looks at
    how the request ended, so an unfixed provider fails on the leak itself."""
    try:
        return await awaitable
    except Exception as exc:  # noqa: BLE001
        return exc


def _assert_refused(outcome, world, *, allow_posts=False):
    from mcp.client.auth.exceptions import OAuthFlowError
    _assert_nothing_leaked(world, allow_posts=allow_posts)
    assert isinstance(outcome, OAuthFlowError), outcome
    _names_key_and_server(outcome)


def _assert_nothing_leaked(world, *, allow_posts=False):
    assert world.carrying_secrets() == []
    if not allow_posts:
        assert world.urls("POST") == []


def _names_key_and_server(exc):
    assert "oauth.authorization_server" in str(exc) and "'srv'" in str(exc), str(exc)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("origin_asm", [pytest.param(True, id="origin-publishes-its-own-metadata"),
                                        pytest.param(False, id="origin-publishes-nothing")])
@pytest.mark.parametrize("prm", ["absent", "invalid", "empty"])
async def test_browser_login_without_usable_protected_resource_metadata_is_refused(
        home, httpx, sdk_world, monkeypatch, kind, origin_asm, prm):
    """No PRM (404 on every candidate), a PRM the SDK rejects, or one with an empty list used to send the SDK down
    its legacy path: the MCP origin became the authority and received the secret, code and verifier."""
    world = sdk_world(_LeakWorld(httpx, prm=prm, origin_asm=origin_asm))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_refused(outcome, world)
    assert "authorize_url" not in seen  # the browser was never opened


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("asm", ["absent", "5xx"])
async def test_browser_login_with_valid_prm_but_no_authorization_server_metadata_never_guesses_endpoints(
        home, httpx, sdk_world, monkeypatch, kind, asm):
    """The SDK would use ``{mcp-origin}/authorize`` and ``/token``; a pre-registered client needs no registration
    request, so nothing else stopped it."""
    world = sdk_world(_LeakWorld(httpx, asm=asm))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_refused(outcome, world)
    assert "authorize_url" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_browser_login_survives_a_transport_error_during_discovery_without_sending_anything(
        home, httpx, sdk_world, monkeypatch, kind):
    world = sdk_world(_LeakWorld(httpx, asm="connect-error"))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_nothing_leaked(world)
    assert isinstance(outcome, httpx.ConnectError), outcome
    assert "authorize_url" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_browser_login_with_a_server_error_on_protected_resource_metadata_sends_nothing(
        home, httpx, sdk_world, monkeypatch, kind):
    from mcp.client.auth.exceptions import OAuthFlowError
    world = sdk_world(_LeakWorld(httpx, prm="5xx", origin_asm=True))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_nothing_leaked(world)
    assert isinstance(outcome, OAuthFlowError), outcome
    assert "authorize_url" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_pinned_metadata_without_a_registration_endpoint_never_registers_on_the_mcp_origin(
        home, httpx, sdk_world, monkeypatch, kind):
    """No ``oauth.client_id``, and the pinned authority publishes no registration endpoint (Entra): the SDK would
    POST the registration to ``{mcp-origin}/register``. The message tells the user what to configure."""
    from mcp.client.auth.exceptions import OAuthFlowError
    world = sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, kind, {"authorization_server": PINNED})
    _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    assert not [url for url in world.urls("POST") if urlsplit(url).netloc == "mcp.example"]
    _assert_nothing_leaked(world)
    assert isinstance(outcome, OAuthFlowError) and "oauth.client_id" in str(outcome), outcome


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_pinned_login_with_a_preregistered_client_and_no_registration_endpoint_succeeds(
        home, httpx, sdk_world, monkeypatch, kind):
    """Positive control for the tests above: the gate lets the intended flow through, and the secret goes to the
    pinned authority's token endpoint only."""
    world = sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider, iss=PINNED)
    response = await _get(provider, httpx)
    assert response.status_code == 200
    assert seen["authorize_url"].startswith(f"{HOST}/{TENANT}/oauth2/v2.0/authorize?")
    assert [h.url for h in world.carrying_secrets()] == [f"{HOST}/{TENANT}/oauth2/v2.0/token"]
    assert world.carrying_secrets()[0].body["client_secret"] == SECRET


async def _seed_refreshable(*, with_metadata):
    """A stored login that is refreshable and expired, bound to the pinned issuer, as a restart finds it."""
    storage = await _seed_tokens(PINNED, expires_in=0)
    if with_metadata:
        storage.save_oauth_metadata(_metadata(_asm(PINNED, TENANT)))
    return storage


@pytest.mark.asyncio
async def test_refresh_with_stored_pinned_metadata_goes_to_the_pinned_token_endpoint(
        home, httpx, sdk_world, monkeypatch):
    await _seed_refreshable(with_metadata=True)
    world = sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, "manager")
    assert (await _get(provider, httpx)).status_code == 200
    assert [h.url for h in world.carrying_secrets()] == [f"{HOST}/{TENANT}/oauth2/v2.0/token"]
    assert world.carrying_secrets()[0].body["refresh_token"] == "RT-0"


@pytest.mark.asyncio
async def test_legacy_provider_refresh_with_stored_pinned_metadata_goes_to_the_pinned_token_endpoint(
        home, httpx, sdk_world, monkeypatch):
    """The legacy provider does not seed the token expiry on a cold load (the manager's provider does), so the
    refresh request is built directly, as the reviewer's probe did."""
    await _seed_refreshable(with_metadata=True)
    sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, "legacy")
    await provider._initialize()
    request = await provider._refresh_token()
    assert str(request.url) == f"{HOST}/{TENANT}/oauth2/v2.0/token"
    assert parse_qs(request.content.decode())["refresh_token"] == ["RT-0"]


@pytest.mark.asyncio
async def test_legacy_provider_never_refreshes_against_guessed_endpoints(home, httpx, sdk_world, monkeypatch):
    """``build_oauth_auth`` has no pre-flight discovery: with stored tokens and no stored metadata the SDK would
    refresh at ``{mcp-origin}/token`` with the refresh token and client secret."""
    await _seed_refreshable(with_metadata=False)
    world = sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, "legacy")
    await provider._initialize()
    provider.context.token_expiry_time = time.time() - 1  # what the manager's provider seeds on a cold load
    built = await _attempt(provider._refresh_token())  # the request the reviewer's probe built
    assert not hasattr(built, "url"), f"a refresh request to {getattr(built, 'url', None)} was built"
    _assert_refused(built, world)
    _assert_refused(await _attempt(_get(provider, httpx)), world)  # and the real request


FAILURES = [
    pytest.param({"asm": "absent"}, id="no-authorization-server-metadata"),
    pytest.param({"asm": "5xx"}, id="authorization-server-error"),
    pytest.param({"asm": "connect-error"}, id="authorization-server-unreachable"),
    pytest.param({"docs": _entra_docs(f"{HOST}/{OTHER_TENANT}/v2.0")}, id="issuer-mismatch"),
    pytest.param({"prm": "absent"}, id="no-protected-resource-metadata"),
    pytest.param({"prm": "invalid"}, id="invalid-protected-resource-metadata"),
    pytest.param({"prm": "empty"}, id="empty-authorization-server-list"),
    pytest.param({"prm_resource": "https://other.example/"}, id="protected-resource-names-another-server"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("world_kwargs", FAILURES)
async def test_a_failed_initialization_does_not_unlock_the_next_request(
        home, httpx, sdk_world, monkeypatch, world_kwargs):
    """The SDK sets ``_initialized`` before the pinned pre-flight discovery runs. The second request used to skip
    initialization and refresh at the guessed ``{mcp-origin}/token`` with the refresh token and client secret."""
    await _seed_refreshable(with_metadata=False)
    world = sdk_world(_LeakWorld(httpx, **world_kwargs))
    provider = _build(monkeypatch, "manager")
    outcomes = [await _attempt(_get(provider, httpx)) for _ in range(2)]  # same provider, consecutive requests
    _assert_nothing_leaked(world)  # first the property that matters: nothing was sent, on either request
    for outcome in outcomes:
        _assert_refused(outcome, world)
    assert str(outcomes[0]) == str(outcomes[1])  # the second request failed the same way
    assert provider._initialized is False
    # The stored login is untouched in memory-independent terms: nothing was written, nothing was sent.
    assert json.loads((home / "mcp-tokens" / "srv.json").read_text())["refresh_token"] == "RT-0"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_refresh_is_gated_on_the_pinned_metadata_even_when_initialization_is_marked_done(
        home, httpx, sdk_world, monkeypatch, kind):
    """The second, independent guard: the exact state the reviewer's probe reached (initialized, refreshable
    tokens, no metadata) still cannot refresh."""
    await _seed_refreshable(with_metadata=False)
    world = sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, kind)
    storage = provider.context.storage
    provider.context.current_tokens = await storage.get_tokens()
    provider.context.client_info = await storage.get_client_info()
    provider.context.token_expiry_time = time.time() - 1
    provider._initialized = True
    built = await _attempt(provider._refresh_token())
    assert not hasattr(built, "url"), f"a refresh request to {getattr(built, 'url', None)} was built"
    _assert_refused(built, world)
    _assert_refused(await _attempt(_get(provider, httpx)), world)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_code_exchange_and_authorization_request_are_gated_on_the_pinned_metadata(home, kind, monkeypatch):
    """Direct calls: the request builders themselves refuse, so no other caller can bypass the flow-level check."""
    from mcp.client.auth.exceptions import OAuthFlowError
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    provider.context.client_info = await provider.context.storage.get_client_info()
    built = await _attempt(provider._exchange_token_authorization_code("code-1", "v" * 43))
    assert not hasattr(built, "url"), f"an exchange request to {getattr(built, 'url', None)} was built"
    assert isinstance(built, OAuthFlowError) and "oauth.authorization_server" in str(built), built
    outcome = await _attempt(provider._perform_authorization())
    assert "authorize_url" not in seen  # the browser was not opened
    assert isinstance(outcome, OAuthFlowError) and "oauth.authorization_server" in str(outcome), outcome


@pytest.mark.asyncio
async def test_pinned_prefetch_rejects_a_protected_resource_that_names_another_server(
        home, httpx, sdk_world, monkeypatch):
    """The browser and device paths validate the PRM ``resource``; the pinned cold-start prefetch now does too."""
    await _seed_refreshable(with_metadata=False)
    world = sdk_world(_LeakWorld(httpx, prm_resource="https://other.example/"))
    provider = _build(monkeypatch, "manager")
    outcome = await _attempt(provider._initialize())
    _assert_refused(outcome, world)
    assert "does not match expected" in str(outcome)
    assert provider._initialized is False
    assert provider.context.protected_resource_metadata is None  # not adopted


@pytest.mark.asyncio
async def test_without_a_pin_the_prefetch_still_accepts_whatever_resource_the_metadata_names(
        home, httpx, sdk_world):
    """Today's behaviour, unchanged: the unpinned cold-start prefetch does not validate the PRM ``resource``."""
    await _seed_tokens(f"{HOST}/organizations/v2.0", expires_in=0)
    sdk_world(_LeakWorld(httpx, prm_resource="https://other.example/"))
    provider = _provider(home)
    await provider._initialize()
    assert str(provider.context.protected_resource_metadata.resource) == "https://other.example/"


@pytest.mark.asyncio
async def test_device_login_without_protected_resource_metadata_sends_nothing_secret(
        home, httpx, sdk_world):
    from mcp.client.auth.exceptions import OAuthFlowError
    from tools.mcp_oauth_device import login_device
    world = sdk_world(_LeakWorld(httpx, prm="absent", origin_asm=True))
    outcome = await _attempt(login_device("srv", RESOURCE, dict(PREREGISTERED)))
    _assert_nothing_leaked(world)
    assert isinstance(outcome, OAuthFlowError) and "oauth.authorization_server" in str(outcome), outcome


# ---------------------------------------------------------------------------
# Exact issuer comparison of stored state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("pin, stored_issuer, docs", [
    pytest.param(PINNED, f"{PINNED}/", None, id="path-issuer-with-a-trailing-slash"),
    pytest.param(HOST, f"{HOST}/", {"/.well-known/oauth-authorization-server": _asm(HOST, "root")},
                 id="root-issuer-with-a-trailing-slash"),
])
async def test_stored_metadata_differing_only_by_a_trailing_slash_is_not_the_pinned_issuer(
        home, httpx, sdk_world, pin, stored_issuer, docs):
    """Issuers are compared as strings (RFC 8414 §3.3); a slash makes another identifier. The stored document is
    dropped and the pinned authority asked again; the SDK's root-slash alias is not applied to a pin."""
    storage = await _seed_tokens(pin)
    storage.save_oauth_metadata(_metadata(_asm(stored_issuer, TENANT)))
    world = sdk_world(_LeakWorld(httpx, docs=docs))
    provider = _provider(home, authorization_server=pin)
    await provider._initialize()
    assert str(provider.context.oauth_metadata.issuer) == pin
    assert world.urls("GET")  # rediscovered, not reused


# ---------------------------------------------------------------------------
# Spellings of oauth.authorization_server
# ---------------------------------------------------------------------------

_IDN = "b\u00fccher.example"


@pytest.mark.parametrize("written, canonical", [
    pytest.param(f"https://LOGIN.example/{TENANT}/v2.0", PINNED, id="uppercase-host"),
    pytest.param(f"HTTPS://login.example/{TENANT}/v2.0", PINNED, id="uppercase-scheme"),
    pytest.param(f"https://login.example:443/{TENANT}/v2.0", PINNED, id="explicit-default-port"),
    pytest.param(f"https://login.example./{TENANT}/v2.0", PINNED, id="trailing-dot"),
    pytest.param(f"{HOST}/{{tenantid}}/v2.0", f"{HOST}/%7Btenantid%7D/v2.0", id="raw-braces"),
    pytest.param(f"https://{_IDN}/t", "https://xn--bcher-kva.example/t", id="unicode-host"),
    pytest.param("https://[0:0:0:0:0:0:0:1]/t", "https://[::1]/t", id="expanded-ipv6"),
])
def test_a_non_canonical_spelling_is_rejected_with_the_accepted_one(home, written, canonical):
    with pytest.raises(ValueError, match=re.escape(f"oauth.authorization_server must be written in its canonical form: {canonical}")):
        _provider(home, authorization_server=written)


@pytest.mark.parametrize("written", [
    pytest.param(f"{HOST}:99999/{TENANT}/v2.0", id="port-out-of-range"),
    pytest.param(f"{HOST}:abc/{TENANT}/v2.0", id="port-not-a-number"),
    pytest.param("https://[::1/t", id="unbalanced-bracket"),
])
def test_an_invalid_url_is_rejected_at_construction_naming_the_key(home, written):
    with pytest.raises(ValueError, match="oauth.authorization_server"):
        _provider(home, authorization_server=written)


@pytest.mark.parametrize("written", [
    pytest.param(PINNED, id="tenant"),
    pytest.param(HOST, id="origin-only"),
    pytest.param(f"{HOST}/", id="origin-with-slash"),
    pytest.param(f"{HOST}/{TENANT}/v2.0/", id="path-with-trailing-slash"),
    pytest.param(f"{HOST}:8443/{TENANT}/v2.0", id="non-default-port"),
    pytest.param(f"{HOST}/%7Btenantid%7D/v2.0", id="percent-encoded-braces"),
    pytest.param("https://xn--bcher-kva.example/t", id="punycode-host"),
    pytest.param("https://[::1]/t", id="compressed-ipv6"),
])
def test_a_canonical_spelling_is_accepted_and_equals_what_the_sdk_prints_for_an_issuer(home, written):
    """The claim behind 'canonical': the SDK's metadata issuer prints back exactly the configured string."""
    assert _provider(home, authorization_server=written)._hermes_authorization_server == written
    assert str(_metadata(_asm(written, TENANT)).issuer) == written


# ---------------------------------------------------------------------------
# Reload behaviour
# ---------------------------------------------------------------------------


def test_a_changed_pin_is_not_applied_to_a_provider_the_manager_already_cached(home, monkeypatch):
    """Documented behaviour: the manager rebuilds a cached provider only when the server URL changes."""
    from tools.mcp_oauth_manager import get_manager
    monkeypatch.setattr("tools.mcp_oauth._is_interactive", lambda: True)
    manager, other = get_manager(), f"{HOST}/{OTHER_TENANT}/v2.0"
    first = manager.get_or_build_provider("srv", RESOURCE, {"authorization_server": PINNED})
    assert manager.get_or_build_provider("srv", RESOURCE, {"authorization_server": other}) is first
    assert first._hermes_authorization_server == PINNED
    manager.evict("srv")  # what a restart amounts to
    assert manager.get_or_build_provider("srv", RESOURCE, {"authorization_server": other})._hermes_authorization_server == other


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_browser_login_does_not_accept_a_resource_origin_document_that_names_the_pinned_issuer(
        home, httpx, sdk_world, monkeypatch, kind):
    """The MCP origin cannot stand in for the pinned authority by copying its issuer into its own document."""
    from mcp.client.auth.exceptions import OAuthFlowError
    world = sdk_world(_LeakWorld(httpx, prm="absent", origin_asm="claims-pin"))
    provider = _build(monkeypatch, kind)
    seen = _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_nothing_leaked(world)
    assert isinstance(outcome, OAuthFlowError), outcome
    assert "authorize_url" not in seen


@pytest.mark.asyncio
async def test_pinned_prefetch_does_not_accept_a_resource_origin_document_that_names_the_pinned_issuer(
        home, httpx, sdk_world, monkeypatch):
    """Without protected-resource metadata the pre-flight discovery would look for the document on the MCP origin,
    where a document that copies the pinned issuer passes the issuer comparison and brings its own token endpoint."""
    await _seed_refreshable(with_metadata=False)
    world = sdk_world(_LeakWorld(httpx, prm="absent", origin_asm="claims-pin"))
    provider = _build(monkeypatch, "manager")
    outcomes = [await _attempt(_get(provider, httpx)) for _ in range(2)]
    for outcome in outcomes:
        _assert_refused(outcome, world)
    assert not [url for url in world.urls() if "/.well-known/oauth-authorization-server" in url
                and urlsplit(url).netloc == "mcp.example"]  # the origin was not even asked for a document


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_refused_request_does_not_wedge_the_provider(home, httpx, sdk_world, monkeypatch, kind):
    """A request the pin refuses mid-flow must release the SDK's lock: the next request on the same provider has
    to be refused too, not wait for it."""
    import asyncio
    sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, kind, {"authorization_server": PINNED})  # no client: registration is attempted
    _fake_login(provider)
    for _ in range(3):
        outcome = await _attempt(asyncio.wait_for(_get(provider, httpx), 5))
        assert "oauth.client_id" in str(outcome), repr(outcome)


@pytest.mark.asyncio
async def test_a_failed_initialization_of_the_legacy_provider_does_not_unlock_the_next_request(
        home, httpx, sdk_world, monkeypatch):
    """The mixin enforces the same rule: ``_initialized`` stays False when initialization fails part-way."""
    await _seed_refreshable(with_metadata=False)
    sdk_world(_LeakWorld(httpx))
    provider = _build(monkeypatch, "legacy")

    def broken():
        raise OSError("metadata file unreadable")
    monkeypatch.setattr(provider.context.storage, "load_oauth_metadata", broken)
    with pytest.raises(OSError):
        await provider._initialize()
    assert provider._initialized is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("world_kwargs", [
    pytest.param({"asm": "absent"}, id="no-authorization-server-metadata"),
    pytest.param({"prm": "absent", "origin_asm": True}, id="no-protected-resource-metadata"),
])
async def test_pinned_login_without_metadata_never_registers_a_client_on_the_mcp_origin(
        home, httpx, sdk_world, monkeypatch, kind, world_kwargs):
    """No ``oauth.client_id`` and no usable metadata: the SDK's registration request goes to ``{mcp-origin}/register``."""
    world = sdk_world(_LeakWorld(httpx, **world_kwargs))
    provider = _build(monkeypatch, kind, {"authorization_server": PINNED})
    _fake_login(provider)
    outcome = await _attempt(_get(provider, httpx))
    _assert_refused(outcome, world)
