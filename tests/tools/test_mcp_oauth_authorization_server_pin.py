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
