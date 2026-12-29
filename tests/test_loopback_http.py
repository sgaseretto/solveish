"""Local HTTP connection lifecycle and browser cache revalidation."""
import asyncio

import pytest
from starlette.testclient import TestClient

import dialeng.app as appmod
from dialeng.services.loopback_http import LoopbackHTTPMiddleware


def test_loopback_assets_revalidate_without_resending_script():
    client = TestClient(appmod.app, base_url="http://localhost", client=("127.0.0.1", 51000))
    url = appmod._static_asset_url("js/app.js")
    asset = client.get(url)
    assert asset.status_code == 200
    assert asset.headers["connection"] == "close"
    etag = asset.headers["etag"]
    cached = client.get(url, headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.content == b""
    assert cached.headers["etag"] == etag
    assert cached.headers["connection"] == "close"
    changed = client.get(url, headers={"If-None-Match": '"old-version"'})
    assert changed.status_code == 200 and changed.content == asset.content


@pytest.mark.parametrize(("kind", "version", "client", "headers", "close"), [
    ("http", "1.1", "127.0.0.1", [], True),
    ("http", "1.1", "::1", [], True),
    ("http", "1.1", "192.0.2.1", [], False),
    ("http", "1.1", "127.0.0.1", [(b"forwarded", b"for=192.0.2.1")], False),
    ("http", "1.1", "127.0.0.1", [(b"x-forwarded-proto", b"https")], False),
    ("http", "2", "127.0.0.1", [], False),
    ("websocket", "1.1", "127.0.0.1", [], False),
])
def test_only_direct_local_http11_closes(kind, version, client, headers, close):
    sent = []

    async def endpoint(scope, receive, send):
        if kind == "websocket":
            await send({"type": "websocket.accept"})
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message):
        sent.append(message)

    scope = {"type": kind, "client": (client, 50000), "http_version": version, "headers": headers}
    asyncio.run(LoopbackHTTPMiddleware(endpoint)(scope, None, send))
    if kind == "websocket":
        assert sent == [{"type": "websocket.accept"}]
    else:
        assert sent[0]["headers"] == ([(b"connection", b"close")] if close else [])
        assert sent[1]["body"] == b"ok"
