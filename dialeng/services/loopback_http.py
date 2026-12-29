"""Connection handling for browsers talking directly to local Dialeng."""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class LoopbackHTTPMiddleware:
    """Keep expired local HTTP/1.1 sockets out of the browser's connection pool."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        client = scope.get("client")
        if (
            scope["type"] != "http"
            or scope.get("http_version") != "1.1"
            or not client
            or client[0] not in ("127.0.0.1", "::1")
            or any(name == b"forwarded" or name.startswith(b"x-forwarded-")
                   for name, _ in scope["headers"])
        ):
            await self.app(scope, receive, send)
            return

        async def send_local(message: Message) -> None:
            # Chromium can reuse an idle connection after Uvicorn has closed
            # its end. Signal closure explicitly, including on asset responses.
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["connection"] = "close"
            await send(message)

        await self.app(scope, receive, send_local)
