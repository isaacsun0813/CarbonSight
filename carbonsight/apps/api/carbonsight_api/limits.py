"""Refuse large or unsized request bodies before any of them is read."""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024


class BodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            refusal = _refusal(scope["method"], dict(scope["headers"]))
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _refusal(method: str, headers: dict[bytes, bytes]) -> JSONResponse | None:
    length = headers.get(b"content-length")
    # With Transfer-Encoding, the body is read by its chunks whatever Content-Length says.
    sized = b"transfer-encoding" not in headers and length is not None and length.isdigit()
    if method == "POST" and not sized:
        return JSONResponse({"detail": "Send a Content-Length header."}, status_code=411)
    if sized and int(length) > MAX_BODY_BYTES:
        return JSONResponse({"detail": f"Request body is over {MAX_BODY_BYTES} bytes."}, status_code=413)
    return None
