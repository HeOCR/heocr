"""Private-network adapter for the Immich machine-learning service."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from reader import Reader

STOCK = httpx.URL("http://immich-machine-learning:3003")
LIMIT = 32 * 1024 * 1024


async def ping(request):
    return PlainTextResponse("pong")


async def dispatch(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > LIMIT:
            raise HTTPException(413, "Request too large")
        body.extend(chunk)

    # Inspect a copy so forwarding preserves the original multipart boundary,
    # binary image, options, and fields the adapter does not know about.
    if request.method == "POST" and request.url.path == "/predict":
        async def receive():
            return {"type": "http.request", "body": bytes(body)}

        async with Request(request.scope, receive).form() as form:
            try:
                entries = json.loads(form.get("entries", "null"))
            except (ValueError, TypeError, RecursionError):
                raise HTTPException(422, "Invalid entries") from None
            if isinstance(entries, dict) and entries.keys() == {"ocr"}:
                image = form.get("image")
                if not isinstance(image, UploadFile):
                    raise HTTPException(422, "Missing preview image")
                async with request.app.state.slot:
                    result = await run_in_threadpool(request.app.state.reader, await image.read(), entries["ocr"])
                return JSONResponse(result)

    # Always use the fixed internal host, even for a path starting with //.
    path = request.scope["raw_path"]
    if request.scope["query_string"]:
        path += b"?" + request.scope["query_string"]
    headers = {k: v for k, v in request.headers.items() if k in ("content-type", "accept", "content-encoding")}
    try:
        outgoing = httpx.Request(request.method, STOCK.copy_with(raw_path=path), headers=headers, content=bytes(body))
        result = await request.app.state.client.send(outgoing)
    except httpx.RequestError:
        raise HTTPException(502, "Stock ML unavailable") from None
    headers = {k: v for k, v in result.headers.items() if k in ("content-type", "retry-after", "location")}
    return Response(result.content, status_code=result.status_code, headers=headers)


def create_app(reader_factory=Reader, transport=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.reader = reader_factory()
        app.state.slot = asyncio.Semaphore(1)
        async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=300) as client:
            app.state.client = client
            yield

    methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]
    return Starlette(lifespan=lifespan, routes=[Route("/ping", ping), Route("/{path:path}", dispatch, methods=methods)])


app = create_app()
