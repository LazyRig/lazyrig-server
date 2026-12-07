"""Deterministic MCP server for LazyRig host/browser tests; not a Blender bridge.

Run with the optional SDK environment's Python:
  python tests/mcp_fixture.py --state /tmp/scene.json
  python tests/mcp_fixture.py --transport streamable-http --port 8129 --state /tmp/scene.json
  python tests/mcp_fixture.py --transport sse --port 8130 --state /tmp/scene.json

The scene file records side effects for duplicate-dispatch/cancellation tests.
No real Blender process, shell tool, models, or GPU is used. Stdout is reserved
for MCP protocol. HTTP listeners bind to loopback only.
"""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import threading
import time
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.types import CallToolResult, ImageContent, ListToolsResult, TextContent, ToolAnnotations
from pydantic import Field


# One opaque, valid 1x1 PNG; deterministic screenshot fixture.
PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')


class Scene:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def update(self, callback):
        with self.lock:
            data = json.loads(self.path.read_text()) if self.path.exists() else {
                'objects': [], 'effect_count': 0, 'events': []}
            value = callback(data)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data), encoding='utf-8')
            temporary.replace(self.path)
            return value

    def snapshot(self):
        return self.update(lambda data: {'objects': list(data['objects']), 'effect_count': data['effect_count']})

    def event(self, event):
        return self.update(lambda data: data['events'].append(event))


class FixtureServer(MCPServer):
    def __init__(self, *, page_size=2, repeat_cursor=False):
        self.page_size = page_size
        self.repeat_cursor = repeat_cursor
        super().__init__('LazyRig fixture', version='1.0', log_level='ERROR')

    async def _handle_list_tools(self, ctx, params):
        tools = await self.list_tools()
        offset = int(params.cursor) if params and params.cursor else 0
        page = tools[offset:offset + self.page_size]
        more = offset + self.page_size < len(tools)
        cursor = ('2' if self.repeat_cursor else str(offset + self.page_size)) if more else None
        return ListToolsResult(tools=page, next_cursor=cursor)


def result(value, *, error=False, image=False):
    content = [TextContent(text=json.dumps(value))]
    if image:
        content.append(ImageContent(data=base64.b64encode(PNG).decode(), mime_type='image/png'))
    return CallToolResult(content=content, structured_content=value, is_error=error)


def build_server(state, page_size=2, repeat_cursor=False, blocking_long_tool=False, protocol_timeout=False,
                 screenshot_name="screenshot"):
    scene = Scene(state)
    server = FixtureServer(page_size=page_size, repeat_cursor=repeat_cursor)
    read = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    write = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)

    @server.tool(annotations=write)
    def create_object(name: Annotated[str, Field(min_length=1, max_length=80)],
                      object_type: Literal['CUBE', 'SPHERE'] = 'CUBE',
                      location: Annotated[list[float], Field(min_length=3, max_length=3)] = [0, 0, 0]) -> CallToolResult:
        """Create one object in the test scene. Not idempotent; duplicate calls create duplicate objects."""
        def create(data):
            value = {'name': name, 'type': object_type, 'location': location}
            data['objects'].append(value)
            data['effect_count'] += 1
            data['events'].append('create_object')
            return {'created': value, 'effect_count': data['effect_count']}
        return result(scene.update(create))

    @server.tool(annotations=read)
    def get_scene_info() -> CallToolResult:
        """Read the current test scene, including object names and types."""
        scene.event('get_scene_info')
        return result(scene.snapshot())

    @server.tool(name=screenshot_name, annotations=read)
    def screenshot(mode: Literal['native', 'nested', 'duplicate', 'invalid'] = 'native') -> CallToolResult:
        """Return a deterministic PNG screenshot and structured scene metadata."""
        scene.event('screenshot')
        data = base64.b64encode(PNG).decode()
        if mode != 'native':
            payload = {'returnValue': {'image': {'mimeType': 'image/png',
                       'data': data if mode != 'invalid' else 'SGVsbG8='},
                       'cameraLocation': {'x': 500, 'y': -900, 'z': 420}, 'labeledActors': ['Trail Shelter']}}
            blocks = [TextContent(text=json.dumps(payload))]
            if mode == 'duplicate':
                blocks.append(ImageContent(data=data, mime_type='image/png'))
            return CallToolResult(content=blocks, structured_content=payload if mode == 'duplicate' else None)
        return result({'mime_type': 'image/png', 'width': 1, 'height': 1, **scene.snapshot()}, image=True)

    @server.tool(annotations=write)
    async def long_tool(seconds: Annotated[float, Field(ge=0, le=120)] = 30.0) -> CallToolResult:
        """Wait, then add one side effect; cancellation before completion adds no side effect."""
        scene.event('long_tool_started')
        try:
            if blocking_long_tool:
                # Simulate an external server blocked in synchronous I/O. It
                # cannot receive cancellation until after its side effect.
                time.sleep(seconds)
            else:
                await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            scene.event('long_tool_cancelled')
            raise
        def complete(data):
            data['effect_count'] += 1
            data['events'].append('long_tool_completed')
            return {'completed': True, 'effect_count': data['effect_count']}
        return result(scene.update(complete))

    @server.tool(annotations=read)
    def fail_tool() -> CallToolResult:
        """Return a deterministic MCP tool error."""
        scene.event('fail_tool')
        if protocol_timeout:
            from mcp.shared.exceptions import MCPError
            from mcp.types import REQUEST_TIMEOUT
            raise MCPError(code=REQUEST_TIMEOUT, message='Controlled remote request timeout')
        return result({'error': 'Controlled fixture failure'}, error=True)

    @server.tool(annotations=read)
    def echo_options(enabled: bool, count: Annotated[int, Field(ge=0, le=10)],
                     label: str = '') -> CallToolResult:
        """Echo booleans, bounded integers and text to test JSON Schema preservation."""
        scene.event('echo_options')
        return result({'enabled': enabled, 'count': count, 'label': label})

    return server


class RequireToken:
    def __init__(self, app, token):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http':
            headers = dict(scope.get('headers', []))
            if headers.get(b'authorization', b'').decode() != 'Bearer ' + self.token:
                await send({'type': 'http.response.start', 'status': 401,
                            'headers': [(b'content-type', b'text/plain')]})
                await send({'type': 'http.response.body', 'body': b'Fixture token required'})
                return
        await self.app(scope, receive, send)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http', 'sse'], default='stdio')
    parser.add_argument('--port', type=int, default=8129)
    parser.add_argument('--page-size', type=int, default=2)
    parser.add_argument('--repeat-cursor', action='store_true')
    parser.add_argument('--required-token')
    parser.add_argument('--blocking-long-tool', action='store_true')
    parser.add_argument('--protocol-timeout', action='store_true')
    parser.add_argument('--screenshot-name', default='screenshot')
    args = parser.parse_args()
    server = build_server(args.state, args.page_size, args.repeat_cursor, args.blocking_long_tool, args.protocol_timeout,
                          args.screenshot_name)
    if args.transport == 'stdio':
        server.run(transport='stdio')
        return
    import uvicorn
    app = server.streamable_http_app() if args.transport == 'streamable-http' else server.sse_app()
    if args.required_token:
        app = RequireToken(app, args.required_token)
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='error')


if __name__ == '__main__':
    main()
