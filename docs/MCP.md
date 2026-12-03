# Use MCP tools in Chat

Chat can use tools offered by compatible Model Context Protocol (MCP) servers. The server you connect determines the available tools. One might let the model search a collection of documents. Another might let it inspect or edit an open project. Choose a connection for a conversation and review the tool name and arguments when the model requests a call. After approval, LazyRig runs the tool and returns the result to the model so it can continue.

Connections support **local commands (stdio)**, **Streamable HTTP**, and
**legacy SSE**. They run from the computer hosting LazyRig Server. An MCP process
or file path on your browser's computer is not automatically available to the
server computer.

## Set up and connect

1. Start LazyRig normally. The standard setup installs the MCP client for Chat.
   On an existing installation, the ordinary launcher adds it if needed.
2. Open **API & server → MCP connections → Manage MCP connections**. Choose
   **Add connection** to enter settings manually, or **Import** for an existing
   JSON configuration or `.mcpb` bundle. You can also open **MCP tools** (the plug
   button) in Chat and choose **Manage connections**.
3. Choose the connection type and supply the MCP server's launch command or URL.
   For a local command, put the executable in **Command** and its arguments in
   **Arguments** as a JSON array. Use an absolute executable path when possible.
   For HTTP or SSE, use the endpoint documented by that server.
4. Keep **Tool permissions → Ask before each call** for the first test. Add any
   required environment variables, headers, working directory or timeout under
   **Advanced**. Save the connection.
5. Click **Connect**. Saving or importing a configuration does not launch a
   process or connect to a service. A successful connection lists the tools
   advertised by that MCP server.
6. In Chat, open **MCP tools → Tools for this chat** and select the connected
   server. This choice belongs to the current conversation. Choose a model and
   export template that support tool calls.
7. Start with a small inspection request supported by the connected tools.
   Review the requested tool and arguments before allowing it.

LazyRig manages tool connections inside its ordinary server. Install or run the
external tool provider where it belongs. For example, a Blender integration can
require its own Blender add-on and a bridge. The connection points Chat to that
bridge.

## Connection walkthrough in Edge

Open API & server and choose Manage MCP connections.

![Open API & server and choose Manage MCP connections.](images/tutorial/v042-08-mcp-open-connections-manager.png)

For a local command, enter the executable and a JSON array of arguments supplied by your MCP provider. This form is illustrative.

![For a local command, enter the executable and a JSON array of arguments supplied by your MCP provider. This form is illustrative.](images/tutorial/v042-09-mcp-add-connection-local-example.png)

For an existing Streamable HTTP server, enter its MCP endpoint instead. This loopback address is illustrative.

![For an existing Streamable HTTP server, enter its MCP endpoint instead. This loopback address is illustrative.](images/tutorial/v042-10-mcp-add-connection-http-example.png)

Save the connection, then click Connect. Blender is shown here as an already-connected example.

![Save the connection, then click Connect. Blender is shown here as an already-connected example.](images/tutorial/v042-11-mcp-connected-blender.png)

Review the tools advertised by the connected provider.

![Review the tools advertised by the connected provider.](images/tutorial/v042-12-mcp-blender-tool-list.png)

In Chat, select the connected provider under Tools for this chat.

![In Chat, select the connected provider under Tools for this chat.](images/tutorial/v042-13-mcp-select-blender-in-chat.png)

For a first test, keep **Ask before each call** selected and inspect the tool request before approving it. The saved Blender example below uses automatic permissions, so no approval card is shown.

### Blender example: request and result

The original request asks Blender to build a low-poly woodland cottage. A later MCP call returns the viewport to the chat.

![Original woodland cottage request in LazyRig Chat](images/tutorial/v042-01-blender-original-cottage-request.png)

![Blender viewport returned through MCP in LazyRig Chat](images/tutorial/v042-03-blender-view-check-result.png)

## Connection settings

| Setting | Meaning |
| --- | --- |
| Local command | LazyRig launches the specified executable and exchanges MCP messages over its standard input/output. |
| Arguments | JSON array of separate command-line arguments, for example `["--port", "9000"]`. Do not put a whole shell command here. |
| Working directory | Optional directory on the LazyRig server's computer for the child process. |
| Environment | JSON object of environment-variable overrides required by the MCP server. |
| HTTP | Connect to an existing Streamable HTTP MCP endpoint. LazyRig does not launch the remote service. |
| Legacy SSE | Connect to the SSE endpoint of an older MCP server. |
| Headers | JSON object of HTTP headers, such as an authorization header required by the remote server. |
| Timeout | Maximum wait for an MCP operation, default 60 seconds. Increase it for tools that need longer. |
| Tool permissions | Ask before each call, or run automatically in every conversation that selects this connection. |

Commands are launched as an executable plus arguments, without an implicit
shell. A Python program normally needs the desired Python executable in Command
and the script path as its first argument. A server that needs Node, uv or another
runtime must have that runtime available on the LazyRig server's computer.

Existing environment/header secret values appear as `null` when editing. Keep
the `null` value to preserve that entry, replace it to change the value, or remove
the entry to delete it. Configuration is stored locally with LazyRig's server
data; it is not a shared service account or secret vault. Disconnect before
editing an active connection, then reconnect to apply its changes.

For a host in a VM or another machine, `localhost` refers to the LazyRig server's
environment. Use an address reachable from there. A service's ordinary REST API
or raw TCP port is not automatically an MCP endpoint. HTTP authentication uses
the configured headers; an interactive OAuth sign-in flow is not included in
this release.

## Import an MCP bundle

A `.mcpb` file packages an MCP server and its manifest. You can import one directly
in **MCP connections → Import → Bundle file** without unpacking it yourself:

1. Use **Choose a .mcpb file** or drop the file into the import area. Review its
   preview: name, version, author, runtime, compatibility notes and warnings.
2. Set the **Connection name** and fill in any **Connection settings** requested
   by the bundle, such as a directory, server address or API key. File and
   directory settings refer to paths on the **LazyRig server's computer**, not
   the browser's computer. Keep **Ask before each call** for the first test.
3. Choose **Install connection**. LazyRig validates and extracts the bundle's
   files into its server data and saves a disconnected connection. Uploading,
   previewing and installing do not run the bundled program or install its
   dependencies. Unsupported bundles cannot be installed; the preview explains
   the blocking condition.
4. Click **Connect** when ready to launch it. Then select it under **Tools for
   this chat**, just like a manually configured connection.

The preview checks whether the launch executable is available. If the required
runtime is missing, install it separately or use a bundle that includes a
compatible executable, then retry. Runtime-version requirements from the
manifest are displayed; their versions are not verified by running commands
during import. Node and ordinary Python bundles need their dependencies bundled
or already available to their configured runtime.

For a **uv** bundle, uv must already be available. A subsequent explicit
**Connect** may make uv download a Python runtime or resolve/install the
bundle's dependencies according to its project configuration. The bundle import
itself does not run uv. This behavior is distinct from importing a self-contained
Node, Python or binary bundle.

| Supported bundle feature | v0.42 behavior |
| --- | --- |
| Manifest versions | `0.1`, `0.2`, `0.3` and `0.4`. |
| Server types | `node`, `python`, `binary`, and `uv` with a `0.4` manifest. |
| uv launch configuration | Accepts explicit configuration or generates the managed launch from the bundle entry point when configuration is omitted. |
| Platform settings | Applies the matching platform override and checks the declared supported platforms against the LazyRig host. |
| User settings | String, number, boolean, file and directory fields; multiple values for string/file/directory fields. Required values and declared limits are checked. |
| Secrets | Sensitive values are not returned in previews or connection summaries. They are stored locally with the connection, not in an operating-system credential vault. |
| Signatures | Publisher identity and bundle signatures are **not verified**, including for signed bundles. The displayed author and file hash are metadata, not proof of origin. |
| Size limits | 64 MiB uploaded, 256 MiB expanded, 64 MiB per file, 1 MiB manifest and 20,000 archive entries. |

Sensitive bundle defaults stay hidden. When a field says it has a bundle default,
leave it blank to use that value or enter a replacement. When editing an installed
connection, keep each `[configured]` marker in its original field or argument
position to retain that private value. Environment and header entries still use
`null` to preserve saved values.

Bundles remain subject to the selected runtime, operating system, application
and MCP server requirements; accepting a manifest does not guarantee every
extension works unchanged. When you explicitly connect a local bundle, its
program runs with the LazyRig server account's permissions. Tool-call approval
does not sandbox that program.

Disconnect a bundle-created connection before removing it. Removal deletes the
installed files owned by that bundle. It does not remove separately installed runtimes or
undo changes made by its tools. Imported bundles are kept in the server data,
so include that data when backing up an installation.

Format reference: [MCP Bundle manifest specification](https://github.com/modelcontextprotocol/mcpb/blob/main/MANIFEST.md).

## Import an existing JSON configuration

**Import → JSON configuration** accepts the common `mcpServers` JSON shape. Review the
commands, URLs and environment values before importing. Imported connections
are saved disconnected; connect them explicitly, then select them in Chat.

This example illustrates a local executable and a Streamable HTTP server.
Replace the executable path and URL with those from the servers you installed:

```json
{
  "mcpServers": {
    "local-tools": {
      "command": "C:\\Tools\\my-mcp-server.exe",
      "args": []
    },
    "remote-tools": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Local entries may also specify `env` and `cwd`; HTTP/SSE entries may specify
`headers`. A legacy SSE entry uses `"type": "sse"` and the server's documented
SSE URL. The importer supports `transport` as an alternative to `type`.
Secret values entered during import are not displayed back in the connection
summary.

<a id="official-blender-lab-mcp-example"></a>

## Worked example with the official Blender Lab MCP server

Use the [official Blender Lab project](https://projects.blender.org/lab/blender_mcp)
and [Blender's setup guide](https://www.blender.org/lab/mcp-server/). It has two
parts: the Blender MCP add-on inside Blender, and a separate MCP server process.
Blender Lab’s MCP add-on for this example requires Blender **5.1 or newer**. Check its setup guide when choosing a version of the add-on and its companion server.

1. Add the official `https://lab.blender.org/` extensions repository in Blender,
   install and enable its MCP add-on, and start the add-on's connection service
   as described by Blender's guide. Keep Blender open with the scene you want
   to use.
2. Install the official MCP server in a **separate Python environment**. Keep
   its dependencies separate from LazyRig’s pinned MCP SDK so each application
   can use the versions it requires. If you already installed the official server
   separately, keep using that installation. Otherwise these
   commands create a sibling environment from the `lazyrig-server` folder.

   **Windows Command Prompt:**

   ```bat
   .venv\Scripts\python.exe -m venv ..\blender-mcp-env
   ..\blender-mcp-env\Scripts\python.exe -m pip install "git+https://projects.blender.org/lab/blender_mcp.git#subdirectory=mcp"
   ```

   **Linux:**

   ```sh
   .venv/bin/python -m venv ../blender-mcp-env
   ../blender-mcp-env/bin/python -m pip install "git+https://projects.blender.org/lab/blender_mcp.git#subdirectory=mcp"
   ```

   This source installation also requires Git. The executable it installs is
   named `blender-mcp`; use the executable from this official installation.
3. In LazyRig, import the following example after replacing the executable path
   with the one from that separate environment:

   ```json
   {
     "mcpServers": {
       "Blender Lab": {
         "command": "C:\\LazyRig\\blender-mcp-env\\Scripts\\blender-mcp.exe",
         "args": [],
         "env": {
           "BLENDER_MCP_HOST": "localhost",
           "BLENDER_MCP_PORT": "9876"
         }
       }
     }
   }
   ```

   On Linux, use the separate environment's absolute `bin/blender-mcp` path.
   Port `9876` is the add-on's internal TCP connection used by the official MCP
   process. Do not enter `http://localhost:9876` as LazyRig's MCP server URL.
4. Choose **Connect**. Open **View tools** on the connection to see its advertised tool names. In a **Chat & vision** conversation, use the plug button (**MCP tools**) and select **Blender Lab** under **Tools for this chat**.

### Try it with a Blender scene

Open a new **General** scene in Blender. In LazyRig, open **Chat & vision**, choose a model with tool-calling support, and select **Blender Lab** under **MCP tools → Tools for this chat**. Use **Ask before each call** to review tool arguments.

1. Ask the chat model to build a small scene. For example:

   > Make a low-poly woodland cottage with pine trees and a stepping-stone path.

2. Review the tool request and choose **Run tool** if it matches what you asked for.
3. When the scene is visible, ask for a viewport screenshot. The [example above](#blender-example-request-and-result) shows how the result appears in Chat.

If no approval card appears, check that **Blender Lab** is selected for this conversation and that the connection asks for approval. If tools are listed but the scene query fails, check the running Blender add-on and its port. Blender Lab documents the [tools available in its bridge](https://projects.blender.org/lab/blender_mcp/src/branch/main/readme_tools.rst). Other providers may expose different names.

## Approval and tool results

**Ask before each call** is the default for a connection. It applies even when a
tool describes itself as read-only. **Run automatically** allows tool execution
without a per-call prompt when that connection is selected for the conversation.
Use it only for a server and tools you intend to let the model operate.

An approval card in the conversation shows the server, tool and arguments.
Choose **Run tool** to approve once, or **Decline** to return a refusal to the model.
For a multi-step task, **Always allow [connection] in this chat** runs the current
call and approves later tools from the same connection in this conversation.
The choice survives a reload in this browser. To restore prompts, open the plug
icon, then **Tools for this chat → Ask each time** beside the connection.

To change the default for every chat that selects a connection, edit it under
**API & server → MCP connections → Tool permissions**.

The model receives the selected servers' tool definitions and the results of
executed calls. A remote tool server receives the arguments of the calls made
to it. Tool results can contain text, structured output or images; image analysis
requires a compatible vision-language model. A tool's advertised capability does
not guarantee the selected model can use it correctly.

If the model asks for a tool outside the selected catalog, Chat gives it one chance to choose an advertised name. A second unknown name ends tool use for the turn. Earlier tool results stay in the conversation.

Returned PNG, JPEG, WebP and GIF images appear in Chat. A compatible VLM receives
the image content; a text-only model receives an image marker. MCP tools can be
used alongside the existing conversation image tool.

### Tool limits

Under **API & server → Server settings → Chat tool limits**, set the limits once for every dashboard chat on this server. Each user message gets its own allowance. Calls to any selected MCP server and to the built-in image tools count toward the same limits.

| Limit | Default | What it counts |
| --- | ---: | --- |
| Tool rounds per turn | 64 | Model replies that request one or more tools |
| Tool calls per turn | 256 | Individual calls requested across those rounds |
| Tool calls per model reply | 32 | Individual calls requested together in one model reply |

For example, inspecting a scene, reading the result, then asking for a screenshot
uses two rounds and two calls. Requesting both tools in one reply uses one round
and two calls. Approving a call does not use another round.

Enter positive whole numbers and select **Save server settings**. To return to
64, 256 and 32, select **Restore default limits** and save. Existing and new
conversations use the saved values on their next message, including chats in
other browsers. A turn in progress keeps the values it started with.

If a batch exceeds a limit, Chat stops before executing any call from that
batch and keeps the previous results. Send a follow-up in the same conversation
to continue from those results.

Automatic context compaction also applies to the model requests between tool
calls. Tool definitions and results use context space. Instructions, pending
calls and the current user turn remain protected, so a single tool-heavy turn
can still exceed the available context. LazyRig reports that limit instead of
dropping unmatched tool results. Saved conversation history remains unchanged.

Stopping or disconnecting can interrupt communication, but cannot undo changes
already made by an external application. After an interrupted or timed-out call,
check the application before requesting the operation again. LazyRig does not
automatically replay an interrupted tool call after a restart. If a call's
execution state is unknown, Chat ends the turn immediately with one status card.
It does not submit more tools or another model request to explain the failure.
The interruption and possible effects remain in the conversation context for
subsequent messages.

**Timed out** means that no result arrived in time; it does not prove that the
external application did nothing. A local deadline names the configured wait
(60 seconds by default). An upstream MCP or transport timeout is identified
separately. **Response JSON** includes the tool call ID, timeout source, configured
timeout, elapsed execution time and whether effects are unknown. The elapsed time
excludes time queued behind another tool call.

For an unexpectedly slow call, check the external application's state and its
server/add-on logs before retrying. For work that is expected to take longer,
disconnect the connection and change **Advanced → Tool timeout (seconds)** before
reconnecting. Increasing the timeout does not fix a stalled or incompatible
application bridge.

## Troubleshooting and limits

| Symptom | Check |
| --- | --- |
| MCP dependency missing | Start LazyRig with its ordinary launcher to retry the client installation. Internet access or cached packages are needed on the first install. |
| Local command cannot start | Check the absolute executable path, argument array, working directory and required runtime on the server machine. |
| HTTP/SSE cannot connect | Check the transport, exact MCP endpoint, service process and required headers. |
| Tools connect but the model ignores them | Select the connection for this chat and use a model/export with tool-call support. |
| Blender tools fail | Keep Blender open, enable/start the official add-on, and check its host/port match the MCP server environment. |
| Tool call is waiting | Review the approval prompt, or inspect the connection's timeout and application state. |
| Tool returned an image but the model cannot interpret it | Select a compatible VLM and check the tool result format. |

This release implements MCP **tools** and conversation tool use. It does not expose
LazyRig as an MCP server for other agents, and does not implement MCP resources,
prompt templates, sampling or interactive OAuth. Existing OpenAI-compatible API
behavior remains documented in [API.md](API.md).

MCP reference: [official Python SDK](https://github.com/modelcontextprotocol/python-sdk).
