# Automatic context compaction

LazyRig v0.41 and later can summarize older conversation exchanges before the model runs out of context. It works for the dashboard and OpenAI-compatible clients. It uses the current local model; no external service, API key or additional package is required.

Open **API & server → Server settings → Automatic context compaction** to configure it. Changes apply to new jobs; accepted jobs retain their settings snapshot.

| Setting | Default | Meaning |
| --- | --- | --- |
| Enabled | Yes | Apply the safeguard to new chat requests. |
| Start at | 75% | Prompt occupancy that triggers a compaction attempt. It may start earlier when the requested output needs more space. |
| Recent context target | 20% | Preferred recent-tail token target as a fraction of the trigger budget, not a promise to retain exactly 20% of the full context. |
| Preferred recent messages | 20 | Keep this many recent messages when they fit. This preference can shrink to reserve output and summary space. |
| Protected first messages | 3 | Preserve the first messages, counting the server's implicit system prompt when used. Tool groups are kept whole. |
| Summary tokens | 2,048 | Maximum summary output, reduced for small context windows or limited remaining room. |
| Compaction timeout | 1,800 seconds | Maximum total compaction time, within the existing overall request deadline. |

All system instructions, the latest user message and everything following it, image-bearing messages, unresolved tool calls and orphan tool results stay protected. Completed tool calls and their results are retained or summarized as complete groups. The server counts the actual rendered text template and tool definitions, reserves the client's output allowance, and leaves a small additional margin.

Older eligible exchanges are summarized with thinking and tools disabled. An oversized transcript is processed in bounded chunks that each fit the model window; the previous summary is carried into the next chunk. The implementation permits at most 16 summary passes in one compaction attempt. It does not sample or silently discard sections of the selected transcript. Summaries are lossy: details can be omitted or misstated by the model. The original browser and server histories remain available.

The resulting prompt is tokenized again. An empty, incomplete, ineffective or oversized summary is not committed. If protected input alone cannot fit, reduce the latest input, tool definitions or output allowance, or configure a larger context supported by the export and runtime. A cancelled or failed compaction does not erase the original transcript.

Chat keeps the full transcript and sends the most recent checkpoint IDs with it. LazyRig chooses the longest exact saved prefix, then appends the remaining messages verbatim. Each saved summary appears once in the transcript. The server counts the recovered prompt again using the current model, context limit and output allowance.

Without a checkpoint ID, API requests can reuse summaries under matching model, template, response format, tools, system-prompt mode and retention settings. Changing device placement, context limit or output allowance permits reuse of a current-format checkpoint. The optional `context_checkpoint_ids` field accepts up to 16 IDs returned by the server. An explicit ID can carry a saved summary across a model change, including one created by an earlier build. The server verifies the original prefix, the ID derived from that prefix and the stored summary, and the rows required by the current hard-retention policy. The summary enters the new prompt as historical context. Editing a covered message invalidates that checkpoint.

When the recovered input crosses the compaction threshold, LazyRig can continue with the counted prompt if a further summary cannot make room and the input, requested output and safety margin already fit. A native context overflow still requires a shorter prompt before retrying.

Compaction appears as **Compacting context** during generation and in the answer's context metrics afterward. `x_compaction` exposes before/after input tokens, summary calls, summary token usage, elapsed time and reuse status. Summary work is excluded from answer-pass token speeds and ordinary answer `usage`; it is included in end-to-end request time.

## Exact-prompt benchmarks and client controls

Clients can disable compaction for an individual request:

```json
{
  "model": "my-chat-model",
  "messages": [{"role": "user", "content": "The exact benchmark prompt"}],
  "max_tokens": 4096,
  "auto_compact": false
}
```

In the dashboard, choose **Conversation settings → Automatic context compaction → Disabled for this conversation**. The server-wide switch takes precedence: a client cannot enable compaction when the owner has disabled it.

An isolated single-message quality task is never summarized: it is the latest protected request. Compaction also does not detect reasoning loops or increase the output budget. If a client sends `max_tokens: 4096`, the model still stops at that limit even when the model's saved output default is 65,536 and its context is 262,144. In LazyRig Bench v1.3.0, Quality has its own **Evaluation protocol → Output budget** setting, defaulting to 4,096. Start a new run to change its saved protocol.

## Vision and native overflow recovery

Vision preflight counts the text and image placeholders. It reserves the requested output against the configured context window. OpenVINO expands the images internally. LazyRig's text and vision pipelines expose no reliable pre-generation count of the cache blocks available to this request. A positive cache size on a hybrid model funds both KV blocks and recurrent attention state. Prefix checkpoints use that pool too. A request can therefore pass the context check and still exceed the scheduler's cache budget.

With automatic compaction enabled, each text pass can recover once from a native context overflow before it streams any response. If OpenVINO reports that the scheduler dropped the request for exceeding its available cache budget, every recovery summary input and the retried answer input must fit within half the failed prompt's rendered token count. The caller keeps the requested output allowance.

A successful cache retry gives LazyRig two observed input sizes. If the same user request continues with another completed tool batch, LazyRig checks the rendered prompt after reusing any saved summary. When its size reaches the midpoint between the failed and successful inputs, it tries to make room before generation. This hint applies to the matching transcript prefix, model settings, output budget and tool definitions. A new user request, including steering, starts a new turn. Restarting the server clears these hints. Native rejection can still trigger recovery with the current input size.

Under that cache pressure, the model can receive a marked JSON excerpt of a long text result from a completed tool call. It includes the original character count, how many were omitted, and the beginning and end of the result. Short receipts stay whole when possible. Call IDs, arguments, result order, images, pending calls and the user request remain intact. Chat history, tool receipts and saved checkpoints retain the original result text. No tool runs again to make an excerpt.

If a native retry cannot meet the shorter input target, the job reports the failure and keeps the conversation. Once any response text or reasoning has streamed, the partial response and error remain available. A generated token may still be buffered before it produces text. A retry resumes only the failed text pass, including after a completed tool call. Other device allocation failures keep their original handling.

## Configuration

```json
"context_compaction": {
  "enabled": true,
  "threshold": 0.75,
  "target_ratio": 0.20,
  "protect_first_n": 3,
  "protect_last_n": 20,
  "summary_max_tokens": 2048,
  "timeout_seconds": 1800
}
```

This object can be saved through `/api/server`. `/api/context` only inspects the supplied prompt and returns compaction eligibility/pressure flags; it never loads the model or generates a summary.
