# Native activity validation

The native path records accepted, attributable GPU work and actual GenAI
component completions. It is not a GPU-utilization view or a profiler.

The dashboard keeps the model layout visible when unloaded. It reports request state when native block events are absent. A static graph, a generated token and a device name cannot establish which block executed. Regression checks cover switch, unload, late event and idle behavior. They use synthetic work records.

The earlier B60 test compared the frozen binary, the source-rebuilt control, and
the direct monitor on and off inside the same experimental worker. All
384 output token IDs matched for each input length. The 27 vision blocks
were reported before the first token of an image request; the next text
request did not inherit vision. MTP was checked separately.

Native activity off/on median decode:
- 2,048 input tokens: 65.36 / 65.10 tok/s.
- 18,432 input tokens: 62.80 / 62.85 tok/s.

These short throughput tests
do not establish 512K performance or alternate draft-device parity.
