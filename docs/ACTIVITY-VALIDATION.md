# Native activity validation

The native path records accepted, attributable GPU work and actual GenAI
component completions. It is not a GPU-utilization view or a profiler.

The dashboard keeps the model layout visible when unloaded. It reports request state when native block events are absent. A static graph, a generated token and a device name cannot establish which block executed. Regression checks cover switch, unload, late event and idle behavior. They use synthetic work records.

Check that the legend lists only the components reported for the selected
model. Compare like-for-like requests with the same input tokens, device,
cache state and generation settings. Record throughput and output separately.
For a model with vision, check that a later text-only request shows no stale
image activity. Test an optional draft head separately where supported.
