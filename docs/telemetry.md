# Telemetry

ricky records each step of a turn, such as a model request or a tool call, as a span with its duration. The dashboard shows the spans.

## Local storage

ricky keeps the spans in `$XDG_STATE_HOME/ricky/telemetry.db` (default `~/.local/state/ricky/telemetry.db`) for 14 days. To turn this off, set `telemetry.local_storage` to false.

## Export

To send traces, metrics and logs to your own [OpenTelemetry](https://opentelemetry.io/) backend, list each OTLP endpoint in `telemetry.exporters`:

```json
{
  "telemetry": {
    "exporters": [
      {
        "endpoint": "http://192.168.1.14:4318",
        "protocol": "http",
        "headers": {"authorization": "Bearer <token>"},
        "signals": ["traces", "metrics", "logs"]
      }
    ]
  }
}
```

Spans follow the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).
