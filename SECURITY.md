# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 1.0.x | Yes |

## Security Design

FrameMorph is designed for local, privacy-preserving video processing:

- **No telemetry or external uploads**: Video frames, metadata, and outputs are never transmitted to external servers.
- **No untrusted pickle loading**: Pretrained neural weights are loaded via `safetensors` rather than arbitrary pickle deserialization.
- **Subprocess safety**: Any optional FFmpeg invocation passes argument lists directly without `shell=True`.
- **Resource bounds**: Configurable limits for file size, resolution, frame buffering, and execution timeouts prevent unbounded memory usage.
- **Non-destructive writes**: Input video files are never modified in place; outputs are written to separate target paths.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on the `waybe123/FrameMorph` repository rather than opening a public issue.
