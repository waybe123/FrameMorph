# Contributing to FrameMorph

Thank you for your interest in contributing to FrameMorph!

## Development Setup

```bash
git clone https://github.com/waybe123/FrameMorph.git
cd FrameMorph
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -e ".[dev,neural]"
```

## Code Quality Checks

Run linting, formatting, and tests before opening a pull request:

```bash
ruff check src tests
ruff format --check src tests
pytest --cov=framemorph
```

## Guidelines

- Keep all code, docstrings, comments, and documentation in English.
- Maintain type annotations across public APIs.
- Do not bundle large binary model weights or test videos in git commits.
- Never use `shell=True` in subprocess calls or unsafe deserialization (`pickle`).
- Preserve existing docstrings and test edge cases thoroughly on real video files when possible.
