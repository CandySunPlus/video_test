# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Python project (requires Python 3.14+) managed with `uv`. The `videos/` directory contains MP4 files that are the subject of processing tasks.

## Commands

```bash
# Run the main script
uv run python main.py

# Add a dependency
uv add <package>

# Install dependencies
uv sync
```

## Architecture

- `main.py` — entry point, currently a stub with a `main()` function
- `videos/` — local MP4 video files used as input data (not tracked by git)
- `pyproject.toml` — project metadata and dependencies managed by `uv`
