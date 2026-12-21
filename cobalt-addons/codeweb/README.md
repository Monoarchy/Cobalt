# Cobalt Code Web Addon (`codeweb`)

Always-on web interface for the **Cobalt Coding Agent** on port **9000** (`http://0.0.0.0:9000` by default).

## Requirements
- **Docker Engine** is required. Each project runs in its own container (`cobalt-codeweb-<project>`) with the host project directory bind-mounted at `/workspace`. The shared runtime image `cobalt-codeweb-runtime:latest` is prepared automatically from `docker/Dockerfile.codeweb-project`.

## Features
- **Project / Repo Workspace (`~/cobalt-server/Projects/`)**: Create, browse, and delete repositories inside `~/cobalt-server/Projects/` with a language questionnaire (Web favored: HTML/CSS/JS/TS, WASM Game, Rust).
- **Per-Project Docker Containers**: Start/stop/status controls, static preview server inside Docker, and in-container Rust/WASM/npm builds.
- **Interactive File Explorer & Viewer**: Code with line numbers; images render inline (animated GIF/SVG play live); HTML/WASM files open an in-page GUI preview modal with an X button; right-click to Save Image As / Download / Open in New Tab.
- **Live Streaming Coding Agent + Full Backend**: Questions/answers, effort selector, build/plan agents, todo panel, compact/undo/status, models modal, command palette & slash commands, context cleared on New Session.
- **Context Clearing**: New Session stops/clears the worker's Cobalt Server context and deletes cached KV snapshots for the old chat.

## CLI Usage
```bash
cobalt-server -a codeweb -install
cobalt-server -a codeweb -start
cobalt-server -a codeweb -status
cobalt-server -a codeweb -stop
```
