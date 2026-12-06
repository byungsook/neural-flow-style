# Contributing

Start with AGENTS.md and the [architecture](docs/ARCHITECTURE.md). The same setup,
test and build commands apply when working manually or with a coding agent.

```bash
uv sync --locked
uv run --locked --group dev ruff check src tests
uv run --locked nfs test --execute --output outputs/tests-my-change
uv build --out-dir work/dist
```

Commit pyproject.toml and uv.lock together when changing dependencies. Optional
runtime projects and their locks live in the packaged resources/environments/
directory. Check their locks when changing renderer or simulator dependencies.
The renderer and simulator must stay out of the default environment.

Run the numerical and renderer gates relevant to the change; see
[validation](docs/VALIDATION.md). Report what actually ran. A passing unit suite
is not a native simulation or production-rendering qualification.

Use fresh ignored output paths and retain reports, owner receipts, checkpoints
and failed diagnostics. `uv run --locked nfs status RUN_DIRECTORY` reads reports
and queries any recorded systemd units. A saved owner file alone is not proof
that a process is still running. Resume into a fresh output directory with the
matching inputs, profile and source identity; do not edit certificate metadata.

Keep generated experiments, model weights and caches under ignored work/ and
outputs/. Curated documentation images and animations may be committed under
docs/media/; record their inputs, renderer and display conversion in the media
guide. Keep credentials and machine-specific configuration out of commits.
