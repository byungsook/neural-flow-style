# Contributor and coding-agent guide

Read README.md for supported workflows, docs/ARCHITECTURE.md for module boundaries
and docs/PLAN.md for scope and remaining work. These instructions apply to all
contributors and coding agents.

## Commands

- Install the default environment: `uv sync --locked`.
- Inspect commands and bundled resources: `uv run --locked nfs info`.
- Required Torch regressions: `uv run --locked nfs test --execute --output outputs/tests-NAME`.
- Static checks: `uv run --locked --group dev ruff check src tests`.
- Build: `uv build --out-dir work/dist`.
- Optional renderer tests and numerical gates: see docs/VALIDATION.md.

Use the CLI or `python -m neural_flow_style.<module>` for workers. Executing
module files directly can shadow installed dependencies. Keep source code in
src/neural_flow_style/ and tests in tests/. Package resources belong in
src/neural_flow_style/resources/.

## Numerical contracts

Torch is the supported ML, feature, loss, transport and control backend. Mitsuba
and Dr.Jit are optional, isolated renderer dependencies. The C++ simulator has
a separate Python environment. The default environment must remain free of
Mitsuba, Dr.Jit, TensorFlow, Warp and JAX. Reuse the current implementations.

Mitsuba optimization and final rendering share camera, aspect ratio, volume
orientation and scene configuration. Torch uses its recipe proxy and sampled
views; its derivative is distinct from a Mitsuba derivative.
Report the renderer, device, configuration and actual validation scope. Keep
paper-source comparisons distinct from numerical adaptations. Shared historical
style targets are provisioned with hashes; never silently replace their artwork.

Certificates and checkpoints bind source, inputs, model, profile and device.
Refresh certificates after relevant changes; never edit identities to admit a
stale checkpoint. Preserve failed runs needed for diagnosis. Native simulations,
optimization, final rendering and required regressions use the Linux user-systemd
owner with cgroup v2; maintain its physical host reserve and no-job-swap policy.
Bounded checks, probes and previews cannot certify a complete native recipe or
production rendering. Use known-camera single-view Mitsuba optimization unless
the requested task calls for multiple views.

## Data and publication

Keep credentials in process environment variables; never print them or embed
them in remote URLs. Do not commit .env files, local reference checkouts, weights,
caches, simulation payloads or bulk renders. Write experiments under ignored
work/ and outputs/ and use fresh output directories for trials. Curated README
images and animations belong in docs/media/ with their provenance recorded there.

Audit upstream licenses and asset provenance before bundling source or artwork.
Mantaflow and feature weights are provisioned dependencies; generated evidence
stays outside Git. Preserve credits, historical refs and evidence when migrating
an existing repository. Publish or migrate only within the user's requested
scope; a local refactor does not authorize a public-repository change.
