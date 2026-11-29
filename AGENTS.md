# ParkSeg Benchmark contributor instructions

- Protect scientific integrity: do not invent data, metric values, sample geography or training progress.
- Keep dataset imagery, weights and experiment artifacts out of Git.
- Preserve upstream split labels. Never call the source split city-held-out.
- Unknown city, coordinate, CRS, source or acquisition-date fields remain null.
- Label UTEL-derived polygons as contextual references, not independent ground truth.
- Use `uv` for Python dependency management and `pnpm` for the web workspace.
- Run `make test`, `make lint`, and `make build` when changing their corresponding code.
