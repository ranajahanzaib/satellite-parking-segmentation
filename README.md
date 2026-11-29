# ParkSeg Benchmark

**Mapping the spaces between buildings.** A reproducible research platform for parking lot segmentation across unseen urban environments.

![ParkSeg Benchmark Overview](docs/screenshots/overview.png)
_ParkSeg Benchmark web workspace running locally with real satellite imagery samples, interactive mask inspection, live dataset statistics, and fail-closed geographic verification status._

ParkSeg Benchmark is organized around one central research question: **How accurately can a parking lot segmentation model generalize to urban environments it has never encountered during training?** The platform distinguishes official split reproduction from geographic evaluation and displays no benchmark scores until real experiments complete.

---

## Visual Demonstration Gallery

| Workspace            | Real Platform Capture                                                                               | Description                                                                                                                                             |
| :------------------- | :-------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Dataset Explorer** | [![Dataset Explorer](docs/screenshots/dataset-explorer.png)](docs/screenshots/dataset-explorer.png) | Inspects official ParkSeg12k schema, track local sample acquisition, verify RGB/NIR alignment, and inspect mask binary coverage.                        |
| **Segmentation Lab** | [![Segmentation Lab](docs/screenshots/segmentation-lab.png)](docs/screenshots/segmentation-lab.png) | Controlled visual inspection comparing high-resolution satellite imagery against ground-truth parking lot masks.                                        |
| **Raster Inference** | [![Raster Inference](docs/screenshots/raster-inference.png)](docs/screenshots/raster-inference.png) | Windowed, tiled inference engine for large georeferenced GeoTIFFs preserving source CRS, affine transforms, and nodata masks.                           |
| **City Atlas**       | [![City Atlas](docs/screenshots/city-atlas.png)](docs/screenshots/city-atlas.png)                   | Fail-closed geographic generalization protocol enforcing verified city evidence, frozen splits, and spatial leakage audits.                             |
| **Terminal CLI**     | [![CLI Demonstration](docs/screenshots/cli-demo.png)](docs/screenshots/cli-demo.png)                | CLI workflow executing environment diagnosis (`doctor`), sample dimension validation (`data validate`), and real-data smoke training (`train --smoke`). |

---

## Research Status & Scientific Principles

- **Official Source**: The official ParkSeg12k Hugging Face source is integrated with bounded local acquisition workflows.
- **Data Reality**: The current public schema exposes `mask`, `rgb`, and `nir` image columns (512 × 512); it does not expose verified city IDs or geospatial coordinates.
- **Fail-Closed Geography**: Geographic generalization is strictly **blocked** until verified coordinates exist. Locations are never guessed from imagery or sample order.
- **No Fabricated Benchmarks**: Metric summaries, leaderboards, and accuracy claims remain unavailable until genuine experimental runs complete.
- **Contextual References**: UTEL-derived polygons and Parking-Lot-15cities data are treated as contextual references, not independent ground truth.

---

## Architecture & Major Components

```mermaid
graph TD
    UI["Web Application (Next.js 16 App Router / Turbopack)"] -->|Reverse Proxy /api/research| API["FastAPI Research API (Python 3.12 / Uvicorn)"]
    API --> Manifest["Data Manifest (Apache Parquet / PyArrow)"]
    API --> Jobs["Job Store (SQLite3)"]
    API --> Inference["Geospatial Tiled Inference (Rasterio / Shapely)"]
    CLI["ParkSeg CLI (Typer / Rich)"] --> Training["PyTorch Training Engine (SegFormer / UNet / DeepLab)"]
    CLI --> Manifest
    CLI --> Inference
    Training --> Checkpoints["Model Checkpoints (artifacts/checkpoints)"]
```

- **Frontend**: Next.js 16 with React 19, TypeScript, Lucide icons, and MapLibre GL.
- **API Service**: FastAPI local REST service with SQLite-backed persistent inference job queues.
- **Data Engine**: PyArrow/Parquet columnar manifests storing cryptographic checksums, image dimensions, and foreground coverage.
- **Geospatial Pipeline**: Windowed GeoTIFF inference preserving spatial references, nodata masks, and affine transforms.
- **Model Engine**: PyTorch multi-spectral architectures (RGB and RGB+NIR) with boundary-aware and IoU metrics.

---

## Quick Start

### Prerequisites

- Python 3.12 or later with [`uv`](https://docs.astral.sh/uv/)
- Node.js 22 or later with [`pnpm`](https://pnpm.io/)

### Installation

```bash
# Install Python dependencies and Node modules
make setup

# Diagnose environment and scientific constraints
make doctor
```

### Acquiring Bounded Sample Data

```bash
# Download a bounded real sample (32 train rows) and build the local manifest
make data

# Inspect local manifest records
uv run parkseg data inspect

# Validate dimensions, binary masks, and checksum integrity
uv run parkseg data validate
```

### Starting the Services Locally

The backend API and web workspace run on separate ports. If default ports (`8001` or `3000`) are in use on your system, custom ports can be configured via environment variables:

```bash
# Terminal 1: Start FastAPI backend (defaults to port 8001; override with PARKSEG_API_PORT)
PARKSEG_API_PORT=8020 uv run uvicorn parkseg.api:app --reload --port 8020

# Terminal 2: Start Next.js web application (defaults to port 3000; override with PORT)
PARKSEG_API_INTERNAL=http://127.0.0.1:8020 PORT=3020 pnpm --dir apps/web dev -p 3020
```

Once started, open `http://localhost:3020` (or `http://localhost:3000`) in your browser.

---

## CLI Commands

The `parkseg` CLI provides research and experimentation workflows:

```bash
# Runtime and metadata health check
uv run parkseg doctor

# Acquire bounded dataset samples
uv run parkseg data download --limit 32 --split train
uv run parkseg data prepare --split train

# Inspect and validate data integrity
uv run parkseg data inspect
uv run parkseg data validate
uv run parkseg geography inspect

# Run a real-data single-step smoke training verification
uv run parkseg train --smoke

# Train a full multi-epoch experiment using configuration
uv run parkseg train --config configs/experiments/segformer-b0-rgb.json

# Train and evaluate on the official source split
uv run parkseg train --official-split --config configs/experiments/segformer-b0-rgb.json

# Run tiled geospatial raster inference preserving CRS and georeferencing
uv run parkseg infer scene.tif \
  --checkpoint artifacts/checkpoints/model.pt \
  --mask-output artifacts/predictions/mask.tif \
  --probability-output artifacts/predictions/probability.tif
```

---

## Development Checks

Run the verification suites before committing:

```bash
# Run Python pytest test suite (40 passed tests)
make test

# Run Ruff Python linter and TypeScript compiler checks
make lint

# Run Next.js production build
make build
```

---

## Citation

```bibtex
@inproceedings{qiam2025parkseg,
  author    = {Qiam, Shirin and Devunuri, Saipraneeth and Lehe, Lewis J.},
  title     = {A Pipeline and NIR-Enhanced Dataset for Parking Lot Segmentation},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2412.13179}
}
```

---

## Community

- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md)
- **Code of Conduct**: See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Security Policy**: See [.github/SECURITY.md](.github/SECURITY.md)
- **Changelog**: See [CHANGELOG.md](CHANGELOG.md)

## License & Custom Work

[![Hire me](https://img.shields.io/badge/Open%20to%20work-work%40withrana.com-brightgreen)](mailto:work@withrana.com) [![LinkedIn](https://img.shields.io/badge/LinkedIn-workwithrana-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/workwithrana)
[![Upwork](https://img.shields.io/badge/Upwork-Hire%20Me-14A800?style=flat&logo=upwork&logoColor=white)](https://www.upwork.com/freelancers/~01bbcf6edb91a8df5f)
[![Contra](https://img.shields.io/badge/Contra-Hire%20Me-000000?style=flat)](https://contra.com/ranajahanzaib/)

**License:** MIT, see [LICENSE](LICENSE). Free for personal, academic, and commercial use. Dataset imagery is governed by separate upstream source terms.

**Author:** Rana Jahanzaib

**Need this built for your stack?** Email me what you're working on: work@withrana.com
