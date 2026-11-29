# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- ParkSeg12k source acquisition, validation, manifest generation and provenance checks.
- SegFormer RGB and RGB+NIR training workflows, including development and official split protocols.
- Pixel, object, boundary and uncertainty analysis utilities.
- Windowed GeoTIFF inference with a local API, persistent job state and a Next.js research interface.
- Documentation for data sources, leakage controls, evaluation protocols, deployment and limitations.

### Security

- Added history-aware secret scanning to continuous integration and pinned GitHub Actions to commit SHAs.
