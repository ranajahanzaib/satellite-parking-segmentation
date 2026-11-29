# Contributing

Contributions that improve the software, documentation, data integrity, or reproducibility are welcome.

## Development setup

Fork the repository, then clone your fork and install the dependencies:

```bash
git clone https://github.com/<account>/satellite-parking-segmentation.git
cd satellite-parking-segmentation
make setup
```

Create a branch for the change, then run the relevant checks before opening a pull request:

```bash
git checkout -b describe-the-change
make test
make lint
make build
```

Include tests for behavior changes. Update documentation when commands, scientific protocols, or supported workflows change. Keep dataset imagery, model weights, credentials, and generated experiment artifacts out of Git.

## Pull requests

Describe the problem and the change, list the checks you ran, and identify any data or evaluation limitations. Link related issues where applicable. Use clear, descriptive commit messages.

For scientific changes, preserve upstream dataset splits, cite data sources, and distinguish development experiments from benchmark results. Never infer sample geography or present related model-generated polygons as independent ground truth.
