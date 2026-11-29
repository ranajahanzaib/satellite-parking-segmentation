.PHONY: setup doctor dev api data validate smoke train evaluate test lint build

setup:
	uv sync
	pnpm install

doctor:
	uv run parkseg doctor

dev:
	@echo "Run API in one terminal (make api), and web in another (pnpm dev)."

api:
	uv run uvicorn parkseg.api:app --reload --port $${PARKSEG_API_PORT:-8001}

data:
	uv run parkseg data download --limit 32
	uv run parkseg data prepare --split train

validate:
	uv run parkseg data inspect

smoke:
	uv run parkseg train --smoke

train:
	uv run parkseg train --config configs/experiments/segformer-b0-rgb.json

evaluate:
	uv run parkseg train --official-split --config configs/experiments/segformer-b0-rgb.json

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
	cd apps/web && pnpm typecheck

build:
	pnpm build
