.PHONY: up down logs test

up:
	@./scripts/up.sh

down:
	docker compose down

logs:
	docker compose logs -f

test:
	.venv/bin/python -m pytest -q
