.PHONY: up down logs test

up: ## собрать и запустить демо одной командой
	@./scripts/up.sh

down:
	docker compose down

logs:
	docker compose logs -f

test:
	.venv/bin/python -m pytest -q
