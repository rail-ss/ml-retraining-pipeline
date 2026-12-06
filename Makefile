.PHONY: up down logs test clean
up:
	docker compose up -d
down:
	docker compose down
logs:
	docker compose logs -f --tail=100
test:
	docker compose exec -T scheduler python -m pytest -p no:cacheprovider -q tests
clean:
	docker compose rm -f airflow-init
