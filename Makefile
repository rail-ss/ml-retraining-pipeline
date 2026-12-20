.PHONY: up down logs test clean ab-analysis init demo

# Override for another stand, e.g. COMPOSE="docker compose -p NAME -f docker-compose.yml -f OVERRIDE".
COMPOSE ?= docker compose
# A/B analysis (Issue 7). Paths are inside the router container (/opt/airflow).
AB_LOG_DIR ?= logs
AB_DESIGN ?= reports/ab_design.json
AB_OUT ?= logs/ab-analysis
AB_SIMULATION ?=
# Only AB_APPLY=1 writes to MLflow and the Registry; empty, 0 or false compute only; any other
# value stops the target before the command runs.
AB_APPLY ?=
AB_APPLY_ARG = $(if $(filter-out 0 1 false,$(AB_APPLY))$(word 2,$(AB_APPLY)),$(error \
	AB_APPLY must be 1 (apply), 0, false or empty (compute only), got '$(AB_APPLY)'),$(if \
	$(filter 1,$(AB_APPLY)),--apply))
# Optional extra limitation printed in the report.
AB_NOTE ?=

# Waits until every service is healthy and airflow-init has exited with code 0.
up:
	$(COMPOSE) up -d --wait
down:
	$(COMPOSE) down
logs:
	$(COMPOSE) logs -f --tail=100
test:
	$(COMPOSE) exec -T scheduler python -m pytest -p no:cacheprovider -q tests
clean:
	$(COMPOSE) rm -f airflow-init
# S0: raw UCI file (downloaded, SHA-256 checked), split, model A in Production. Safe to repeat.
init:
	$(COMPOSE) exec -T scheduler python -m src.demo init
# S0-S3 on a clean stand (src/demo): every step checks its outcome and stops make on error.
demo: init
	$(COMPOSE) exec -T scheduler python -m src.demo s1
	$(COMPOSE) exec -T scheduler python -m src.demo s2
	$(COMPOSE) exec -T router python -m src.demo s3 --router-url http://localhost:5001
	$(COMPOSE) exec -T router python -m src.demo summary
# Compute mode by default; AB_APPLY=1 records the result in MLflow and applies the decision.
ab-analysis:
	$(COMPOSE) exec -T router python -m src.analysis --log-dir $(AB_LOG_DIR) \
		--design $(AB_DESIGN) --out $(AB_OUT) \
		$(if $(AB_SIMULATION),--simulation-id $(AB_SIMULATION)) $(AB_APPLY_ARG) \
		$(if $(AB_NOTE),--note "$(AB_NOTE)")
