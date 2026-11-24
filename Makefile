.PHONY: build test shell up down dashboard

build:
	docker compose build dev

test:
	docker compose run --rm dev pytest -q

shell:
	docker compose run --rm dev bash

up:
	docker compose up -d mlflow

down:
	docker compose down

dashboard:
	docker compose up dashboard
