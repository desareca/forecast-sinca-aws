.PHONY: build test test-real shell up down dashboard train-smoke precalc-dmd precalc-redes

GIT_SHA := $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo desconocido)
TRAIN_SMOKE := data/training/smoke

build:
	docker compose build dev

test:
	docker compose run --rm dev pytest -q

test-real:
	docker compose run --rm dev pytest -q -m real

shell:
	docker compose run --rm dev bash

up:
	docker compose up -d mlflow

down:
	docker compose down

dashboard:
	docker compose up dashboard

# Precálculo de las páginas DMD sobre las campañas de la sección DMD.
precalc-dmd:
	docker compose run --rm dev python scripts/precalc_dmd.py

# Precálculo de las redes rl-* (atribución y dinámica en formato DMD).
precalc-redes:
	docker compose run --rm dev python scripts/precalc_redes.py

# Imagen train sobre data/ con una campana de prueba y salida local.
train-smoke:
	docker build -f docker/train.Dockerfile --build-arg GIT_SHA=$(GIT_SHA) -t sinca-train:smoke .
	mkdir -p $(TRAIN_SMOKE)/_input
	printf '%s\n' '{"campana": "smoke", "modelo": "persistencia", "params": {}, "series": ["pm25-plc2"], "image_tag": "smoke"}' > $(TRAIN_SMOKE)/campaign.json
	printf '%s\n' '{"campaign_uri": "/app/$(TRAIN_SMOKE)", "run": "pm25-plc2"}' > $(TRAIN_SMOKE)/_input/hyperparameters.json
	docker run --rm \
		-v "$(CURDIR)/data:/app/data" \
		-v "$(CURDIR)/$(TRAIN_SMOKE)/_input:/opt/ml/input/config" \
		sinca-train:smoke train
