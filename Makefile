.PHONY: install lint test eval eval-live web serve deploy-cloud-run deploy-agent-engine tf-init tf-plan

install:
	uv sync --dev

lint:
	uv run ruff check safeplate_agent eval tests server.py

test:
	uv run pytest -v

eval:
	uv run python eval/run_eval.py

eval-live:
	uv run python eval/run_eval.py --live

web:
	uv run adk web . --trace_to_cloud

serve:
	uv run python server.py

deploy-cloud-run:
	bash deployment/deploy_cloud_run.sh

deploy-agent-engine:
	uv run python deployment/deploy_agent_engine.py

tf-init:
	terraform -chdir=terraform init

tf-plan:
	terraform -chdir=terraform plan
