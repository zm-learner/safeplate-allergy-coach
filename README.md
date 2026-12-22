# SafePlate — Allergy-Safe Pantry & Meal Safety Coach

**Track**: Agents for Good (Healthcare & Food Safety)  
**Framework**: Google Agent Development Kit (ADK-Python) + Vertex AI + FastAPI/A2A + Cloud Run

SafePlate is a strictly synthetic, production-patterned multi-agent food-allergy safety coach that helps families audit pantry staples for hidden allergens and shared-line ("may contain") cross-contact risks, synthesize allergen-free meal plans with safe swaps, and place verified replacement grocery orders behind explicit Human-in-the-Loop (HITL) approval.

> **Disclaimer**: SafePlate uses a 100% synthetic pantry and recipe catalog for educational and engineering demonstration purposes. It does not provide medical advice or diagnoses; always inspect physical product labels and consult a qualified allergist.

## Architecture

```mermaid
flowchart TD
    User([User / Family]) --> Guardrail[AllergySafetyGuardrailPlugin\nAnaphylaxis Stop + Prompt Injection Block + PHI/PII Redaction]
    Guardrail --> Coord[SafePlateCoordinator\nGemini Flash]
    Coord -->|Save Restrictions| ProfileTool[save_household_allergy_profile\nSQLite Persistent Store]
    Coord -->|Pantry Audit & Meal Plan| Seq[PantryAndRecipePipeline\nSequentialAgent]
    Seq --> Par[PantryAuditAndRecipeFanOut\nParallelAgent]
    Par --> Ing[IngredientSafetyAgent\nGemini Flash]
    Par --> Rec[RecipeFinderAgent\nGemini Flash]
    Par --> Loop[MealPlanRefinementLoop\nLoopAgent max_iterations=2]
    Loop --> Plan[SafeMealPlannerAgent\nGemini Pro + SafeMealPlanResponse]
    Plan --> Critic[AllergenSafetyCriticAgent\nGemini Flash + approve_safe_meal_plan]
    Critic -->|Revise| Plan
    Coord -->|Checkout| Checkout[GroceryCheckoutAgent\nGemini Flash]
    Checkout --> PolicyGate[Before-Tool Allergen Policy Gate]
    PolicyGate --> HITL[place_verified_grocery_order\nrequire_confirmation=True HITL Stop]
    Coord -.->|Async Background Task| Mem[AsyncMemoryConsolidationPlugin\nPII-Scrubbed SQLite + Memory Bank]
    Coord -.->|Intent / Outcome + OTel| Obs[ObservabilityPlugin\nStructured JSON Logs + Cloud Trace]
```

## AgentOps Capabilities

| Pillar | Implementation |
| --- | --- |
| **1. Tool & Interface Design** | 5 domain-specific `verb_object` tools (`lookup_pantry_ingredient_allergens`, `search_allergen_free_recipes`, `audit_recipe_cross_contamination_risk`, `save_household_allergy_profile`, `place_verified_grocery_order`) + `approve_safe_meal_plan`; full Google-style `Args`/`Returns` docstrings; strict Pydantic v2 + `Enum` schemas & `SafeMealPlanResponse` `output_schema`; structured `recovery_instruction` errors + `ReflectAndRetryToolPlugin`. |
| **2. Context & Memory** | Dedicated `safeplate_agent/prompts.py` safety constitution (`global_instruction`); wired `EventsCompactionConfig` + `ContextCacheConfig` + `include_contents="none"` on leaf agents; persistent `DatabaseSessionService` (Postgres/SQLite) + `VertexAiSessionService` toggle + SQLite vector-indexed recipe/profile store; non-blocking `asyncio.create_task` + FastAPI `BackgroundTasks` memory consolidation. |
| **3. Orchestration & Logic** | `SafePlateCoordinator` delegating to `SequentialAgent` (`ParallelAgent` fan-out + `LoopAgent` Pro-writer/Flash-critic) and `GroceryCheckoutAgent`; strategic `gemini-3.8-flash` vs. `gemini-3.1-pro-preview` routing; `AllergySafetyGuardrailPlugin` (anaphylaxis emergency stop, prompt-injection block, severe-allergen order gate) + Gemini `safety_settings`; hard HITL `FunctionTool(..., require_confirmation=True)` + `ResumabilityConfig(is_resumable=True)`. |
| **4. Observability & Tracing** | Structured JSON logging (`StructuredJsonFormatter` + optional Google Cloud Logging + `ObservabilityPlugin`, zero `print()`); correlated `tool_intent` (pre-tool) and `tool_outcome` (post-tool) events; OpenTelemetry `CloudTraceSpanExporter` + custom spans + `--trace_to_cloud` / `AdkApp(enable_tracing=True)`; active Cloud DLP (`deidentify_content`) + regex PHI/PII scrubbing across logs, model inputs, and persistent memory. |
| **5. Infrastructure & CI/CD** | Golden evaluation dataset (`eval/golden_dataset.evalset.json`), threshold config (`eval/test_config.json`), `eval/run_eval.py` (`AgentEvaluator` + deterministic CI mode), and GitHub Actions CI (`.github/workflows/ci.yml`); parameterized Terraform IaC (`terraform/`), `Dockerfile`, `agents-cli-manifest.yaml`, Cloud Run & Vertex AI Agent Engine deployment scripts; Secret Manager (`access_secret_version` + `--set-secrets` / `secret_key_ref`) with zero committed credentials. |

## Quick Start (Local Development)

### Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Google Cloud project with Vertex AI enabled (for live LLM calls)

```bash
cp .env.example .env
# Edit .env with your GOOGLE_CLOUD_PROJECT (never commit .env)
uv sync --dev
```

### Run Tests, Lint, and Golden Evaluation Suite

```bash
uv run ruff check safeplate_agent eval tests server.py
uv run pytest -v
uv run python eval/run_eval.py
```

### Run Live ADK Web UI & Golden Evals Against Vertex AI

```bash
# Interactive ADK web debugger with Cloud Trace export
uv run adk web . --trace_to_cloud

# Live ADK AgentEvaluator against golden_dataset.evalset.json
uv run python eval/run_eval.py --live
```

## Deployment (Terraform, Cloud Run, `agents-cli` & Vertex AI Agent Engine)

### 1. Provision Infrastructure with Terraform

```bash
cp terraform/terraform.tfvars.example terraform/terraform.tfvars
# Set project_id and image_uri in terraform/terraform.tfvars (gitignored)
terraform -chdir=terraform init
terraform -chdir=terraform plan
terraform -chdir=terraform apply
```

### 2. Build & Deploy to Cloud Run (with Secret Manager & Cloud Trace)

```bash
# Populate the synthetic grocery webhook secret version (never commit the value)
printf "synthetic-demo-token" | gcloud secrets versions add safeplate-grocery-webhook-token \
  --project="${GOOGLE_CLOUD_PROJECT}" --data-file=-

# Build container and deploy Cloud Run service
GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}" REGION=us-central1 bash deployment/deploy_cloud_run.sh
```

### 3. Alternative: Deploy to Vertex AI Agent Engine via `agents-cli` or `adk deploy`

```bash
# Using google-agents-cli with agents-cli-manifest.yaml
uvx google-agents-cli deploy --manifest agents-cli-manifest.yaml

# Or using ADK CLI directly with Cloud Trace enabled
uv run adk deploy agent_engine \
  --project="${GOOGLE_CLOUD_PROJECT}" \
  --region=us-central1 \
  --trace_to_cloud \
  safeplate_agent

# Or via Python SDK wrapper (AdkApp(enable_tracing=True))
GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}" \
VERTEX_STAGING_BUCKET="gs://your-staging-bucket" \
uv run python deployment/deploy_agent_engine.py
```

## Repository Layout

```text
safeplate-allergy-coach/
├── safeplate_agent/           # ADK multi-agent package (agent, tools, guardrails, observability, memory, PII)
├── data/                      # 100% synthetic pantry & allergen-free recipe catalog
├── eval/                      # Golden ADK evalset, threshold config, and evaluation runner
├── tests/                     # Pytest unit & integration suite
├── terraform/                 # Parameterized GCP IaC (Cloud Run v2, IAM, Artifact Registry, Secret Manager)
├── deployment/                # Cloud Run & Vertex AI Agent Engine deployment scripts
├── .github/workflows/ci.yml   # Automated lint, test, golden eval, and Terraform checks
├── agents-cli-manifest.yaml   # Agent Runtime manifest
├── Dockerfile                 # Non-root production container
└── server.py                  # Cloud Run FastAPI + ADK A2A server
```
