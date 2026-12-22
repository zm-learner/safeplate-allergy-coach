#!/usr/bin/env bash
# Deploy SafePlate Allergy-Safe Pantry & Meal Safety Coach to Google Cloud Run.
# Usage:
#   GOOGLE_CLOUD_PROJECT=<your-project-id> REGION=us-central1 bash deployment/deploy_cloud_run.sh
set -euo pipefail

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT before deploying}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-safeplate-allergy-coach}"
REPO_NAME="${REPO_NAME:-safeplate-agents}"
SECRET_NAME="${SAFEPLATE_GROCERY_API_SECRET_NAME:-safeplate-grocery-webhook-token}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-safeplate-agent-sa@${PROJECT_ID}.iam.gserviceaccount.com}"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"

gcloud builds submit \
  --project="${PROJECT_ID}" \
  --tag="${IMAGE_URI}" \
  .

gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE_URI}" \
  --service-account="${SERVICE_ACCOUNT}" \
  --no-allow-unauthenticated \
  --memory=1Gi \
  --cpu=1 \
  --set-env-vars="GOOGLE_GENAI_USE_VERTEXAI=TRUE,GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=global,SAFEPLATE_FLASH_MODEL=gemini-3.8-flash,SAFEPLATE_PRO_MODEL=gemini-3.1-pro-preview,SAFEPLATE_ENABLE_CLOUD_LOGGING=true,SAFEPLATE_ENABLE_CLOUD_TRACE=true,SAFEPLATE_ENABLE_CLOUD_DLP=true,SAFEPLATE_GROCERY_API_SECRET_NAME=${SECRET_NAME}" \
  --set-secrets="SAFEPLATE_GROCERY_WEBHOOK_TOKEN=${SECRET_NAME}:latest"
