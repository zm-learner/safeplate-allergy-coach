terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "safeplate_repo" {
  project       = var.project_id
  location      = var.region
  repository_id = var.artifact_repo_id
  description   = "Container images for SafePlate Allergy-Safe Pantry & Meal Safety Coach."
  format        = "DOCKER"

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "grocery_webhook_token" {
  project   = var.project_id
  secret_id = var.grocery_secret_id

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_cloud_run_v2_service" "safeplate_service" {
  name     = var.service_name
  project  = var.project_id
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.safeplate_agent.email

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = var.image_uri

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = "global"
      }
      env {
        name  = "SAFEPLATE_FLASH_MODEL"
        value = var.flash_model
      }
      env {
        name  = "SAFEPLATE_PRO_MODEL"
        value = var.pro_model
      }
      env {
        name  = "SAFEPLATE_ENABLE_CLOUD_LOGGING"
        value = "true"
      }
      env {
        name  = "SAFEPLATE_ENABLE_CLOUD_TRACE"
        value = "true"
      }
      env {
        name  = "SAFEPLATE_ENABLE_CLOUD_DLP"
        value = "true"
      }
      env {
        name  = "SAFEPLATE_GROCERY_API_SECRET_NAME"
        value = google_secret_manager_secret.grocery_webhook_token.secret_id
      }
      env {
        name = "SAFEPLATE_GROCERY_WEBHOOK_TOKEN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.grocery_webhook_token.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        http_get {
          path = "/health"
        }
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_project_iam_member.safeplate_runtime_roles,
    google_secret_manager_secret.grocery_webhook_token,
  ]
}
