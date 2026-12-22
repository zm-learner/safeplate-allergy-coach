resource "google_service_account" "safeplate_agent" {
  account_id   = "safeplate-agent-sa"
  display_name = "SafePlate Allergy Coach Runtime Service Account"
  project      = var.project_id
}

locals {
  runtime_roles = toset([
    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
    "roles/dlp.user",
    "roles/secretmanager.secretAccessor",
  ])
}

resource "google_project_iam_member" "safeplate_runtime_roles" {
  for_each = local.runtime_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.safeplate_agent.email}"
}
