output "cloud_run_service_url" {
  description = "HTTPS endpoint of the deployed SafePlate Cloud Run v2 service."
  value       = google_cloud_run_v2_service.safeplate_service.uri
}

output "runtime_service_account_email" {
  description = "Least-privilege service account attached to SafePlate Cloud Run."
  value       = google_service_account.safeplate_agent.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry repository path for SafePlate container images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.safeplate_repo.repository_id}"
}

output "grocery_secret_name" {
  description = "Secret Manager resource name for the synthetic grocery webhook token."
  value       = google_secret_manager_secret.grocery_webhook_token.name
}
