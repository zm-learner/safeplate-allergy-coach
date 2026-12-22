variable "project_id" {
  description = "Google Cloud project ID for deploying SafePlate."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run v2 service name."
  type        = string
  default     = "safeplate-allergy-coach"
}

variable "artifact_repo_id" {
  description = "Artifact Registry Docker repository ID."
  type        = string
  default     = "safeplate-agents"
}

variable "image_uri" {
  description = "Container image URI pushed to Artifact Registry."
  type        = string
}

variable "flash_model" {
  description = "Gemini Flash model ID for routing, tool calling, and safety critique."
  type        = string
  default     = "gemini-3.8-flash"
}

variable "pro_model" {
  description = "Gemini Pro model ID for multi-allergen meal-plan synthesis."
  type        = string
  default     = "gemini-3.1-pro-preview"
}

variable "grocery_secret_id" {
  description = "Secret Manager secret ID holding the synthetic grocery webhook token."
  type        = string
  default     = "safeplate-grocery-webhook-token"
}
