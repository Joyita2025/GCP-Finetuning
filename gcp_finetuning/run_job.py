import google.cloud.aiplatform as aip
import datetime

# --- 1. Configuration ---
GCP_PROJECT_ID = "distributed-map-469906-h2"
GCP_REGION = "us-east1"
SERVICE_ACCOUNT = "676748485320-compute@developer.gserviceaccount.com"
TRAINING_DATA_URI = "gs://mybucket7860/mybucket7680/"
STAGING_BUCKET_URI = "gs://mybucket7860/Stagger/"
CONTAINER_IMAGE_URI = f"gcr.io/{GCP_PROJECT_ID}/heimdall-finetuning-job-tf:latest"
MODEL_OUTPUT_URI = f"gs://mydata786/output_models/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
BASE_OUTPUT_URI = f"gs://mydata786/custom_jobs/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"


def launch_custom_job():
    """Configures and launches the Vertex AI Custom Training Job."""
    print("--- Starting Custom Fine-Tuning Job Submission ---")

    try:
        aip.init(
            project=GCP_PROJECT_ID,
            location=GCP_REGION,
            staging_bucket=STAGING_BUCKET_URI
        )

        worker_pool_specs = [
            {
                "machine_spec": { "machine_type": "n1-standard-4" },
                "replica_count": 1,
                "container_spec": {
                    "image_uri": CONTAINER_IMAGE_URI,
                    # We pass the final output directory directly to the training script
                    "args": [
                        f"--data-dir={TRAINING_DATA_URI}",
                        f"--model-dir={BASE_OUTPUT_URI}",
                    ],
                },
            }
        ]

        # The CustomJob constructor only accepts configuration for the job definition
        job = aip.CustomJob(
            display_name=f"heimdall-custom-finetuning-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}",
            worker_pool_specs=worker_pool_specs,
            base_output_dir=BASE_OUTPUT_URI,
        )

        # The service account is specified when running the job
        job.run(
            service_account=SERVICE_ACCOUNT,
            sync=True,  # Recommended for easier local debugging
        )

        print("\n--- Job Submitted Successfully! ---")
        print("You can monitor the job in the Vertex AI console under 'Training'.")
        print(f"Job Resource Name: {job.resource_name}")

    except Exception as e:
        print("\n--- ERROR: Failed to submit job ---")
        print(f"An error occurred: {e}")
        print("\nPlease check your configuration, permissions, and quotas.")

if __name__ == "__main__":
    launch_custom_job()
