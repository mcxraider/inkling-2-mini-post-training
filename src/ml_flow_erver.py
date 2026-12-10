import subprocess

import modal


app = modal.App("mlflow-tracking")
image = modal.Image.debian_slim(python_version="3.12").pip_install("mlflow==3.18.0")
volume = modal.Volume.from_name("mlflow-data", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/data": volume},
    cpu=1,
    memory=2048,
    max_containers=1,
    scaledown_window=300,
)
@modal.web_server(5000, startup_timeout=120, requires_proxy_auth=True)
def serve():
    subprocess.Popen(
        [
            "mlflow", "server",
            "--host", "0.0.0.0",
            "--port", "5000",
            "--backend-store-uri", "sqlite:////data/mlflow.db",
            "--artifacts-destination", "/data/artifacts",
            "--serve-artifacts",
            "--workers", "1",
            "--allowed-hosts", "*.modal.run",
        ]
    )
