from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def test_server_launch(monkeypatch):
    app = MagicMock()
    app.function.return_value = lambda function: function
    image = MagicMock()
    volume = object()
    modal = SimpleNamespace(
        App=MagicMock(return_value=app),
        Image=SimpleNamespace(debian_slim=MagicMock(return_value=image)),
        Volume=SimpleNamespace(from_name=MagicMock(return_value=volume)),
        web_server=MagicMock(return_value=lambda function: function),
    )
    monkeypatch.setitem(sys.modules, "modal", modal)

    with patch("subprocess.Popen") as popen:
        server = runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "src/ml_flow_erver.py")
        )
        popen.assert_not_called()
        server["serve"]()
        popen.assert_called_once_with(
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

    modal.App.assert_called_once_with("mlflow-tracking")
    modal.Image.debian_slim.assert_called_once_with(python_version="3.12")
    image.pip_install.assert_called_once_with("mlflow==3.18.0")
    modal.Volume.from_name.assert_called_once_with("mlflow-data", create_if_missing=True)
    modal.web_server.assert_called_once_with(
        5000, startup_timeout=120, requires_proxy_auth=True
    )
    app.function.assert_called_once_with(
        image=image.pip_install.return_value,
        volumes={"/data": volume},
        cpu=1,
        memory=2048,
        max_containers=1,
        scaledown_window=300,
    )
