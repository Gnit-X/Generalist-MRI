"""Select the isolated Docker worker for local MRI tools."""
import os

from .executor import DockerExecutor


class LocalDockerBackend(DockerExecutor):
    mode = "function_tools"


def make_backend(name, limits=None, image=None):
    if name != "docker":
        raise ValueError(f"Unknown execution backend {name!r}")
    worker_image = image or os.environ.get("GENERALIST_MRI_WORKER_IMAGE", "generalist-mri-worker:local")
    return LocalDockerBackend(image=worker_image, limits=limits)
