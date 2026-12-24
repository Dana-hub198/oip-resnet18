"""oip-resnet18: an Open Inference Protocol (OIP v2) server for ResNet-18.

The package is intentionally tiny: FastAPI + NumPy + the ``onnx`` package for
graph parsing.  See README.md for the architecture overview.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
