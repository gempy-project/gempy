from dataclasses import dataclass
from typing import Optional
import os

from gempy_engine import config
from gempy_engine.config import AvailableBackends


@dataclass
class GemPyEngineConfig:
    backend: AvailableBackends = config.DEFAULT_BACKEND # ? This can be grabbed from gempy.config file?
    use_gpu: bool = os.getenv("GEMPY_USE_GPU", "False") == "True"
    dtype: Optional[str] = None  #: The data type used in the engine. If None, the default data type of the backend is used.
    compute_grads: Optional[bool] = False
    use_pykeops: Optional[bool] = None  #: Use PyKeOps for the kernel (PyTorch backend). None keeps the DEFAULT_PYKEOPS environment default.
    