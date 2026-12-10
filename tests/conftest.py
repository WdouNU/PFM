import os
import sys
import pathlib
import pytest

try:
    import torch
except ModuleNotFoundError:
    torch = None

# Ensure the project root (which contains the pfm package) is on sys.path.
_root = pathlib.Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

# Add LoRA-main paths
_lora_root = _root / "LoRA-main"
for _p in (_lora_root, _lora_root / "loralib"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

@pytest.fixture(scope="session")
def device():
    if torch is None:
        pytest.skip("PyTorch is not installed in the analysis-only environment")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(scope="session", autouse=True)
def ensure_lora_importable():
    try:
        import loralib  # noqa: F401
    except Exception as e:
        print(f"[WARN] loralib not importable: {e}")
        # Let tests that mark importorskip handle skipping

def pytest_ignore_collect(collection_path):
    p = str(collection_path)
    if "LoRA-main" in p or "MTLoRA" in p:
        return True
