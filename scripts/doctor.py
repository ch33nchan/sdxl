import sys, platform, torch, os
print("exe:", sys.executable)
print("py :", sys.version)
print("torch:", torch.__version__)
print("mps available:", torch.backends.mps.is_available())
print("PATH:", os.environ.get("PATH", "")[:200], "...")
print("PYTHONNOUSERSITE:", os.environ.get("PYTHONNOUSERSITE"))
print("TOKENIZERS_PARALLELISM:", os.environ.get("TOKENIZERS_PARALLELISM"))