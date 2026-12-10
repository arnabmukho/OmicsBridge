nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - <<'PY'
import torch, time
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(), torch.cuda.get_device_name(0))
x = torch.randn(8192, 8192, device="cuda"); torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); print("matmul TFLOPS ~", 20 * 2 * 8192**3 / (time.time() - t) / 1e12)
a = torch.randn(400, 400, dtype=torch.float64, device="cuda"); print("eigh ok", torch.linalg.eigh(a @ a.T)[0][-1].item() > 0)
import umap, tensorboard, sklearn, pandas; print("imports ok")
PY
