import yaml
from src.lr4.common import resolve_cached_hf_revision
cfg = yaml.safe_load(open("configs/agent.yaml", encoding="utf-8"))
model = cfg["model"]["model_name"]
revision = resolve_cached_hf_revision(model)
print(f"model: {model}")
print(f"cached revision: {revision or 'NOT FOUND - fill model_revision manually'}")
