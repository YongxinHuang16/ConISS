"""Run with the controller's Python + PyYAML. Consume YAML on stdin."""
import re
import sys
import yaml


def update(doc, image):
    job = doc["job"]
    if job["name"] != "flagsafe-toxicity-backend":
        raise ValueError("作业名称不符")
    if not re.fullmatch(r"harbor\.platform\.baai-inner\.ac\.cn/airs-user/[\w.-]+/toxicity-backend:v1\.0\.5", image):
        raise ValueError("请输入 toxicity-backend:v1.0.5 在九鼎的完整镜像地址")
    resource = job["resource_config"]
    if resource["queue_name"] != "auto" or resource["queue_category"] != ["idle","dedicated"]:
        raise ValueError("当前队列与预期不符，已停止")
    models = resource["accelerator_model"]
    if not isinstance(models, list) or "NVIDIA_V100-PCIE-32GB" not in models:
        raise ValueError("候选卡型中缺少 V100 32GB")
    expected = [2 if model.startswith("NVIDIA_V100-") else 1 for model in models]
    if resource.get("accelerator_count") != expected:
        raise ValueError("卡数与现网策略不一致，请先核对原配置。")
    job["image"] = image
    return doc


if __name__ == "__main__":
    doc = update(yaml.safe_load(sys.stdin), sys.argv[1])
    sys.stdout.write(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))
