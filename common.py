from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]


def load_config():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    for key in ["source_images", "gaussian_splatting_repo", "colmap_exe", "python_exe"]:
        config[key] = str(Path(config[key]))
    return config


def outputs_dir():
    out = ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def scene_dir():
    return outputs_dir() / "colmap_scene"


def class_maps(config):
    names = {0: "background"}
    cn = {0: "背景"}
    colors = {0: (130, 130, 130)}
    prompt_names = []
    for item in config["classes"]:
        label_id = int(item["id"])
        names[label_id] = item["name"]
        cn[label_id] = item.get("cn", item["name"])
        colors[label_id] = tuple(int(v) for v in item["color"])
        prompt_names.append(item["name"])
    return names, cn, colors, prompt_names
