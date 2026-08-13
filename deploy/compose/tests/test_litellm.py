import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class LiteLLMConfigTests(unittest.TestCase):
    def test_model_routes_point_to_compose_services(self):
        routes = _load_litellm_routes(ROOT / "litellm-config.yaml")
        expected = {
            "nvdev/sw-gpu/gpt-oss-120b": "http://gpt-oss-nim:8000/v1",
            "nvdev/sw-gpu/qwen-2.5-7b-atlas": "http://autocomplete-nim:8000/v1",
            "nvdev/sw-gpu/bge-m3": "http://vllm-bge:8000/v1",
        }
        self.assertEqual(routes, expected)

    def test_all_models_use_empty_api_key(self):
        params = _load_litellm_params(ROOT / "litellm-config.yaml")
        for entry in params:
            with self.subTest(model=entry["model_name"]):
                self.assertEqual(entry["api_key"], "")


def _load_litellm_routes(path):
    params = _load_litellm_params(path)
    return {entry["model_name"]: entry["api_base"] for entry in params}


def _load_litellm_params(path):
    try:
        import yaml
    except ImportError:
        config = _parse_litellm_config(path.read_text())
    else:
        config = yaml.safe_load(path.read_text())
    return [
        {
            "model_name": item["model_name"],
            "api_base": item["litellm_params"]["api_base"],
            "api_key": item["litellm_params"]["api_key"],
        }
        for item in config.get("model_list", [])
    ]


def _parse_litellm_config(text):
    config = {"model_list": []}
    current = None
    in_litellm = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("- model_name:"):
            current = {"model_name": stripped.split(":", 1)[1].strip(), "litellm_params": {}}
            config["model_list"].append(current)
            in_litellm = False
        elif current is not None and stripped.startswith("litellm_params:"):
            in_litellm = True
        elif current is not None and in_litellm and stripped.startswith("api_base:"):
            current["litellm_params"]["api_base"] = stripped.split(":", 1)[1].strip()
        elif current is not None and in_litellm and stripped.startswith("api_key:"):
            current["litellm_params"]["api_key"] = stripped.split(":", 1)[1].strip().strip('"')
    return config


if __name__ == "__main__":
    unittest.main()
