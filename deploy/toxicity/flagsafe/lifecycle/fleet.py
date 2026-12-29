"""Offline single-model job generation. The existing STCP visitors are read-only."""
from copy import deepcopy
import json
import re
from pathlib import Path

import yaml

MODELS = {
    "gpt2-small": "GPT-2 Small",
    "llama2-7b-chat": "Llama-2-7B Chat",
    "mistral-7b-base": "Mistral-7B Base",
}
CHANNELS = {
    "gpt2-small": ("safelens-backend-b", 7863),
    "llama2-7b-chat": ("flagsafe-toxicity-llama2", 7864),
    "mistral-7b-base": ("flagsafe-toxicity-mistral", 7865),
}
PROJECT = ("baai-safety", "baai-safety_research")
ROOT = "/share/project/shared/models/flagsafe/toxity"
OVERLAY = ROOT + "/deploy/three-jobs-v1.1.3"
FILES = {"server.py": "/app/server.py", "llama_prefill.py": "/app/reward_model_two_dev/llama_prefill.py"}
IMAGE = r"harbor\.platform\.baai-inner\.ac\.cn/airs-user/[\w.-]+/toxicity-backend:v(1\.0\.4|1\.1\.0|1\.1\.3)"
CREDENTIAL = re.compile(r"[A-Za-z0-9_./+=:@-]+")
ENV_REF = re.compile(r"\{\{\s*\.Envs\.([A-Za-z_][A-Za-z_0-9]*)\s*\}\}")


class PlanError(ValueError):
    """Fixed diagnostics only, safe to display even when reading the active config."""


def validate_plan(plan):
    routes = plan["routes"]
    if set(routes) != set(MODELS):
        raise PlanError("Expected exactly three known model keys")
    if len({r["job_name"] for r in routes.values()}) != len(routes):
        raise PlanError("Duplicate Job name")
    for key, route in routes.items():
        if not re.fullmatch(r"flagsafe-toxicity-[a-z0-9-]+", route["job_name"]) or route["job_name"] == "flagsafe-toxicity-backend":
            raise PlanError("Use a dedicated Toxicity Job name")
        if (route["channel"], route["port"]) != CHANNELS[key]:
            raise PlanError("Unexpected STCP mapping for " + key)
    categories = plan["queue_category"]
    cards = plan["accelerator_model"]
    counts = plan["accelerator_count"]
    if (not isinstance(cards, list) or not cards or not isinstance(categories, list)
            or not isinstance(counts, list) or not (len(categories) == len(cards) == len(counts))):
        raise PlanError("Auto placement requires aligned category, model and count lists")
    if categories != ["dedicated"] + ["idle"] * (len(cards) - 1) or len(cards) < 2:
        raise PlanError("Expected a dedicated candidate followed by idle candidates")
    if any(type(c) is not int or c != 1 for c in counts):
        raise PlanError("Expected one GPU per candidate for this single-device runtime")
    if (not all(isinstance(card, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", card) for card in cards)
            or len(set(zip(categories, cards, counts))) != len(cards)):
        raise PlanError("Invalid GPU model or duplicate auto placement choice")


def commands(image, plan):
    match = re.fullmatch(IMAGE, image)
    if not match:
        raise PlanError("Expected a Jiuding Toxicity v1.0.4, v1.1.0 or v1.1.3 backend image")
    steps = []
    if match[1] != "1.1.3":
        for name, dest in FILES.items():
            digest = plan["overlay_sha256"][name]
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise PlanError("Invalid backend file digest")
            steps.extend([f"install -m 0644 {OVERLAY}/{name} {dest}",
                          f"echo '{digest}  {dest}' | sha256sum -c -"])
    return [r'printf "%s\n" "$$TOXICITY_FRPC_CONFIG_TEXT" > /tmp/toxicity-frpc-provider.toml',
            " && ".join(steps + ["/app/start_backend.sh"])]


def provider(channel):
    return '''serverAddr = "{{ .Envs.FRP_PROVIDER_ADDR }}"
serverPort = 80
transport.protocol = "websocket"
transport.tls.enable = true
auth.method = "token"
auth.token = "{{ .Envs.FRP_TOKEN }}"

[[proxies]]
name = "%s"
type = "stcp"
secretKey = "{{ .Envs.FRP_B_SECRET_KEY }}"
localIP = "127.0.0.1"
localPort = 8000
''' % channel


def toml_loads(text):
    # Used only to prepare jobs on the VM. No new dependency inside the controller.
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            from pip._vendor import tomli as tomllib
    return tomllib.loads(text)


def resolve(value, env):
    match = ENV_REF.fullmatch(value.strip())
    return env.get(match[1], "") if match else value


def check_credential(value):
    if not value or not CREDENTIAL.fullmatch(value) or value.startswith("REPLACE_"):
        raise PlanError("Missing, unsupported or unresolved FRP credential")
    return value


def read_channels(plan, visitor, env):
    """Resolve each secret by exact serverName and loopback port, never by list position."""
    conf = toml_loads(visitor)
    if conf["serverPort"] != 3000 or conf["auth"]["method"] != "token":
        raise PlanError("Unexpected FRP server port or auth method")
    token = check_credential(resolve(conf["auth"]["token"], env))
    keys = {}
    for key, route in plan["routes"].items():
        matches = [v for v in conf["visitors"]
                   if v.get("serverName") == route["channel"] or v.get("bindPort") == route["port"]]
        if len(matches) != 1:
            raise PlanError("Missing or ambiguous visitor for " + key)
        v = matches[0]
        if (v.get("type") != "stcp" or v.get("bindAddr", "127.0.0.1") != "127.0.0.1"
                or (v.get("serverName"), v.get("bindPort")) != CHANNELS[key]):
            raise PlanError("Wrong visitor for " + key)
        keys[key] = check_credential(resolve(v["secretKey"], env))
    return token, keys


def provider_address(env):
    # Visitor and provider use different endpoints. Preserve the existing provider gateway.
    if env.get("TOXICITY_FRPC_CONFIG_TEXT"):
        old = toml_loads(env["TOXICITY_FRPC_CONFIG_TEXT"])
        if (old["serverPort"] != 80 or old["transport"]["protocol"] != "websocket"
                or old["transport"]["tls"]["enable"] is not True
                or len(old["proxies"]) != 1 or old["proxies"][0]["name"] != CHANNELS["gpt2-small"][0]
                or old["proxies"][0]["localPort"] != 8000 or old["proxies"][0]["type"] != "stcp"):
            raise PlanError("Existing provider configuration differs from the expected gateway")
        addr = resolve(old["serverAddr"], env)
    else:
        addr = env.get("FRP_PROVIDER_ADDR", "")
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", addr):
        raise PlanError("Cannot identify the provider gateway")
    return addr


def validate_job(job, key, plan):
    route = plan["routes"][key]
    env = job["envs"]
    resource = job["resource_config"]
    if (job["name"] != route["job_name"] or env.get("TOXICITY_MODEL_KEY") != key
            or job["commands"] != commands(job["image"], plan)
            or env["TOXICITY_FRPC_CONFIG_TEXT"] != provider(route["channel"])
            or env["FRPC_CONFIG"] != "/tmp/toxicity-frpc-provider.toml"
            or env["GENARRM_MODEL_ROOT"] != ROOT or env["GENARRM_DEVICE"] != "cuda:0"
            or (resource["project_set_name"], resource["project_name"]) != PROJECT
            or resource["queue_name"] != "auto" or "priority" in resource or resource.get("roles")
            or any(resource[k] != plan[k] for k in ("queue_category", "accelerator_model", "accelerator_count"))):
        raise PlanError("Unexpected route, image or resource configuration for " + key)


def render(base, plan, image, visitor, front_env, *, preview=False):
    """Return the three specs, without changing any source file or visitor."""
    validate_plan(plan)
    if ("search" in base or "remote" in base or base["job"]["name"] != "flagsafe-toxicity-backend"
            or base["experiment"]["name"] != "flagsafe-toxicity-jrun"):
        raise PlanError("Expected the existing standalone Toxicity Job")
    token, keys = read_channels(plan, visitor, front_env)
    old_env = base["job"]["envs"]
    addr = provider_address(old_env)
    if old_env.get("FRP_TOKEN") and old_env["FRP_TOKEN"] != token:
        raise PlanError("Existing provider and visitor tokens differ. Confirm the current FRP credentials")
    docs = {}
    for key, route in plan["routes"].items():
        doc = deepcopy(base)
        ex = doc["experiment"]
        job = doc["job"]
        job.update(name=route["job_name"], image=image, commands=commands(image, plan))
        resource = job["resource_config"]
        for section in (ex, resource):
            for field, expected in zip(("project_set_name", "project_name"), PROJECT):
                if section.get(field, expected) != expected:
                    raise PlanError("Unexpected project. Inspect the original Job")
            # jrun 0.3.0 rejects the old numeric ID fields.
            for field in ("proj_id", "projset_id"):
                section.pop(field, None)
        resource.pop("priority", None)
        resource.update(queue_name="auto", project_set_name=PROJECT[0], project_name=PROJECT[1],
                        **{k: plan[k] for k in ("queue_category", "accelerator_model", "accelerator_count")})
        env = job["envs"]
        # A job must never carry the other two channels' credentials.
        for field in list(env):
            if field.startswith("FRP_") and ("KEY" in field or "SECRET" in field or "TOKEN" in field):
                del env[field]
        env.update(TOXICITY_MODEL_KEY=key, GENARRM_DEVICE="cuda:0", FRP_PROVIDER_ADDR=addr,
                   FRPC_CONFIG="/tmp/toxicity-frpc-provider.toml",
                   FRP_TOKEN=token, FRP_B_SECRET_KEY=keys[key],
                   TOXICITY_FRPC_CONFIG_TEXT=provider(route["channel"]))
        validate_job(job, key, plan)
        if preview:
            # jrun prints envs during dry-run. Use placeholders for every env value.
            job["envs"] = {field: "DRY_RUN_ONLY" for field in env}
        docs[key] = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    return docs


def prepare_input(payload, base):
    plan = yaml.safe_load(payload["plan"])
    plan["overlay_sha256"] = payload["hashes"]
    image = payload.get("image") or base["job"]["image"]
    docs = render(base, plan, image, payload["visitor"], payload["env"],
                  preview=payload["mode"] != "prepare")
    return {"plan": plan, "docs": docs, "image": image.rsplit("/", 1)[-1]}


if __name__ == "__main__":
    # Called by prepare.py through a private pipe inside the existing controller.
    import sys
    try:
        payload = json.load(sys.stdin)
        result = prepare_input(payload, yaml.safe_load(Path("/etc/toxicity/job.yaml").read_bytes()))
        if sys.stdout.isatty():
            raise PlanError("This command expects a pipe")
        json.dump(result, sys.stdout)
    except (ValueError, KeyError, TypeError, ImportError, OSError, yaml.YAMLError) as exc:
        # A parser traceback may contain actual secrets. Only known validation errors are safe.
        sys.exit(str(exc) if isinstance(exc, PlanError) else
                 "Invalid source data or missing dependency: " + type(exc).__name__)
