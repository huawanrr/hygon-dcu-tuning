import argparse
import json
import platform
from importlib import metadata


def versions():
    info = {"python": platform.python_version()}
    for package in ("torch", "triton"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[package] = None
    return info


def hip_device(index=None):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("no available PyTorch HIP device")
    if index is None:
        index = torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError("invalid visible device index")
    d = torch.cuda.get_device_properties(index)
    props = {k: getattr(d, k, None) for k in (
        "name", "gcnArchName", "total_memory", "multi_processor_count",
        "warp_size", "shared_memory_per_block")}
    props.update(hip=torch.version.hip, visible_index=index)
    return props


def main():
    p = argparse.ArgumentParser(description="Read package versions, optionally query an authorized HIP device")
    p.add_argument("--hip", action="store_true")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    if a.index is not None and not a.hip:
        p.error("--index requires --hip")
    info = versions()
    try:
        info["device"] = hip_device(a.index) if a.hip else "not queried"
    except (ImportError, RuntimeError, ValueError, OSError) as e:
        p.error(str(e))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
