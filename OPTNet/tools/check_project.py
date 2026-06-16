from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optnet.config import build_model_config, load_config


REQUIRED_FILES = [
    "README.md",
    "requirements.txt",
    "environment.yml",
    "configs/smoke.yaml",
    "configs/optnet_r50_fpn.yaml",
    "optnet/models/optnet.py",
    "optnet/models/oaqi.py",
    "optnet/models/transformer.py",
    "optnet/losses/criterion.py",
    "optnet/losses/matcher.py",
    "optnet/losses/geometry.py",
    "optnet/data/synthetic.py",
    "optnet/engine/trainer.py",
    "tools/train.py",
    "tools/smoke_test.py",
]


def main() -> None:
    missing = [f for f in REQUIRED_FILES if not (ROOT / f).exists()]
    if missing:
        print("Missing files:")
        for item in missing:
            print(f"  - {item}")
        raise SystemExit(1)

    raw_cfg = load_config(ROOT / "configs/smoke.yaml")
    model_cfg = build_model_config(raw_cfg)
    print("Project structure OK.")
    print(f"Smoke config: backbone={model_cfg.backbone}, d_model={model_cfg.d_model}, queries={model_cfg.num_queries}")
    print("Install PyTorch environment, then run:")
    print("  python tools/smoke_test.py --config configs/smoke.yaml")


if __name__ == "__main__":
    main()
