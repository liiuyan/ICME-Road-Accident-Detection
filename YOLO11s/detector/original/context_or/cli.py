import argparse
import json

from . import pipeline


def main():
    parser = argparse.ArgumentParser(description="Minimal Context + OR, detector-neutral full workflow")
    sub = parser.add_subparsers(dest="command", required=True)
    ext = sub.add_parser("extract")
    for key in ("config", "manifest", "output"):
        ext.add_argument("--" + key, required=True)
    ext.add_argument("--splits", nargs="+", default=["train", "val"])
    ext.add_argument("--bundle")
    ext.add_argument("--topk", type=int, default=12)
    ext.add_argument("--scales", type=float, nargs="+", default=[1.5, 2.0])
    ext.add_argument("--storage-dtype", choices=["float16", "float32"], default="float16")
    ext.add_argument("--device", default="cpu")
    tr = sub.add_parser("train")
    tr.add_argument("--cache", dest="cache_path", required=True)
    tr.add_argument("--output", required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--hidden-dim", type=int, default=128)
    tr.add_argument("--dropout", type=float, default=0.2)
    tr.add_argument("--device", default="cpu")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--cache", dest="cache_path", required=True)
    ev.add_argument("--bundle", dest="bundle_path", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--split", choices=["val", "test", "finaltest"], default="test")
    ev.add_argument("--device", default="cpu")
    pr = sub.add_parser("predict")
    for key in ("config", "manifest", "output"):
        pr.add_argument("--" + key, required=True)
    pr.add_argument("--bundle", dest="bundle_path", required=True)
    pr.add_argument("--device", default="cpu")
    au = sub.add_parser("audit")
    au.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    function = pipeline.audit_output if command == "audit" else getattr(pipeline, command)
    print(json.dumps(function(**args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

