"""``signers`` CLI — extract / train / test / convert."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signers",
        description="ASL recognition pipeline: extract → train → test → convert",
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("extract", help="dataset images → landmarks.csv")
    p.add_argument("--dataset", default="../../data/sign/us", help="image dir (LABEL/*.jpg)")
    p.add_argument("--output", default="landmarks.csv", help="output CSV path")
    p.add_argument(
        "--landmarker",
        default="models/hand_landmarker.task",
        help="hand_landmarker.task model path",
    )

    p = sub.add_parser("train", help="landmarks.csv → sign_model.pkl")
    p.add_argument("--csv", default="landmarks.csv", dest="csv_path")
    p.add_argument("--output", default="models/sign_model.pkl")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-estimators", type=int, default=200)

    p = sub.add_parser("test", help="webcam realtime inference")
    p.add_argument("--model", default="models/sign_model.pkl")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument(
        "--landmarker",
        default="models/hand_landmarker.task",
        help="hand_landmarker.task model path",
    )

    p = sub.add_parser("convert", help="sign_model.pkl → model.onnx")
    p.add_argument("--model", default="models/sign_model.pkl")
    p.add_argument("--output", default="models/sign_model.onnx")
    p.add_argument("--opset", type=int, default=12)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.stage == "extract":
        from signers_pipeline import extract

        extract.run(args.dataset, args.output, model_path=args.landmarker)
    elif args.stage == "train":
        from signers_pipeline import train

        train.run(
            args.csv_path,
            output_pkl=args.output,
            test_size=args.test_size,
            seed=args.seed,
            n_estimators=args.n_estimators,
        )
    elif args.stage == "test":
        from signers_pipeline import realtime

        realtime.run(
            args.model, camera=args.camera, landmarker_path=args.landmarker
        )
    elif args.stage == "convert":
        from signers_pipeline import convert

        convert.run(args.model, args.output, opset=args.opset)
    else:  # pragma: no cover - argparse enforces choices
        print(f"unknown stage: {args.stage}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
