from argparse import ArgumentParser
from pathlib import Path
from sorbonne import CAMERAS
from . import Env
from .runner import episode, aggregate, encode


def main():
    parser = ArgumentParser(description="Run a Sorbonne task in simulation")
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=["isaac", "mujoco"], default="isaac")
    parser.add_argument("--quality", default="rtx-speed")
    parser.add_argument("--camera", choices=CAMERAS, default="wrist")
    parser.add_argument("--camera-delay", type=float)
    parser.add_argument("--command-delay", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=0.25)
    parser.add_argument("--limit", type=float, default=12.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Invalid repeat count")
    if args.video and args.quality == "off":
        parser.error("Video requires cameras")
    views = (
        (args.camera,) + tuple(k for k in CAMERAS if k != args.camera)
        if args.video
        else (args.camera,)
    )
    results = []
    with Env(
        engine=args.engine,
        quality=args.quality,
        views=views,
        camera_delay=args.camera_delay,
        command_delay=args.command_delay,
    ) as env:
        for i in range(args.repeat):
            path = args.output / str(i + 1) if args.repeat > 1 else args.output
            preview = None
            if args.video:
                from .video import Video

                preview = Video(path)
            try:
                result = episode(
                    env,
                    args.policy,
                    path,
                    timeout=args.timeout,
                    limit=args.limit,
                    preview=preview,
                )
            finally:
                if preview:
                    preview.close()
            results.append(result)
            print(encode(result), flush=True)
    summary = encode(aggregate(results))
    (args.output / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
