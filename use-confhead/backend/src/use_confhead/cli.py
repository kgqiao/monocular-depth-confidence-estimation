"""The use-confhead command.

    use-confhead setup                         the depth weights, the default head, and the LUT files
    use-confhead fetch da2 [--encoder vitb]
    use-confhead fetch head <run>... [--revision <tag>]
    use-confhead fetch head --list             the runs of the Hugging Face repository
    use-confhead fetch luts
    use-confhead list                          what the app data holds
    use-confhead nuscenes-video <dataroot> [--scene scene-0061] [--camera CAM_FRONT]
    use-confhead camera [--index 0] [--record 20 --name desk]
    use-confhead bench [<video>] [--checkpoint <run>]
    use-confhead serve [--host 127.0.0.1] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .paths import APPDATA, DA2_DIR, LUT_DIR, VIDEO_DIR

NUSCENES_CAMERA_FPS = 12.0


def _setup(args: argparse.Namespace) -> None:
    from . import assets
    print(f"depth weights  {assets.fetch_da2()}")
    print(f"head           {assets.fetch_head(assets.DEFAULT_RUN)}")
    _fetch_luts(args)


def _fetch_da2(args: argparse.Namespace) -> None:
    from . import assets
    print(assets.fetch_da2(args.encoder))


def _fetch_head(args: argparse.Namespace) -> None:
    from . import assets
    if args.list:
        local = {r.name for r in assets.local_runs()}
        for run in assets.remote_runs(revision=args.revision):
            print(f"{run}{'  (downloaded)' if run in local else ''}")
        return
    if not args.runs:
        sys.exit("name one or more runs, or pass --list to see them")
    for run in args.runs:
        print(assets.fetch_head(run, revision=args.revision))


def _fetch_luts(args: argparse.Namespace) -> None:
    from . import assets
    written, errors = assets.fetch_luts()
    print(f"LUT files      {len(written)} in {LUT_DIR}")
    for name, why in errors.items():
        print(f"  skipped {name}: {why}")


def _list(args: argparse.Namespace) -> None:
    from . import assets, luts
    from .model import describe
    from .sources import list_cameras, list_videos
    print(f"app data: {APPDATA}\n\ndepth weights")
    for path in sorted(DA2_DIR.glob("*.pth")):
        print(f"  {path.name}  {path.stat().st_size / 1e6:.0f} MB")
    print("\nheads")
    for run in assets.local_runs():
        info = describe(run)
        missing = f"; zero-filled on a live stream: {', '.join(info.zero_filled)}" if info.zero_filled else ""
        print(f"  {info.name}  {info.channels} channels ({', '.join(info.groups)}){missing}")
    print("\nvideos")
    for video in list_videos():
        print(f"  {video.name}  {video.width}x{video.height}  {video.fps:.1f} fps  {video.frames} frames")
    print("\ncameras")
    for camera in list_cameras():
        print(f"  {camera['index']}  {camera['name']}")
    print(f"\nLUTs: {len(luts.all_tables(LUT_DIR))}")


def _nuscenes_video(args: argparse.Namespace) -> None:
    import cv2
    root = args.dataroot.expanduser()
    tables = next((p for p in sorted(root.glob("v1.0-*")) if (p / "sample_data.json").is_file()), None)
    if tables is None:
        sys.exit(f"{root} holds no v1.0-*/sample_data.json; pass the folder that holds samples/ and sweeps/")
    scenes = {s["token"]: s["name"] for s in json.loads((tables / "scene.json").read_text())}
    scene_of = {s["token"]: scenes[s["scene_token"]] for s in json.loads((tables / "sample.json").read_text())}
    by_scene: dict[str, list[tuple[int, str]]] = {}
    for sd in json.loads((tables / "sample_data.json").read_text()):
        if Path(sd["filename"]).parts[1] == args.camera:
            by_scene.setdefault(scene_of[sd["sample_token"]], []).append((sd["timestamp"], sd["filename"]))
    wanted = args.scene or sorted(by_scene)
    unknown = [s for s in wanted if s not in by_scene]
    if unknown:
        sys.exit(f"no {args.camera} images for {', '.join(unknown)}; the scenes here: {', '.join(sorted(by_scene))}")
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for scene in wanted:
        files = [root / name for _, name in sorted(by_scene[scene])]
        files = [f for f in files if f.is_file()]
        if not files:
            print(f"{scene}: the image files are not on disk; skipped")
            continue
        out = VIDEO_DIR / f"nuscenes-{scene}-{args.camera}.mp4"
        writer = None
        for f in files:
            image = cv2.imread(str(f))
            if writer is None:
                h, w = image.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), NUSCENES_CAMERA_FPS, (w, h))
            writer.write(image)
        writer.release()
        print(f"{out}  {len(files)} frames, {len(files) / NUSCENES_CAMERA_FPS:.0f} s")


def _camera(args: argparse.Namespace) -> None:
    import cv2
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.index, backend)
    if not cap.isOpened():
        sys.exit(f"camera {args.index} did not open. On macOS, allow the camera for this terminal in "
                 "System Settings > Privacy & Security > Camera, then run this again.")
    ok, image = cap.read()
    if not ok:
        sys.exit(f"camera {args.index} opened but gave no frame")
    h, w = image.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"camera {args.index}: {w}x{h}, {fps:.0f} fps")
    if args.record:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        out = VIDEO_DIR / f"{args.name}.mp4"
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        frames, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < args.record:
            ok, image = cap.read()
            if not ok:
                break
            writer.write(image)
            frames += 1
        writer.release()
        print(f"{out}  {frames} frames, {time.perf_counter() - t0:.0f} s")
    cap.release()


def _bench(args: argparse.Namespace) -> None:
    import cv2
    import numpy as np

    from . import assets
    from .engine import SHORT_SIDES, default_checkpoint
    from .model import PRECISIONS, Pipeline
    from .sources import list_videos, video_path
    name = args.checkpoint or default_checkpoint()
    run = next((r for r in assets.local_runs() if r.name == name), None)
    if run is None:
        sys.exit("no checkpoint in the app data; run `use-confhead setup`")
    videos = list_videos()
    if args.video is None and not videos:
        sys.exit(f"no video in {VIDEO_DIR}; add one, or make one with `use-confhead nuscenes-video`")
    path = video_path(args.video or videos[0].name)
    cap = cv2.VideoCapture(str(path))
    frames = [image for ok, image in (cap.read() for _ in range(args.frames)) if ok]
    cap.release()
    pipeline = Pipeline(args.device)
    h, w = frames[0].shape[:2]
    print(f"{run.name} on {pipeline.device}, {path.name} ({w}x{h}), median of {len(frames)} frames\n")
    print(f"{'precision':<10}{'short side':>11}{'input':>11}{'grid':>9}{'fps':>7}{'preprocess':>12}{'depth':>8}{'head':>7}{'display':>9}  ms")
    for precision in PRECISIONS:
        pipeline.load(run, precision)
        for short_side in SHORT_SIDES:
            pipeline.infer(frames[0], short_side)
            results, times = [], []
            for image in frames:
                t0 = time.perf_counter()
                results.append(pipeline.infer(image, short_side))
                times.append(time.perf_counter() - t0)
            stage = {k: np.median([r.timing[k] for r in results]) for k in results[0].timing}
            r = results[0]
            print(f"{precision:<10}{short_side:>11}{f'{r.depth.shape[1]}x{r.depth.shape[0]}':>11}"
                  f"{f'{r.confidence.shape[1]}x{r.confidence.shape[0]}':>9}{1 / np.median(times):>7.1f}"
                  f"{stage['preprocess']:>12.1f}{stage['depth']:>8.1f}{stage['head']:>7.1f}{stage['display']:>9.1f}")


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .engine import Engine
    from .server import create_app
    uvicorn.run(create_app(Engine(args.device)), host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="use-confhead", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="download the depth weights, the default head, and the LUT files").set_defaults(run=_setup)

    fetch = sub.add_parser("fetch", help="download one kind of file").add_subparsers(dest="what", required=True)
    da2 = fetch.add_parser("da2", help="the Depth Anything V2 weights")
    da2.add_argument("--encoder", default="vitb", choices=("vits", "vitb", "vitl"))
    da2.set_defaults(run=_fetch_da2)
    head = fetch.add_parser("head", help="head checkpoints from the Hugging Face repository")
    head.add_argument("runs", nargs="*")
    head.add_argument("--list", action="store_true", help="print the runs of the repository")
    head.add_argument("--revision", help="a tag or commit of the repository")
    head.set_defaults(run=_fetch_head)
    fetch.add_parser("luts", help="the LUT files of Fiji").set_defaults(run=_fetch_luts)

    sub.add_parser("list", help="print what the app data holds").set_defaults(run=_list)

    video = sub.add_parser("nuscenes-video", help="write the camera images of nuScenes scenes as videos")
    video.add_argument("dataroot", type=Path, help="the folder that holds samples/, sweeps/, and v1.0-*/")
    video.add_argument("--scene", nargs="+", help="scene names; every scene when left out")
    video.add_argument("--camera", default="CAM_FRONT")
    video.set_defaults(run=_nuscenes_video)

    camera = sub.add_parser("camera", help="open a camera once, which also asks macOS for access")
    camera.add_argument("--index", type=int, default=0)
    camera.add_argument("--record", type=float, default=0.0, metavar="SECONDS", help="record a video into the app data")
    camera.add_argument("--name", default="camera", help="file name of the recording, without .mp4")
    camera.set_defaults(run=_camera)

    bench = sub.add_parser("bench", help="time the pipeline at every input size and precision")
    bench.add_argument("video", nargs="?", help="a video of the app data; the first one when left out")
    bench.add_argument("--checkpoint")
    bench.add_argument("--frames", type=int, default=20)
    bench.add_argument("--device", default="auto")
    bench.set_defaults(run=_bench)

    serve = sub.add_parser("serve", help="run the API and the built frontend")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="auto")
    serve.set_defaults(run=_serve)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
