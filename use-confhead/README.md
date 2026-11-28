# use confhead

A live viewer for our confidence head. It plays a camera or a video and shows three pictures side by side. They are the source, the depth from Depth Anything V2, and how far the confidence head trusts that depth.

## Quickstart

You need three things first:

- [`uv`](https://docs.astral.sh/uv/)
- Node 22
- A Hugging Face login that can read `csci566-depthconf/confhead`. Run `hf auth login` once.

Download the models and build the page. You do this one time.

```sh
cd use-confhead/backend
uv sync
uv run use-confhead setup

cd ../frontend
npm install
npm run build
```

Start the viewer:

```sh
cd ../backend
uv run use-confhead serve
```

Open http://127.0.0.1:8000, pick a source at the top of the page, and the three pictures start.

## Add Something to Watch

A new install has no videos, so add at least one of these.

**Your camera.** Run this once in the terminal that will start the viewer, and allow access when macOS asks:

```sh
uv run use-confhead camera
```

**Your own video.** Copy any `.mp4` or `.mov` into `appdata/video_sources/` and reload the page.

**A nuScenes driving clip.** This is the best choice for the demo. Only these clips show the vehicle boxes and the two vehicle charts. You need the nuScenes mini dataset on disk.

```sh
uv run use-confhead nuscenes-video ../../datasets/nuscenes/v1.0-mini --scene scene-0061
```

## Use the Viewer

- **Source and view**: choose the camera or a video, and switch between all three pictures and one large picture.
- **Head**: choose which trained confidence head runs. The page tells you when a head lacks an input that this source cannot give.
- **Colors**: choose the color table for the depth and for the confidence.
- **Confidence threshold**: one slider sets what counts as trusted, on the pictures and in the charts.
- **Vehicles**: on a nuScenes clip, click a box to follow that vehicle. Green with a check means its distance is trusted. Yellow with a question mark means it is not.
- **Question marks**: each chart has one beside its title. Click it to read what the chart shows.

For the vehicle charts, set "Video playback" to "Every frame" and let the clip run through once.

## More Commands

Run these from `backend/` with `uv run` in front.

| Command | What it does |
|---|---|
| `use-confhead fetch head --list` | Lists the heads you can download |
| `use-confhead fetch head <name>` | Downloads a head, which then appears in the head picker |
| `use-confhead list` | Shows the models and videos you have |
| `use-confhead camera --record 20 --name desk` | Records 20 seconds from the camera as a video |
| `use-confhead bench` | Measures the frame rate at each input size |

## If Something Goes Wrong

- **The camera does not open.** macOS gives camera access per terminal app. Run `uv run use-confhead camera` in the same terminal and allow it.
- **The source list is empty.** Add a video as above, then reload the page.
- **A nuScenes clip shows no boxes or charts.** The clip was made by an older version. Run the `nuscenes-video` command again.
- **The picture is slow.** Expect about 6 frames per second on an M4 Pro. Lower "Model input, short side" in the side panel for more.

## Work on the Page

Run `uv run use-confhead serve` in `backend/` and `npm run dev` in `frontend/`. The dev server reloads the page as you edit.

## More Detail

[NOTES.md](NOTES.md) explains how a frame becomes a confidence picture, what the two vehicle experiments found, the measured frame rates, the known limits, and the original requirements.
