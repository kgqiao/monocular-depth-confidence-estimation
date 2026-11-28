# use confhead

## Local service for running confhead on the edge

Allows you to run DA2 + conhead confidence on a live RGB image stream. The image stream either comes from pre-recorded video files, or from the device webcam. The checkpoints and models are stored in a local cache. A frontend web UI shows the image stream in three frames: (1) the source video, (2) the DA2 depth prediction, colorized LUT, (3) the confhead confidence grid.

## Run the Demo

You need `uv`, Node 22, and a Hugging Face login that can read `csci566-depthconf/confhead` (`hf auth login`).

```sh
cd use-confhead/backend
uv sync
uv run use-confhead setup          # depth weights, the m1-features-only head, the Fiji LUT files
uv run use-confhead nuscenes-video ../../datasets/nuscenes/v1.0-mini --scene scene-0061   # video, radar, vehicle boxes, lidar reference

cd ../frontend
npm install && npm run build

cd ../backend
uv run use-confhead serve          # then open http://127.0.0.1:8000
```

To use the camera, run `uv run use-confhead camera` once in the same terminal and allow access when macOS asks. Any `.mp4` or `.mov` copied into `appdata/video_sources/` appears in the source list after a page reload.

| Command | What it does |
|---|---|
| `use-confhead fetch head --list` | Lists the runs in the Hugging Face repository |
| `use-confhead fetch head <run>...` | Downloads `best.pt` and the config of each run |
| `use-confhead list` | Prints what `appdata/` holds |
| `use-confhead camera --record 20 --name desk` | Records 20 seconds of camera video into the library |
| `use-confhead bench` | Times every input size and precision on a library video |

To work on the frontend, run `uv run use-confhead serve` and, in `frontend/`, `npm run dev`. The dev server passes `/api` and `/ws` to port 8000.

## How a Frame Becomes Confidence

The backend imports the `confhead` package, so a frame goes through the steps of the cache build: the same resize, the same decoder tap, and the same area average onto the grid of two cells per patch. On a nuScenes image, the features and the disparity match the training cache to rounding error.

A head reads up to four input groups. Every source gives the decoder features and the depth. Radar comes only with a clip that `use-confhead nuscenes-video` wrote: the command stores the radar points of every frame beside the video, and the backend builds the radar channels from them as the training does. At a keyframe, the points and the two radar channels equal the training cache. No source gives temporal spread, which needs camera poses and a metric fit. The app fills a missing group with zeros and says so under the head picker.

| Head | On a nuScenes clip | On a camera or another video |
|---|---|---|
| `m1-features-only` (default) | Every input is exact | Every input is exact |
| `m1-no-temporal` | Every input is exact | Radar is zero, which matches "no radar return" in training |
| `m2-radar-lidar-fit` | Radar is zero, because a clip carries no lidar for the fit | Radar is zero |
| Any head with temporal spread | Temporal spread is zero | Temporal spread and radar are zero |

Zero temporal spread does not occur in training, so expect overconfident output from those heads. Between keyframes, a frame takes the radar sweep nearest to it in time and the four before it, per radar.

The confidence shown is `1 - p_error`. "Undo the class weight" subtracts `log(pos_weight)` from the logit, which removes the bias that the weighted training loss adds. The order of the cells stays the same either way.

## Depth of a Tracked Vehicle

This view tests one idea: the mean depth of a vehicle, frame to frame, is smoother over its confident pixels than over all its pixels. It is a hypothesis, and the app shows whatever the data gives.

`use-confhead nuscenes-video` stores the annotated vehicles of every frame beside the video: the 2D box, the track, and the true distance. nuScenes annotates keyframes only, so a frame between two keyframes gets each vehicle at an interpolated pose. For every box, the backend sums the disparity of its pixels by the confidence of their grid cell, so the threshold slider moves the filtered mean without a new inference.

The chart shows one vehicle: the mean over all pixels of its box, the mean over the pixels at or above the threshold, and the true inverse distance. Each line is divided by its own mean, so the three share an axis. Click a box on the source or depth frame to choose the vehicle. Use "Every frame" playback and let the clip run once, so that every frame is in the chart.

Jitter is the number to compare: how far a frame's value lies from the midpoint of its two neighbors, as a share of the value, averaged over the track. A value that changes at a steady rate scores 0. The line under the chart counts the vehicles that are smoother with the filter.

On the two mini clips with `m1-no-temporal`, the result is mixed. At threshold 0.5, the filter is smoother on 7 of 12 vehicles of scene-0061 and 6 of 10 of scene-1094, and the median jitter is the same with and without it (2.5% and 3.2%).

## Can a Vehicle's Distance Be Trusted?

This view tests what the head was trained for: saying where the depth is wrong. A driver-assist system could use it to ignore a distance estimate that it should not act on.

`use-confhead nuscenes-video` also stores the lidar points of every frame, each marked with the vehicle whose 3D box holds it. For each vehicle in each frame, the backend computes two numbers:

- **Confidence**: the mean confidence over the middle 60% of the box, per side. The rim of a box is mostly background.
- **Depth error**: the disparity is fitted to all the lidar points of the frame, as the training labels do. The error is the median relative error of that metric depth at the lidar points on the vehicle.

The chart puts one dot per vehicle and frame, confidence against error. The threshold slider splits the dots into trusted and not trusted, and the frames show it: a trusted vehicle gets a solid green box with a check, and one below the threshold gets a dashed yellow box with a question mark. The line under the chart gives the median error of each group. It also gives the result of splitting the same dots by true distance alone, which is the baseline the head has to beat.

With `m1-no-temporal` at threshold 0.5, over every frame of each clip:

| Clip | Trusted | Not trusted | Nearest, same count | The rest by distance |
|---|---:|---:|---:|---:|
| scene-0061 (day) | 6.8% of 421 | 15.6% of 279 | 7.0% | 13.8% |
| scene-1094 (night) | 7.5% of 222 | 9.4% of 347 | not measured | not measured |

In the day clip, confidence separates good from bad distances, and only a little better than distance alone. In the night clip the gap is small. As a ranking of "error above 10%" (AUC, 0.5 is chance), confidence scores 0.74 in the day clip against 0.71 for distance, and 0.61 at night against 0.45.

The metric scale comes from lidar, which a deployed car may not have. The radar fit was tried and is too inaccurate for this: the median distance error with it is 30% to 47%.

## Frame Rate

Measured on an Apple M4 Pro with MPS, on 1600 x 900 nuScenes frames. Depth Anything V2 takes over 90% of each frame, and the head takes about 1 ms.

| Short side | Grid | Half precision | Full precision |
|---:|---:|---:|---:|
| 518 px (trained) | 132 x 74 | 6.7 fps | 5.7 fps |
| 448 px | 114 x 64 | 9.0 fps | 7.8 fps |
| 392 px | 100 x 56 | 11.9 fps | 10.3 fps |
| 336 px | 86 x 48 | 15.2 fps | 13.7 fps |
| 280 px | 72 x 40 | 20.0 fps | 18.3 fps |

The heads trained at 518 px. A smaller input is faster, but mean confidence on a test frame fell from 0.57 at 518 px to 0.45 at 280 px, and no one has scored the heads at the smaller sizes.

## Limits

- The camera path is untested on real frames: the session that built the app had no camera permission. Opening a camera without permission gives a clear error in the UI.
- The heads trained on nuScenes driving scenes. A room seen by a webcam is outside that data.
- The camera names in the source list come from `system_profiler` in the order OpenCV is believed to use. `use-confhead camera --index N` shows what an index opens.
- Of phase 2, only the confidence gate exists: a threshold that hatches out depth in low-confidence cells. It does not smooth depth over time.

### Requirements (phase 1)

Capabilities

- use the device inputs camera as a source
- use offline video files as source (e.g. NuScenes mini, or pre-recorded webcam video)
- run DA2 on device at max possible framerate
- run the confhead inference at max possible framerate
- a local utility (cli, or API) lets us download a confhead model checkpoint from our huggingface repo (https://huggingface.co/csci566-depthconf/confhead)

UI / UX

- Select source video (from library or start live cam)
- Visualize DA2 predictions on frames
- Color LUT is selectable (use imagej + fiji LUTs)
- Visualize confhead results on frame
- Support view mode: side by side, all three frames side by side (rgb, depth, confhead)
- Support view mode: single frame canvas, select which mode you want to focus on (rgb, depth, confhead)
- Support data visualization of depth predictions without confhead (historgram style, number of grid chunks at certain depths, no metric calibration is ok)
- Support data visualization of confidence distribution on all grid squares of the image

### Requirements (phase 2)

- Add a frame selector to smooth depth predictions by dropping low-confidence predictions
- (Depending on performance) Add object detection to 3rd voxel occupancy grid

### Design

#### Local App Data

`appdata/` holds local app data:
- downloaded model chcekpoints
- video sequence files

#### Backend

- PyTorch + python
- Runtime target is Apple M4 Pro 

#### Frontend

- Typescript
- Vite
- Any framework, or no framework, is fine
- Use shadcn frontend design system
