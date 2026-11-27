# use confhead

## Local service for running confhead on the edge

Allows you to run DA2 + conhead confidence on a live RGB image stream. The image stream either comes from pre-recorded video files, or from the device webcam. The checkpoints and models are stored in a local cache. A frontend web UI shows the image stream in three frames: (1) the source video, (2) the DA2 depth prediction, colorized LUT, (3) the confhead confidence grid.

### Requirements (phase 1)

Capabilities

- use the device inputs camera as a source
- use offline video files as source (e.g. NuScenes mini, or pre-recorded webcam video)
- run DA2 on device at max possible framerate
- run the confhead inference at max possible framerate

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
