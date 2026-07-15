# Digital Twin Setup

This setup drives the LIBERO object layout directly from the real tabletop.

The policy still runs in LIBERO. The real table now provides the initial cube and bin layout through ArUCo detection instead of relying only on seeded layout randomization.

## 1. Source of truth

The only source of truth for digital twin parameters is now:

- `lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py`

Edit the `TWIN_CONFIG` block near the top of that file.

The settings you are expected to edit there are:

- `camera.source_mode`
- `camera.stream_url`
- `camera.device_index`
- `camera.width`
- `camera.height`
- `camera.flush_grabs_per_read`
- `camera.rotate`
- `camera.flip`
- `camera.intrinsics_mode`
- `camera.hfov_deg`
- `camera.vfov_deg`
- `camera.fx_px`
- `camera.fy_px`
- `camera.cx_px`
- `camera.cy_px`
- `camera.dist_coeffs`
- `aruco.workspace_marker_length_m`
- `aruco.bin_marker_length_m`
- `aruco.workspace_markers`
- `aruco.workspace_center_spacing_x_m`
- `aruco.workspace_center_spacing_y_m`
- `aruco.workspace_active_inset_x_m`
- `aruco.workspace_active_inset_y_m`
- `libero.cube_layout_bounds_m`
- `libero.bin_layout_bounds_m`
- `outputs.calibration_overlay_image`
- `bins.definitions.sorting_bin_red_1.marker_id`
- `bins.definitions.sorting_bin_green_1.marker_id`
- `bins.marker_plane_z_m`
- `bins.definitions.*.marker_center_offset_x_m`
- `bins.definitions.*.marker_center_offset_y_m`
- `cubes.center_estimation`
- `cubes.top_surface_plane_z_m`
- `cubes.bin_mask_camera_padding_px`
- `cubes.bin_mask_camera_edge`
- `cubes.top_surface_reference_edge`
- `cubes.top_surface_height_fraction`
- `cubes.top_surface_min_fraction`
- `cubes.top_surface_open_kernel_px`
- `cubes.hsv`

There is no JSON config dependency anymore.

If the physical marker-center rectangle changes, the only board-size values you
need to edit are:

- `aruco.workspace_center_spacing_x_m`
- `aruco.workspace_center_spacing_y_m`

## 2. Physical assumptions

This code now assumes:

- the camera is on the side opposite the robot
- the 4 workspace markers are fixed on the table plane
- the bin markers are placed **inside the bins** and are visible from the camera
- the bin markers are parallel to the table plane
- the bin markers are centered inside the bins

Because everything used for localization is now on the same plane, the twin no longer depends on ChArUco or camera intrinsics.
The workspace markers still define the board plane. The cube-center fix now uses
an editable camera model from `TWIN_CONFIG` so the top-surface point is
intersected with the cube-top plane instead of being projected through the
table-plane homography.

## 3. Table reference frame

The table frame is:

- origin = center of workspace marker `near_left`
- `+x` = robot right
- `+y` = away from the robot, toward the camera

No taped workspace box is required.

The 4 workspace markers define the table frame.

## 4. Workspace marker IDs and placement

Default IDs:

- `0` = `near_left`
- `1` = `near_right`
- `2` = `far_right`
- `3` = `far_left`

Default marker size:

- workspace markers: `57 mm`

Current marker-center coordinates:

These values are the rectangular `54 cm x 50 cm` workspace configured in
`TWIN_CONFIG`. Marker `0` is the board origin. +x follows marker `0 -> 1`;
+y follows marker `0 -> 3`.

Place the marker centers like this in table-frame meters:

- ID `0`: `(0.000, 0.000)`
- ID `1`: `(0.540, 0.000)`
- ID `2`: `(0.540, 0.500)`
- ID `3`: `(0.000, 0.500)`

Layout from above:

```text
camera side

ID 3 ---------------------- ID 2
 |                           |
 |      active workspace     |
 |                           |
ID 0 ---------------------- ID 1

robot side
```

Important:

- this is the robot-centric table frame
- the live phone image looks left-right mirrored relative to this frame because the camera is on the side opposite the robot

The active source workspace is currently defined by the robot-side edge
`ID 0 -> ID 1` and the left-side depth edge `ID 0 -> ID 3`:

- `workspace_active_inset_x_m = 0.0`
- `workspace_active_inset_y_m = 0.0`

So the board footprint region in table-frame coordinates is:

- `x in [0.0000, 0.5400]`
- `y in [0.0000, 0.5000]`

The `full_board` source-layout mode uses this complete marker-center rectangle
as the legal source region for both cubes and bins.

Current physical source center bounds:

- cubes:
  - `x in [0.0000, 0.5400]`
  - `y in [0.0000, 0.5000]`
  - size `54.0 cm x 50.0 cm` in the calibrated board frame
- bins:
  - `x in [0.0000, 0.5400]`
  - `y in [0.0000, 0.5000]`
  - size `54.0 cm x 50.0 cm` in the calibrated board frame

Those object-center source bounds are not edited manually anymore. They are
calculated automatically from:

- the explicit marker-center coordinates in `aruco.workspace_markers`
- the current source-layout mode
- the current LIBERO layout mode and rotation

Then those source bounds map into the simulation using the current board
rotation and the manual target bounds in `TWIN_CONFIG`.

Cube target bounds:

- `x in [-0.3515, 0.1315]`
- `y in [-0.2815, 0.1615]`

Bin target bounds:

- `x in [-0.3050, 0.0850]`
- `y in [-0.2350, 0.1150]`

These values are configured directly under `libero.cube_layout_bounds_m` and
`libero.bin_layout_bounds_m` in `TWIN_CONFIG`.

## 5. Bin marker IDs and placement

Default IDs:

- red bin marker: `10`
- green bin marker: `11`
- blue bin marker: `12`

Default bin outer size:

- width: `150 mm`
- depth: `150 mm`
- height: `50 mm`

Current code assumption:

- the marker is placed inside the bin and visible from the camera
- the marker lies on a plane parallel to the table plane
- the marker center equals the bin center

With your current setup, keep these at zero:

- `marker_center_offset_x_m`
- `marker_center_offset_y_m`

for the corresponding bin in `TWIN_CONFIG`.

## 6. Phone camera connection

The easiest connection is Android + IP Webcam.

Steps:

1. Put the phone and Ubuntu machine on the same Wi-Fi network.
2. Install `IP Webcam` on the phone.
3. Start the server in the app.
4. Read the stream URL shown by the app.
5. Put that URL directly into `TWIN_CONFIG` in:
   - `camera.stream_url`

Example:

```python
"camera": {
    "source_mode": "url",
    "stream_url": "http://192.168.0.46:8080/video",
}
```

For the current phone setup, the stream is used without software image rotation:

- `camera.rotate = 0`

If your phone app changes the stream orientation later, update only:

- `TWIN_CONFIG["camera"]["rotate"]`

Do not use `libero.board_to_libero_rotation_deg` to fix a sideways phone image.
That value rotates the metric board layout before injecting objects into LIBERO.
In the current landscape-phone setup it remains `270` because that is the
physical board-to-LIBERO frame relationship, not because the raw video needs
rotation.

If you want a local USB webcam instead, change:

```python
"camera": {
    "source_mode": "device",
    "device_index": 0,
}
```

## 7. CLI commands

Print the exact setup geometry from the current in-code settings:

```bash
PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  print-setup
```

Preview live detections without starting LIBERO:

```bash
PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  preview
```

`preview` is the primary validation path now.

It opens a real-time window and shows:

- workspace markers and the active board polygon
- bin centers from the in-bin ArUCo markers
- cube centers from the filtered top-surface mask only
- board-frame and mapped LIBERO-frame coordinates for each object

For your current physical setup:

- `cubes.top_surface_reference_edge = "top"`
- `cubes.bin_mask_camera_edge = "top"`

because the camera is opposite the robot and the camera-facing side of the scene is the top of the image.

Capture one layout snapshot JSON:

```bash
PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  snapshot \
  --preview false
```

This writes:

- `outputs/libero_tabletop_sync/layout_snapshot.json`

Use `preview` or `sync` when you want the live tracking window.

Calibrate the active insets from one frozen live frame:

```bash
PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  calibrate-insets \
  --step-mm 2.0
```

Controls inside the calibration window:

- `a/d`: decrease/increase `workspace_active_inset_x_m`
- `w/s`: increase/decrease `workspace_active_inset_y_m`
- `j/l`: decrease/increase `workspace_active_inset_x_m` by `5x` step
- `i/k`: increase/decrease `workspace_active_inset_y_m` by `5x` step
- `r`: reset to the original insets
- `p`: print the current values to paste into `TWIN_CONFIG`
- `o`: save the current calibration overlay image
- `q` or `Esc`: quit

Default saved calibration overlay:

- `outputs/libero_tabletop_sync/calibration_overlay.jpg`

Run continuous real-table to LIBERO syncing:

```bash
PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  sync \
  --hz 10
```

`sync` opens the live tracking window by default. Use `--preview false` only when you want headless syncing.

## 8. Policy runner switch

Fast seeded batch eval with one model load:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_kaggle_task2/checkpoints/010000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 2 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --observation-width 256 \
  --observation-height 256 \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --episode-length 220 \
  --max-steps 220 \
  --device cuda \
  --outdir /workspace/outputs/eval_kaggle_task2/010000 \
  --run-name broad_seed_eval \
  --print-every 25 \
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source seed \
  --collector-layout-curriculum-mode none \
  --collector-layout-red-bin-x -0.20 \
  --collector-layout-red-bin-y -0.04 \
  --collector-layout-green-bin-x 0.00 \
  --collector-layout-green-bin-y -0.04 \
  --collector-layout-grid-x 14 \
  --collector-layout-grid-y 10 \
  --collector-layout-jitter 0.004 \
  --collector-layout-phase-stride 1 \
  --collector-layout-cube-stride 19 \
  --collector-layout-phase-tries 96 \
  --seed-list "0,20,45,73"
```

Fast real-table batch eval with one model load:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_kaggle_task2/checkpoints/010000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 2 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --observation-width 256 \
  --observation-height 256 \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --episode-length 220 \
  --max-steps 220 \
  --device cuda \
  --outdir /workspace/outputs/eval_kaggle_task2_real/010000 \
  --run-name real_layout_eval \
  --print-every 25 \
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 5 \
  --episode-trigger enter
```

Persistent real-table session with one model load until you stop it:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_kaggle_task2/checkpoints/010000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 2 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --observation-width 256 \
  --observation-height 256 \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --episode-length 220 \
  --max-steps 220 \
  --device cuda \
  --outdir /workspace/outputs/eval_kaggle_task2_real/010000 \
  --run-name real_layout_session \
  --print-every 25 \
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 0 \
  --episode-trigger enter
```

Each SmolVLA evaluator episode writes its own simulation MP4 at:

- `episode_XXX_seed_YYY/rollout.mp4`

Persistent Gazebo batch eval with one model load and one Gazebo launch:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path <MODEL_OR_PATH> \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --ros-domain-id 11 \
  --gazebo-gui false \
  --gazebo-headless true \
  --collector-layout-source real \
  --episode-count 5 \
  --episode-trigger enter \
  --keep-launched-gazebo \
  --no-restart-gazebo
```

Persistent Gazebo session until interrupted:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

PYTHONPATH=lerobot/src python3 lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path <MODEL_OR_PATH> \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --ros-domain-id 11 \
  --gazebo-gui false \
  --gazebo-headless true \
  --collector-layout-source real \
  --episode-count 0 \
  --episode-trigger enter \
  --keep-launched-gazebo \
  --no-restart-gazebo
```

For seeded Gazebo batch runs, switch only:

```bash
  --collector-layout-source seed \
  --seed-list "0,20,45,73"
```

The SmolVLA evaluator is the fast path. The Gazebo evaluator is the persistent
bridge/replay path.

## 9. What to edit when your hardware changes

If the workspace markers change size:

- edit `aruco.workspace_marker_length_m`

If the bin markers change size:

- edit `aruco.bin_marker_length_m`

If the marker center spacing changes:

- edit the explicit marker-center coordinates in `aruco.workspace_markers`

Example:
- marker `0` = `near_left`
- marker `1` = `near_right`
- marker `2` = `far_right`
- marker `3` = `far_left`

If the physical marker frame should map to a smaller source region:

- edit `aruco.workspace_active_inset_x_m`
- edit `aruco.workspace_active_inset_y_m`

The intended use is:

- keep marker spacing equal to the real measured marker-center spacing
- use `workspace_active_inset_x_m` / `workspace_active_inset_y_m` only if the usable object region is smaller than the full marker rectangle

If the phone URL changes:

- edit `camera.stream_url`

If the bins change size:

- edit `bins.default_outer_width_m`
- edit `bins.default_outer_depth_m`
- edit `bins.default_outer_height_m`

If the marker IDs change:

- edit `aruco.workspace_marker_ids`
- edit `bins.definitions.*.marker_id`

If the bin marker is not centered inside the bin:

- edit `bins.definitions.*.marker_center_offset_x_m`
- edit `bins.definitions.*.marker_center_offset_y_m`

If the top-surface tracker needs adjustment:

- edit `cubes.bin_mask_camera_padding_px`
- edit `cubes.bin_mask_camera_edge`
- edit `cubes.top_surface_reference_edge`
- edit `cubes.top_surface_height_fraction`
- edit `cubes.top_surface_min_fraction`
- edit `cubes.top_surface_open_kernel_px`

If the LIBERO target layout should change:

- edit `libero.cube_layout_bounds_m`
- edit `libero.bin_layout_bounds_m`

## 10. Practical checks before running the policy

Do not proceed until these are true in `preview` mode:

- at least `3` workspace markers are visible every frame
- both bin markers are detected every frame
- both bins stay correctly located when you move them
- cube centers are detected cleanly after bin masking
- the reported positions stop jumping when the table is still

## 11. Current root cause for placement mismatch

The retained mismatch came from three separate errors:

1. the real marker-center spacing had changed, but the twin was still using an older hardcoded marker frame
2. the `270` degree board-to-LIBERO rotation rotated normalized coordinates without swapping the target X/Y spans
3. the bin marker center was being treated as the bin center even when the marker was slightly off-center inside the tray

The cube detector also now uses a board-frame top-surface bounding-box center
instead of a raw polygon centroid, which reduces visible-face bias from the
third-person camera.

The historical collector bounds that define the retained LIBERO centers are:

- bins centered at `[-0.11, -0.03]`
- cubes centered at `[-0.11, -0.06]`

Those values come from:

- `outputs/libero_collection_artifacts/dataset_task0_20260401_092649/run_config.json`

## References

- OpenCV ArUco detection: https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html
- OpenCV VideoCapture URL streams: https://docs.opencv.org/4.x/javadoc/org/opencv/videoio/VideoCapture.html
- IP Webcam app: https://play.google.com/store/apps/details?id=com.pas.webcam
