# Sensor health and perception mode (topic /safety/health): one message per camera frame (source FRAME), and
# one per watchdog period while no camera frame arrives (source WATCHDOG). Published by rcf_safety_monitor.

uint8 NOMINAL = 0
uint8 DEGRADED = 1                 # partial degradation: fused model, degraded flag
uint8 FALLBACK_RADAR = 2           # camera lost
uint8 FALLBACK_CAMERA = 3          # radar lost
uint8 UNAVAILABLE = 4              # both lost

uint8 REASON_CAM_FEATURELESS = 1
uint8 REASON_CAM_DARK = 2
uint8 REASON_CAM_SATURATED = 4
uint8 REASON_CAM_BLUR = 8
uint8 REASON_CAM_BLOCKED = 16        # temporal check: lens area stopped changing while moving (ADR-0023)
uint8 REASON_EGO_INCONSISTENT = 32   # radar_health_node: CAN and radar ego speed disagree (REQ_SYS_008)

uint8 SOURCE_FRAME = 0
uint8 SOURCE_WATCHDOG = 1

std_msgs/Header header             # stamp = camera frame stamp (FRAME) or node time (WATCHDOG)
uint8 source
uint8 mode                         # active mode after debouncing (enter after N lost frames, recover after M healthy)
uint8 frame_mode                   # what this frame alone asks for
bool camera_lost
bool radar_lost
uint8 reasons                      # bitmask of REASON_* (camera, partial degradation)
float64 cam_std                    # grey-level contrast of 4x4 block means
float64 cam_mean
float64 cam_dark_frac
float64 cam_saturated_frac
float64 cam_featureless_frac
float64 cam_sharpness              # Laplacian variance on the block grid
int32 radar_points                 # points in the camera-referenced radar features (-1 in watchdog messages)
bool camera_stream_lost            # camera watchdog: no frame for camera_timeout_s (fallback entered at once)
bool radar_stream_lost             # radar watchdog: no raw scan for radar_timeout_s (fallback entered at once)
bool camera_frozen                 # image did not change against the previous frame (counts as camera lost)
float64 cam_change                 # mean |change| of block grey vs previous frame [grey levels]; inf if none
float64 cam_stuck_share            # share of tiles unchanged over cam_stuck_lag_s; NaN if not judged (standstill)
float64 ego_speed                  # m/s from /ego/twist used by the blockage check (NaN in watchdog messages)
bool ego_motion_lost               # REQ_SYS_016: no /ego/twist for ego_timeout_s -> UNAVAILABLE
bool over_speed                    # REQ_SYS_016: ego speed above the ODD limit (70 km/h) -> UNAVAILABLE
bool ego_inconsistent              # REQ_SYS_008: latest /ego/radar_health is INCONSISTENT -> reason, DEGRADED
float32 processing_ms
