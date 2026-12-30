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
int32 radar_points                 # points in the camera-referenced radar features
float32 processing_ms
