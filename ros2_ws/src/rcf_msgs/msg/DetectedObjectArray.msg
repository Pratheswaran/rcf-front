# All detections of one camera frame (topic /perception/objects).
uint8 MODEL_FUSION = 0               # camera + radar fusion engine
uint8 MODEL_RADAR = 1                # radar-only fallback (camera lost, ADR-0011 / ADR-0025)
uint8 MODEL_CAMERA = 2               # camera-only fallback (radar lost)
uint8 MODEL_NONE = 3                 # both sensors lost: no detections (function unavailable)
std_msgs/Header header               # stamp = camera image time, frame_id = base_link
uint8 model                          # perception path that produced this frame (MODEL_*)
DetectedObject[] objects
