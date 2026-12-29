# One object detected by the fusion model in a single frame (fusion_trt output, no tracking yet).
# Frame: base_link at the header time of the DetectedObjectArray (= camera image time).

uint8 CAR = 0
uint8 TRUCK_BUS = 1
uint8 PEDESTRIAN = 2
uint8 CYCLIST = 3
uint8 classification

float32 score                        # detector score 0..1 (heatmap peak, not calibrated)

geometry_msgs/Point position         # box centre, m
float32 yaw                          # heading about z, rad
geometry_msgs/Vector3 size           # length (x), width (y), height (z), m
geometry_msgs/Vector3 velocity       # vx, vy over ground in base_link, m/s (z unused)

# 2x2 row-major covariances of (x, y) and (vx, vy). Isotropic, from the split-conformal 90 % radius of the
# object's class and range bin (Week 7): sigma = r90 / sqrt(2 ln 10) = r90 / 2.146.
float32[4] position_covariance       # m^2
float32[4] velocity_covariance       # (m/s)^2
