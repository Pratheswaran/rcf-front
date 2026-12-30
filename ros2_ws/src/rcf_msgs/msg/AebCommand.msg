# AEB demo command (topic /aeb/command), one per /perception/tracks message.
# Demonstration consumer of the perception output, NOT a production AEB (thresholds are demo values).

uint8 OFF = 0                      # ego below the minimum speed: no activation
uint8 STANDBY = 1
uint8 FCW = 2                      # forward-collision warning
uint8 PARTIAL_BRAKE = 3
uint8 FULL_BRAKE = 4

std_msgs/Header header             # stamp = tracks stamp, frame_id = base_link
uint8 state
bool degraded                      # from the safety monitor: new escalations capped at FCW
uint32 target_track_id             # critical in-path target (oncoming objects ignored), 0 = none
float32 time_to_collision          # s along the ego path, +inf if none
float32 required_deceleration      # m/s^2 to avoid the target if it keeps its speed
float32 requested_deceleration     # m/s^2 commanded (0, partial or full)
float32 ego_speed                  # m/s, ego twist used
float32 ego_yaw_rate               # rad/s, ego twist used (path curvature)
