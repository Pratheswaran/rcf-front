# One tracked object (tracker output). Fields required by REQ_SYS_013: track ID, class, position, velocity,
# covariance, existence probability and time-to-collision. Frame: base_link at the header time.

uint8 CAR = 0
uint8 TRUCK_BUS = 1
uint8 PEDESTRIAN = 2
uint8 CYCLIST = 3

uint32 track_id
uint8 classification
float32 existence_probability        # 0..1
bool confirmed                       # passed the M-of-N confirmation

geometry_msgs/Point position         # m
float32 yaw                          # rad
geometry_msgs/Vector3 size           # length, width, height, m
geometry_msgs/Vector3 velocity       # vx, vy over ground in base_link, m/s
float32 yaw_rate                     # rad/s (0 for constant-velocity tracks)

float32[4] position_covariance       # 2x2 row-major, m^2
float32[4] velocity_covariance       # 2x2 row-major, (m/s)^2

float32 time_to_collision            # s; +inf if the object is not closing in on the ego path
uint32 age                           # number of updates since birth
