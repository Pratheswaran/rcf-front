# Radar health from vehicle dynamics (v1.1): CAN-vs-radar ego-speed consistency (REQ_SYS_008) and online radar
# yaw-misalignment estimate (REQ_SYS_007). Published by radar_health_node, one message per radar scan, stamped with
# the scan time.
uint8 OK = 0
uint8 PENDING = 1
uint8 INCONSISTENT = 2

std_msgs/Header header
bool radar_fit_valid            # RANSAC found enough stationary returns
float64 v_radar                 # m/s: ego-origin forward speed from radar Doppler (NaN if no valid fit)
float64 v_can                   # m/s: rear-wheel speed at the scan time (calibrated radius, message delay removed)
float64 yaw_rate                # rad/s: IMU yaw rate at the scan time
uint16 points
uint16 ransac_inliers
uint8 consistency               # OK / PENDING / INCONSISTENT: |v_can - v_radar| > 0.5 m/s for > 1 s
float64 scan_misalignment_deg   # this scan: angle(expected sensor velocity) - angle(measured); NaN if not computed
bool scan_used                  # this scan passed the misalignment estimator's speed / yaw-rate / angle gates
float64 misalignment_deg        # running weighted-median estimate; NaN until the first used scan
uint32 misalignment_scans
