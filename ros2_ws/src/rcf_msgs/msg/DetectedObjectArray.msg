# All detections of one camera frame (topic /perception/objects).
std_msgs/Header header               # stamp = camera image time, frame_id = base_link
DetectedObject[] objects
