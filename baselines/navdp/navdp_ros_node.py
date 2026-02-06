#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
import time
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from tf.transformations import quaternion_matrix
from geometry_msgs.msg import Twist, PoseStamped, Point
from visualization_msgs.msg import Marker
from message_filters import Subscriber, ApproximateTimeSynchronizer
import tf2_ros, tf2_geometry_msgs
from sensor_msgs.msg import CameraInfo
from policy_agent import NavDP_Agent
from sensor_msgs.msg import Image as RosImage
import sys
import os

# Add path for MPC controller import
navdp_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(navdp_dir, '..'))
from utils_tasks.tracking_utils import MPC_Controller

class NavDPRosNode:
    def __init__(self):
        rospy.init_node("navdp_ros_node", anonymous=False)

        # params (조정 가능)
        rgb_topic = rospy.get_param("~rgb_topic", "")
        depth_topic = rospy.get_param("~depth_topic", "")
        cam_info_topic = rospy.get_param("~camera_info_topic", "/realsense/camera/color/camera_info")
        goal_topic = rospy.get_param("~goal_topic", "/move_base_simple/goal")
        model_ckpt = rospy.get_param("~checkpoint", "")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.goal_tolerance = rospy.get_param("~goal_tolerance", 0.03)  # distance tolerance (meters)
        stop_threshold = rospy.get_param("~stop_threshold", 0.05)  # lower threshold for trajectory quality
        self.desired_speed = rospy.get_param("~desired_speed", 0.6)  # desired navigation speed
        
        # goal reaching state
        self.goal_reached = False
        self.mpc = None  # MPC controller will be initialized when trajectory is available

        cam_info = rospy.wait_for_message(cam_info_topic, CameraInfo)
        K = np.array(cam_info.K, dtype=np.float32).reshape(3, 3)
        intrinsic = K
        self.agent = NavDP_Agent(intrinsic,
                                 image_size=224,
                                 memory_size=8,
                                 predict_size=24,
                                 temporal_depth=16,
                                 heads=8,
                                 token_dim=384,
                                 navi_model=model_ckpt,
                                 device='cuda:0')
        # 서버 코드와 동일하게 초기화 (batch=1, stop_threshold는 파라미터로)
        self.agent.reset(batch_size=1, threshold=stop_threshold)

        # ROS pub/sub
        self.bridge = CvBridge()
        self.pub_cmd = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.pub_pred_traj = rospy.Publisher("~predicted_trajectory", Marker, queue_size=1)
        self.pub_all_traj = rospy.Publisher("~all_candidate_trajectories", Marker, queue_size=1)
        self.pub_vis_img = rospy.Publisher("~predicted_image", RosImage, queue_size=1)
        
        # TF
        self.tf_buf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf_buf)

        # store latest 2D goal (PoseStamped)
        self.latest_goal = None
        rospy.Subscriber(goal_topic, PoseStamped, self.goal_cb, queue_size=1)

        # sync RGB + depth
        sub_rgb = Subscriber(rgb_topic, Image)
        sub_depth = Subscriber(depth_topic, Image)
        ats = ApproximateTimeSynchronizer([sub_rgb, sub_depth], queue_size=5, slop=0.1)
        ats.registerCallback(self.image_cb)

        rospy.loginfo("NavDP ROS node ready. Subscribed to %s and %s", rgb_topic, depth_topic)

    def goal_cb(self, msg: PoseStamped):
        self.latest_goal = msg
        self.goal_reached = False  # reset goal reached flag when new goal is set

    def image_cb(self, rgb_msg: Image, depth_msg: Image):
        if self.latest_goal is None:
            rospy.logdebug("no goal yet")
            return

        # Check if goal is already reached
        if self.goal_reached:
            rospy.logdebug("Goal already reached, skipping processing")
            return

        # convert images
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
        except CvBridgeError as e:
            rospy.logerr("CvBridge RGB error: %s", str(e))
            return
        # depth may be 32FC1 or 16UC1 — try common encodings
        try:
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")
        except CvBridgeError:
            try:
                depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                depth = depth.astype(np.float32)
            except Exception as e:
                rospy.logerr("CvBridge depth error: %s", str(e))
                return

        # transform goal into robot base_frame coordinates
        try:
            goal_in = self.latest_goal
            if goal_in.header.frame_id != self.base_frame:
                tf = self.tf_buf.lookup_transform(self.base_frame, goal_in.header.frame_id, rospy.Time(0), rospy.Duration(1.0))
                goal_trans = tf2_geometry_msgs.do_transform_pose(goal_in, tf)
            else:
                goal_trans = goal_in
            dx = goal_trans.pose.position.x
            dy = goal_trans.pose.position.y
        except Exception as e:
            rospy.logwarn("TF transform failed: %s", str(e))
            return
        
        goals = np.array([[float(dx), float(dy)]], dtype=np.float32)  
        goal_np = np.stack((np.array([dx]), np.array([dy]), np.zeros(1)), axis=1)  # shape (1,3)
        
        try:
            images = np.expand_dims(rgb.astype(np.uint8), axis=0)             # (1, H, W, 3)
            depth_np = depth.astype(np.float32)
            depths = np.expand_dims(depth_np[..., np.newaxis], axis=0)       # (1, H, W, 1)
               # (1,2)
            rospy.loginfo("calling agent: images=%s depths=%s goals=%s", images.shape, depths.shape, goal_np.shape)
        except Exception as e:
            rospy.logerr("input preprocess failed: %s", e)
            return
        
        # call agent (same signature as server: step_pointgoal(goal, image, depth))
        try:
            # Start timing diffusion trajectory generation
            diffusion_start_time = time.time()
            exec_traj, all_traj, all_vals, traj_mask = self.agent.step_pointgoal(goal_np, images, depths)
            diffusion_time = time.time() - diffusion_start_time
            rospy.loginfo("Diffusion trajectory generation time: %.3f ms", diffusion_time * 1000)
        except Exception as e:
            rospy.logerr("Agent inference failed: %s", str(e))
            return

        # log info about all values
        try:
            flat_vals = np.array(all_vals).reshape(-1)
            rospy.loginfo("NavDP values of trajectory: %s", np.array2string(flat_vals, precision=3, separator=", "))
        except Exception as e:
            rospy.logwarn("Failed to log all_vals: %s", e)

        if hasattr(exec_traj, "cpu"):
            exec_traj = exec_traj.cpu().numpy()
        if hasattr(all_traj, "cpu"):
            all_traj = all_traj.cpu().numpy()
        if hasattr(all_vals, "cpu"):
            all_vals = all_vals.cpu().numpy()

        # publish main execution trajectory marker
        # exec_traj shape: (batch, predict_size, 3) -> take first batch, first 2 dims (x, y)
        traj = np.array(exec_traj)  # ensure numpy
        rospy.loginfo("exec_traj raw shape: %s, type: %s", traj.shape, type(traj))
        
        if traj.ndim == 3:
            # (batch, T, 3) -> take first batch and x,y only
            pts = traj[0, :, 0:2]  # shape (T, 2)
            rospy.loginfo("Case 1 (3D): extracted pts shape: %s", pts.shape)
        elif traj.ndim == 2:
            # (T, 3) -> take x,y only
            pts = traj[:, 0:2]  # shape (T, 2)
            rospy.loginfo("Case 2 (2D): extracted pts shape: %s", pts.shape)
        else:
            # fallback to reshape
            pts = traj.reshape(-1, 2)
            rospy.loginfo("Case 3 (fallback): extracted pts shape: %s", pts.shape)
        
        rospy.loginfo("Final pts shape: %s, pts content sample: %s", pts.shape, pts[:3] if len(pts) > 0 else "empty")
        rospy.loginfo("all_values max: %.6f, min: %.6f, threshold: %.6f", 
                      flat_vals.max() if flat_vals.size > 0 else 0,
                      flat_vals.min() if flat_vals.size > 0 else 0,
                      self.agent.stop_threshold)
        
        marker = Marker()
        marker.header = rgb_msg.header
        marker.ns = "navdp_traj"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.03
        marker.color.r = 0.0 
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 1.0
        marker.pose.orientation.w = 1.0
        point_count = 0
        for p in pts:
            pt = Point()
            pt.x = float(p[0]); pt.y = float(p[1]); pt.z = 0.0
            marker.points.append(pt)
            point_count += 1
        
        rospy.loginfo("Published main trajectory: %d waypoints added to marker, frame_id=%s", point_count, marker.header.frame_id)
        if point_count == 0:
            rospy.logwarn("WARNING: No points added to trajectory marker!")
        self.pub_pred_traj.publish(marker)

        # --- publish all candidate trajectories as separate markers ---
        try:
            # all_traj shape: (batch, sample_num, predict_size, 3)
            arr = np.array(all_traj)
            if arr.ndim == 4:
                # (batch, sample_num, T, 3) -> take first batch and x,y only
                arr = arr[0, :, :, 0:2]  # shape (sample_num, T, 2)
            elif arr.ndim == 3:
                # (sample_num, T, 3) -> take x,y only
                arr = arr[:, :, 0:2]  # shape (sample_num, T, 2)
            else:
                rospy.logwarn("Unexpected all_traj shape: %s", arr.shape)
                arr = None
            
            if arr is not None:
                # normalization for coloring using all_vals
                vals = np.array(flat_vals) if 'flat_vals' in locals() else np.zeros(arr.shape[0])
                minv, maxv = float(np.min(vals)) if vals.size > 0 else 0.0, float(np.max(vals)) if vals.size > 0 else 0.0
                
                for i, traj_pts in enumerate(arr):  # iterate over sample_num trajectories
                    pts = np.array(traj_pts)  # shape (T, 2)
                    m = Marker()
                    m.header = rgb_msg.header
                    m.ns = "navdp_candidates"
                    m.id = i + 1  # keep 0 for exec_traj
                    m.type = Marker.LINE_STRIP
                    m.action = Marker.ADD
                    m.scale.x = 0.01
                    # color by value (heatmap red=high, green=low)
                    val = float(vals[i]) if i < vals.size else 0.0
                    if maxv > minv:
                        norm = (val - minv) / (maxv - minv)
                    else:
                        norm = 0.0
                    m.color.r = float(norm)
                    m.color.g = float(1.0 - norm)
                    m.color.b = 0.0
                    m.color.a = 1.0
                    m.pose.orientation.w = 1.0
                    for p in pts:
                        pt = Point(x=float(p[0]), y=float(p[1]), z=0.0)
                        m.points.append(pt)
                    self.pub_all_traj.publish(m)
                rospy.loginfo("Published %d candidate trajectories", arr.shape[0])
        except Exception as e:
            rospy.logwarn("Failed to publish candidate trajectories: %s", e)


        # MPC-based controller: use trajectory for optimal path tracking
        if pts.shape[0] > 0:
            # Convert trajectory from robot frame (camera frame) to world frame
            # For now, assume trajectory is in robot base_frame
            trajectory_world = pts.copy()  # Already in base_frame coordinates
            
            # Initialize or update MPC controller with the new trajectory
            try:
                mpc_init_start = time.time()
                self.mpc = MPC_Controller(
                    trajectory_world,
                    N=15,  # prediction horizon
                    desired_v=self.desired_speed,
                    v_max=self.desired_speed,
                    w_max=self.desired_speed,
                    ref_gap=3
                )
                mpc_init_time = time.time() - mpc_init_start
                rospy.loginfo("MPC Controller initialization time: %.3f ms", mpc_init_time * 1000)
                rospy.loginfo("MPC Controller initialized with trajectory of length %d", len(trajectory_world))
            except Exception as e:
                rospy.logerr("Failed to initialize MPC controller: %s", str(e))
                self.mpc = None
                return
            
            # Get current robot state (position and orientation in base_frame)
            # For base_frame, robot is at origin: [0, 0, 0]
            current_position = np.array([0.0, 0.0, 0.0])  # [x, y, theta] in robot frame
            
            # Solve MPC to get optimal control inputs
            try:
                mpc_solve_start = time.time()
                opt_u_controls, opt_x_states = self.mpc.solve(current_position)
                mpc_solve_time = time.time() - mpc_solve_start
                rospy.loginfo("MPC solving time: %.3f ms", mpc_solve_time * 1000)
                # opt_u_controls shape: (N, 2) where columns are [v, w]
                # Take the first control input
                v_optimal = float(opt_u_controls[0, 0])
                w_optimal = float(opt_u_controls[0, 1])
                
                rospy.loginfo("MPC solution: v=%.3f m/s, w=%.3f rad/s, Total MPC time: %.3f ms", 
                             v_optimal, w_optimal, (mpc_init_time + mpc_solve_time) * 1000)
                
                # Check if goal is reached based on trajectory
                distance_to_goal = np.linalg.norm(pts[-1, :])  # distance to last waypoint
                if distance_to_goal < self.goal_tolerance:
                    rospy.loginfo("Goal reached! Distance to goal: %.3f m", distance_to_goal)
                    self.goal_reached = True
                    # publish zero velocity command to stop
                    cmd = Twist()
                    self.pub_cmd.publish(cmd)
                    return
                
                # Publish control command
                cmd = Twist()
                cmd.linear.x = v_optimal
                cmd.angular.z = w_optimal
                self.pub_cmd.publish(cmd)
                
            except Exception as e:
                rospy.logwarn("MPC solving failed: %s, falling back to zero velocity", str(e))
                cmd = Twist()
                self.pub_cmd.publish(cmd)

if __name__ == "__main__":
    node = NavDPRosNode()
    rospy.spin()