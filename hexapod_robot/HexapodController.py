#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

#import messages
from messages import *
import Constants

DELTA_DISTANCE = Constants.ControllerConst.DELTA_DISTANCE
C_TURNING_SPEED = Constants.ControllerConst.TURNING_SPEED
C_AVOID_SPEED = Constants.ControllerConst.AVOID_SPEED

class HexapodController:
    def __init__(self):
        pass


    def goto(self, goal, odometry, collision):
        """Method to steer the robot towards the goal position given its current 
           odometry and collision status
        Args:
            goal: Pose of the robot goal
            odometry: Perceived odometry of the robot
            collision: bool of the robot collision status
        Returns:
            cmd: Twist steering command
        """

        # zero velocity steering command
        cmd_msg = Twist()

        # any of the input data are invalid
        if goal is None or odometry is None or collision is None:
            return cmd_msg

        # the robot currently collides with any obstacle
        if collision:
            return None
        
        dx = goal.position.x - odometry.pose.position.x
        dy = goal.position.y - odometry.pose.position.y
        distance_to_goal = np.sqrt(dx**2 + dy**2)
        
        # the robot has reached the given goal
        if distance_to_goal < DELTA_DISTANCE:
            return None
        
        robot_orientation_quaternion = odometry.pose.orientation
        robot_orientation_euler = robot_orientation_quaternion.to_Euler()
        robot_yaw = robot_orientation_euler[0]

        angle_to_goal = np.arctan2(dy, dx)
        angle_diff = angle_to_goal - robot_yaw # [0, 2*pi]
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi # [-pi, pi]

        # Otherwise, the function returns the steering command
        cmd_msg.linear.x = distance_to_goal * C_AVOID_SPEED
        cmd_msg.angular.z = C_TURNING_SPEED * angle_diff
        
        # If the robot is not aligned with the goal, turn in place
        if abs(angle_diff) > Constants.ControllerConst.TURN_IN_PLACE_THRESHOLD:
            cmd_msg.linear.x = 0

        return cmd_msg


    def goto_reactive(self, goal, odometry, collision, laser_scan):
        """Method to steer the robot towards the goal position while avoiding 
           contact with the obstacles given its current odometry, collision 
           status and laser scan data
        Args:
            goal: Pose of the robot goal
            odometry: Perceived odometry of the robot
            collision: bool of the robot collision status
            laser_scan: LaserScan data perceived by the robot
        Returns:
            cmd: Twist steering command
        """
        #zero velocity steering command
        cmd_msg = Twist()

        # 1. any of the input data are invalid
        if goal is None or odometry is None or collision is None or laser_scan is None:
            return cmd_msg
        
        # 2. the robot currently collides with any obstacle
        if collision:
            return None
        
        # 3. the robot has reached the given goal
        dx = goal.position.x - odometry.pose.position.x
        dy = goal.position.y - odometry.pose.position.y
        distance_to_goal = np.sqrt(dx**2 + dy**2)
        if distance_to_goal < DELTA_DISTANCE:
            return None
        
        # 4. Otherwise, the function returns the steering command
        cmd_msg.linear.x = distance_to_goal
        
        robot_orientation_quaternion = odometry.pose.orientation
        robot_orientation_euler = robot_orientation_quaternion.to_Euler()
        robot_yaw = robot_orientation_euler[0]

        angle_to_goal = np.arctan2(dy, dx)
        angle_diff = angle_to_goal - robot_yaw # [0, 2*pi]
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi # [-pi, pi]
        angular_speed_navigation_component = C_TURNING_SPEED * angle_diff

        n_distances = len(laser_scan.distances)
        scan_left = min(laser_scan.distances[0:n_distances//2])
        scan_right = min(laser_scan.distances[n_distances//2:])

        # Add small epsilon to prevent division by zero
        epsilon = Constants.ControllerConst.ANGLE_PID_EPSILON
        scan_left = max(scan_left, epsilon)
        scan_right = max(scan_right, epsilon)

        repulsive_force = 1 / scan_left - 1 / scan_right
        angular_speed_avoidance_component = C_TURNING_SPEED * repulsive_force

        cmd_msg.angular.z = angular_speed_navigation_component + angular_speed_avoidance_component

        return cmd_msg
