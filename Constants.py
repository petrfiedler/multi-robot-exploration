#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import numpy as np

"""
Centralized constants for the Hexapod Project.
"""

class RobotConst:
    ROBOT_SIZE = 0.5 # [m]

class ExplorerConst:
    # Map configuration
    GRIDMAP_RESOLUTION = 0.1
    GRIDMAP_WIDTH = 20
    GRIDMAP_HEIGHT = 20
    GRIDMAP_ORIGIN_X = -1.0
    GRIDMAP_ORIGIN_Y = -1.0
    GRIDMAP_DEFAULT_VALUE = 0.5
    
    # Timings [seconds]
    REPLANNING_INTERVAL = 2
    MAPPING_INTERVAL = 0.5
    TRAJECTORY_FOLLOWING_INTERVAL = 0.1
    BROADCAST_MAP_INTERVAL = 1
    BROADCAST_POSE_INTERVAL = 0.5
    PLANNING_WAIT_FOR_MAP_INTERVAL = 0.1
    WAIT_FOR_NEW_PATH_INTERVAL = 0.1

    # Trajectory following
    WAYPOINT_SWITCH_DIST = 0.2
    GOAL_ROTATION_SPEED = 50

class HexapodExplorerConst:
    # Grid conversions
    GRID_UNKNOWN = 0.5
    GRID_PADDING = 1.0
    
    # Bayesian Update
    BAYESIAN_FREE = 0.0
    BAYESIAN_OCCUPIED = 1.0
    SENSOR_MODEL_OCCUPIED = 0.95
    SENSOR_MODEL_FREE = 0.95
    SENSOR_MODEL_OCCUPIED_FREE = 0.0
    SENSOR_MODEL_FREE_OCCUPIED = 0.0
    FREE_THRESHOLD = 0.2
    OCCUPIED_THRESHOLD = 0.8
    
    # Fusion
    FUSION_CLIP_MIN = 1e-9
    FUSION_CLIP_MAX = 1.0 - 1e-9
    
    # Frontier detection
    SENSOR_RANGE = 5

class ControllerConst:
    DELTA_DISTANCE = 0.12
    TURNING_SPEED = 50
    AVOID_SPEED = 100
    ANGLE_PID_EPSILON = 1e-6
    TURN_IN_PLACE_THRESHOLD = np.pi / 6

class CommunicationConst:
    MAX_UDP_PACKET_SIZE = 65535
    DEFAULT_PORT = 5005
    BROADCAST_IP = '<broadcast>'

class SimulatorConst:
    DEFAULT_HOST = 'localhost'
    DEFAULT_PORT = 9999
    RECV_BUFFER_SIZE = 1024
    HEADER_SIZE = 4
    SIMULATION_STEP = 1
    
    # VREP connection
    VREP_IP = "127.0.0.1"
    VREP_PORT = 19997
    VREP_TIMEOUT_MS = 10000
    VREP_COMM_CYCLE_MS = 5
