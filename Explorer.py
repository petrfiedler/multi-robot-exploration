#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import time
import threading as thread
import numpy as np
import matplotlib.pyplot as plt
 
sys.path.append('../')
sys.path.append('hexapod_robot')
sys.path.append('hexapod_explorer')
sys.path.append('lkh')
 
import HexapodRobot 
import HexapodExplorer
import Communication
import SimulatorWrapper
import Constants
from messages import *
 
class Explorer:
    """ Class to represent an exploration agent
    """
    def __init__(self, robotID = 0, remote=False):
 
 
        """ VARIABLES
        """
        # Occupancy grid map of the robot
        self.gridmap = OccupancyGrid()
        self.gridmap.resolution = Constants.ExplorerConst.GRIDMAP_RESOLUTION
        self.gridmap.width = Constants.ExplorerConst.GRIDMAP_WIDTH
        self.gridmap.height = Constants.ExplorerConst.GRIDMAP_HEIGHT
        self.gridmap.origin = Pose(
            Vector3(Constants.ExplorerConst.GRIDMAP_ORIGIN_X, Constants.ExplorerConst.GRIDMAP_ORIGIN_Y, 0.0), 
            Quaternion(0, 0, 0, 1)
            )
        self.gridmap.data = Constants.ExplorerConst.GRIDMAP_DEFAULT_VALUE * np.ones((self.gridmap.height * self.gridmap.width))
 
        # Current frontiers
        self.frontiers = None
 
        # Current path
        self.path = None
        
        # Current TSP tour
        self.tsp_path = None

        # Current goal
        self.active_goal = None

        # Grown map for visualization
        self.gridmap_grown = None
 
        # Stopping condition
        self.stop = False

        # Multi-robot variables
        self.other_robots_poses = {}

        # Instantiate the robot
        self.robot = HexapodRobot.HexapodRobot(robotID, remote=remote)

        # Instantiate the explorer
        self.explor = HexapodExplorer.HexapodExplorer()

        # Communication
        self.comm = Communication.Communication(robotID, self.merge_map_callback, self.update_pose_callback)
        
    def start(self):
        """ method to connect to the simulated robot and start the navigation, localization, mapping and planning
        """
        # Turn on the robot 
        self.robot.turn_on()
 
        # Start navigation thread
        self.robot.start_navigation()
 
        # Start the mapping thread
        try:
            mapping_thread = thread.Thread(target=self.mapping)
            mapping_thread.start() 
        except:
            print("Error: unable to start mapping thread")
            sys.exit(1)
 
        # Start planning thread
        try:
            planning_thread = thread.Thread(target=self.planning)
            planning_thread.start() 
        except:
            print("Error: unable to start planning thread")
            sys.exit(1)
 
        # Start trajectory following
        try:
            traj_follow_thread = thread.Thread(target=self.trajectory_following)
            traj_follow_thread.start() 
        except:
            print("Error: unable to start planning thread")
            sys.exit(1)

        # Start broadcast threads
        try:
            broadcast_map_thread = thread.Thread(target=self.broadcast_map)
            broadcast_map_thread.daemon = True
            broadcast_map_thread.start()
            
            broadcast_pose_thread = thread.Thread(target=self.broadcast_pose)
            broadcast_pose_thread.daemon = True
            broadcast_pose_thread.start()
        except:
            print("Error: unable to start broadcast threads")

 
    def __del__(self):
        # Turn off the robot
        self.robot.stop_navigation()
        self.robot.turn_off()
 
    def mapping(self):
        """ Mapping thread for fusing the laser scans into the grid map
        """
        while not self.stop:
            # Fuse the laser scan   
            laser_scan = self.robot.laser_scan_
            odometry = self.robot.odometry_
            
            if laser_scan is not None and odometry is not None:
                self.gridmap = self.explor.fuse_laser_scan(self.gridmap, laser_scan, odometry)

            time.sleep(Constants.ExplorerConst.MAPPING_INTERVAL)
 
    def planning(self):
        """ Planning thread that takes the constructed gridmap, find frontiers, and select the next goal with the navigation path  
        """
        REPLANNING_TIME = Constants.ExplorerConst.REPLANNING_INTERVAL

        while not self.stop:
            # Wait for map and odometry
            if self.gridmap.data is None or self.robot.odometry_ is None:
                time.sleep(Constants.ExplorerConst.PLANNING_WAIT_FOR_MAP_INTERVAL)
                continue

            # Obstacle growing
            self.gridmap_grown = self.explor.grow_obstacles(self.gridmap, Constants.RobotConst.ROBOT_SIZE)

            # Add other robots to grown map
            if self.other_robots_poses and self.gridmap_grown.data is not None:
                # Radius in cells
                r_cells = int(np.ceil(Constants.RobotConst.ROBOT_SIZE / self.gridmap_grown.resolution))
                
                for rid, pose in self.other_robots_poses.items():
                    # Grid coordinates
                    cx = self.explor.real_to_grid(pose.position.x, self.gridmap_grown, 'x')
                    cy = self.explor.real_to_grid(pose.position.y, self.gridmap_grown, 'y')
                    
                    # Create circle mask
                    y, x = np.ogrid[-r_cells:r_cells+1, -r_cells:r_cells+1]
                    mask = x**2 + y**2 <= r_cells**2
                    
                    # Bounds
                    y_min = max(0, cy - r_cells)
                    y_max = min(self.gridmap_grown.height, cy + r_cells + 1)
                    x_min = max(0, cx - r_cells)
                    x_max = min(self.gridmap_grown.width, cx + r_cells + 1)
                    
                    # Mask bounds
                    my_min = y_min - cy + r_cells
                    my_max = y_max - cy + r_cells
                    mx_min = x_min - cx + r_cells
                    mx_max = x_max - cx + r_cells
                    
                    if y_max > y_min and x_max > x_min:
                        self.gridmap_grown.data[y_min:y_max, x_min:x_max][mask[my_min:my_max, mx_min:mx_max]] = 1.0

            # Frontier calculation
            self.frontiers = self.explor.find_inf_frontiers(self.gridmap_grown)

            # MinPos Filtering (a2)
            tsp_frontiers = self.filter_frontiers_minpos(self.frontiers)

            # Path planning and goal selection
            odometry = self.robot.odometry_
            
            if tsp_frontiers:
                # TSP Planning (p3)
                start_pose = Pose()
                start_pose.position = odometry.pose.position
                
                # Prepare goals for TSP: Robot + Frontiers
                goals = [start_pose] + tsp_frontiers
                
                try:
                    # Get TSP sequence
                    sequence = self.explor.solve_tsp(goals)
                    
                    # Construct TSP path for visualization
                    tsp_path = Path()
                    for idx in sequence:
                        tsp_path.poses.append(goals[idx])
                    self.tsp_path = tsp_path

                    # Find the next goal after the robot (index 0)
                    seq_list = list(sequence)
                    idx_0 = seq_list.index(0)
                    
                    # Iterate through the sequence to find a reachable frontier
                    self.path = None
                    self.active_goal = None
                    
                    for i in range(1, len(seq_list)):
                        next_seq_idx = (idx_0 + i) % len(seq_list)
                        next_goal_idx = seq_list[next_seq_idx]
                        
                        if next_goal_idx == 0:
                            continue
                            
                        # Frontiers list starts at index 1 of goals
                        candidate_goal = tsp_frontiers[next_goal_idx - 1]
                        
                        # Plan path to the selected goal
                        path, _ = self.explor.plan_path(self.gridmap_grown, start_pose, candidate_goal)
                        
                        if path is not None:
                            self.path = path
                            self.active_goal = candidate_goal
                            break
                    
                except Exception as e:
                    print(f"TSP Planning failed: {e}")
                    self.path = None
                    self.active_goal = None
            else:
                self.path = None
                self.active_goal = None
                self.tsp_path = None

            if self.active_goal is not None:
                time.sleep(REPLANNING_TIME)

    def broadcast_map(self):
        while not self.stop:
            if self.gridmap.data is not None:
                self.comm.send_map(self.gridmap)
            time.sleep(Constants.ExplorerConst.BROADCAST_MAP_INTERVAL)

    def merge_map_callback(self, sender_id, received_map):
        if self.gridmap.data is not None:
            self.gridmap = self.explor.fuse_map(self.gridmap, received_map)

    def broadcast_pose(self):
        while not self.stop:
            if self.robot.odometry_ is not None:
                self.comm.send_pose(self.robot.odometry_.pose)
            time.sleep(Constants.ExplorerConst.BROADCAST_POSE_INTERVAL)

    def update_pose_callback(self, sender_id, pose):
        self.other_robots_poses[sender_id] = pose

    def filter_frontiers_minpos(self, frontiers):
        """
        Filter frontiers based on the MinPos strategy.
        A frontier is kept only if this robot is closer to it than any other robot.
        """
        if not frontiers or not self.other_robots_poses:
            return frontiers

        my_pose = self.robot.odometry_.pose
        my_frontiers = []

        for f in frontiers:
            # Calculate my distance to the frontier
            my_dist = f.dist(my_pose)
            
            # Calculate minimum distance from other robots to the frontier
            min_other_dist = float('inf')
            for other_pose in self.other_robots_poses.values():
                d = f.dist(other_pose)
                if d < min_other_dist:
                    min_other_dist = d
            
            # MinPos condition: I am closer (or equal)
            if my_dist <= min_other_dist:
                my_frontiers.append(f)
        
        # All frontiers filtered out, return original list to do something
        if not my_frontiers and frontiers:
            return frontiers
            
        return my_frontiers
 
    def trajectory_following(self):
        """trajectory following thread that assigns new goals to the robot navigation thread
        """ 
        current_path_id = -1
        path_index = 1

        while not self.stop:
            # Wait for a valid path
            if self.path is None:
                time.sleep(Constants.ExplorerConst.WAIT_FOR_NEW_PATH_INTERVAL)
                continue

            # Check if the path has been updated by the planning thread
            if id(self.path) != current_path_id:
                current_path_id = id(self.path)
                path_index = 1 # Reset to the first waypoint (0 is start) 
                self.robot.goto(None) # Cancel current goal from potential old path 
                
            # If we have points left to visit
            if path_index < len(self.path.poses):
                
                # Robot is not following any goal, assign the next waypoint
                if self.robot.navigation_goal is None:
                    waypoint = self.path.poses[path_index]
                    distance_to_waypoint = np.sqrt(
                        (waypoint.position.x - self.robot.odometry_.pose.position.x) ** 2 +
                        (waypoint.position.y - self.robot.odometry_.pose.position.y) ** 2
                    )
                    if distance_to_waypoint < Constants.ControllerConst.DELTA_DISTANCE:
                        # If at the goal, rotate to scan until new path is found
                        if path_index == len(self.path.poses) - 1:
                            self.robot.manual_control = True
                            self.robot.move(None)
                            cmd = Twist()
                            cmd.angular.z = Constants.ExplorerConst.GOAL_ROTATION_SPEED
                            self.robot.move(cmd)
                            
                            while id(self.path) == current_path_id and not self.stop:
                                time.sleep(Constants.ExplorerConst.WAIT_FOR_NEW_PATH_INTERVAL)
                                
                            self.robot.move(None)
                            self.robot.manual_control = False
                            continue
                    else:
                        self.robot.goto(self.path.poses[path_index])
                    path_index += 1
                
                # Robot is moving, check if we should switch to next waypoint early
                else:
                    odom = self.robot.odometry_
                    if odom:
                        dx = self.robot.navigation_goal.position.x - odom.pose.position.x
                        dy = self.robot.navigation_goal.position.y - odom.pose.position.y
                        dist = np.sqrt(dx**2 + dy**2)
                        
                        if dist < Constants.ExplorerConst.WAYPOINT_SWITCH_DIST:
                            self.robot.goto(self.path.poses[path_index])
                            path_index += 1
            
            time.sleep(Constants.ExplorerConst.TRAJECTORY_FOLLOWING_INTERVAL)
 
 
if __name__ == "__main__":
    # Argument parsing
    my_id = 0
    mode = 'standalone'
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == 'wrapper':
            mode = 'wrapper'
        if sys.argv[1] == 'robot':
            mode = 'robot'
            if len(sys.argv) > 2:
                my_id = int(sys.argv[2])

    if mode == 'wrapper':
        # Start the simulator wrapper server
        s = SimulatorWrapper.SimulatorWrapper()
        s.start()
        sys.exit(0)

    remote = False
    if mode == 'robot':
        remote = True

    # Instantiate the robot explorer
    ex0 = Explorer(my_id, remote=remote)
    # Start the exploration
    ex0.start()
 
    # Visualization loop
    try:
        fig, ax = plt.subplots()
        plt.ion()
        while True:
            plt.cla()

            # Plot the grid map
            if ex0.gridmap.data is not None:
                ex0.gridmap.plot(ax)
            
            # Visualize grown obstacles
            if ex0.gridmap_grown is not None and ex0.gridmap_grown.data is not None:
                grown_data = ex0.gridmap_grown.data.reshape(ex0.gridmap_grown.height, ex0.gridmap_grown.width)
                overlay = np.zeros((ex0.gridmap_grown.height, ex0.gridmap_grown.width, 4))
                mask_grown = (grown_data == 1)
                overlay[mask_grown] = [1, 0, 0, 0.2]
                
                extent = (ex0.gridmap.origin.position.x, 
                        ex0.gridmap.origin.position.x + ex0.gridmap.resolution*ex0.gridmap.width,
                        ex0.gridmap.origin.position.y,
                        ex0.gridmap.origin.position.y + ex0.gridmap.resolution*ex0.gridmap.height)
                
                ax.imshow(overlay, extent=extent, origin='lower')

            # Plot the robot pose
            if ex0.robot.odometry_ is not None:
                ex0.robot.odometry_.pose.plot(ax, style='frame', clr=[0,0,1])

            # Plot the TSP tour
            if ex0.tsp_path is not None:
                if ex0.robot.odometry_ is not None and len(ex0.tsp_path.poses) > 0:
                    ex0.tsp_path.poses[0] = ex0.robot.odometry_.pose
                ex0.tsp_path.plot(ax, style='point', clr=[1, 0, 0])

            # Plot the current navigation path
            if ex0.path is not None:
                ex0.path.plot(ax, style='point', clr=[0, 0, 1])

            # Plot the detected frontiers
            if ex0.frontiers is not None and len(ex0.frontiers) > 0:
                utilities = [f.utility for f in ex0.frontiers]
                max_utility = max(utilities)
                
                for frontier in ex0.frontiers:
                    intensity = (frontier.utility / max_utility) if max_utility > 0 else 0
                    clr = [0, intensity, 0]
                    frontier.plot(ax, style='point', clr=clr)
            

            plt.xlabel('x[m]')
            plt.ylabel('y[m]')
            ax.set_aspect('equal', 'box')
            plt.show()
            plt.pause(1)
    except KeyboardInterrupt:
        pass
    finally:
        ex0.stop = True
        sys.exit(0)