#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import copy
from messages import *
import Constants
import scipy.ndimage as ndimg
from sklearn.cluster import KMeans
import skimage.measure as skm
from invoke_LKH import solve_TSP
import heapq
from collections import deque

class Frontier(Pose):
    def __init__(self):
        super().__init__()
        self.utility = 0.0

class HexapodExplorer:

    def __init__(self):
        pass

    def real_to_grid(self, value, grid_map, dimension='x'):
        """ Converts real world coordinates to grid coordinates
        """
        if dimension == 'x':
            return int((value - grid_map.origin.position.x) / grid_map.resolution)
        elif dimension == 'y':
            return int((value - grid_map.origin.position.y) / grid_map.resolution)
        return 0
    
    def grid_to_real(self, index, grid_map, dimension='x'):
        """ Converts grid coordinates to real world coordinates
        """
        if dimension == 'x':
            return grid_map.origin.position.x + index * grid_map.resolution
        elif dimension == 'y':
            return grid_map.origin.position.y + index * grid_map.resolution
        return 0

    def fuse_laser_scan(self, grid_map, laser_scan, odometry):
        """ Method to fuse the laser scan data sampled by the robot with a given 
            odometry into the probabilistic occupancy grid map
        Args:
            grid_map: OccupancyGrid - gridmap to fuse te laser scan to
            laser_scan: LaserScan - laser scan perceived by the robot
            odometry: Odometry - perceived odometry of the robot
        Returns:
            grid_map_update: OccupancyGrid - gridmap updated with the laser scan data
        """
        grid_map_update = copy.deepcopy(grid_map)
        grid_map_update.data = np.reshape(grid_map_update.data, (grid_map_update.height, grid_map_update.width))

        if laser_scan is None or odometry is None:
            return grid_map_update

        # Robot position
        robot_x = odometry.pose.position.x
        robot_y = odometry.pose.position.y

        robot_x_grid = self.real_to_grid(robot_x, grid_map_update, 'x')
        robot_y_grid = self.real_to_grid(robot_y, grid_map_update, 'y')

        # Robot orientation
        robot_orientation_quaternion = odometry.pose.orientation
        robot_orientation_euler = robot_orientation_quaternion.to_Euler()
        robot_yaw = robot_orientation_euler[0]

        # Calculate laser endpoints
        angles = np.linspace(laser_scan.angle_min, laser_scan.angle_max, len(laser_scan.distances))
        xs = robot_x + laser_scan.distances * np.cos(angles + robot_yaw)
        ys = robot_y + laser_scan.distances * np.sin(angles + robot_yaw)

        # Dynamic Map Resizing (m2)
        # Check if any point is outside the current map
        min_x = min(np.min(xs), robot_x)
        max_x = max(np.max(xs), robot_x)
        min_y = min(np.min(ys), robot_y)
        max_y = max(np.max(ys), robot_y)

        map_min_x = grid_map_update.origin.position.x
        map_max_x = map_min_x + grid_map_update.width * grid_map_update.resolution
        map_min_y = grid_map_update.origin.position.y
        map_max_y = map_min_y + grid_map_update.height * grid_map_update.resolution

        if (min_x < map_min_x or max_x > map_max_x or 
            min_y < map_min_y or max_y > map_max_y):
            
            padding = Constants.HexapodExplorerConst.GRID_PADDING
            res = grid_map_update.resolution

            # Calculate expansion in cells
            expand_min_x = 0
            if min_x < map_min_x:
                expand_min_x = int(np.ceil((map_min_x - min_x + padding) / res))
            
            expand_max_x = 0
            if max_x > map_max_x:
                expand_max_x = int(np.ceil((max_x - map_max_x + padding) / res))

            expand_min_y = 0
            if min_y < map_min_y:
                expand_min_y = int(np.ceil((map_min_y - min_y + padding) / res))
            
            expand_max_y = 0
            if max_y > map_max_y:
                expand_max_y = int(np.ceil((max_y - map_max_y + padding) / res))

            # New dimensions
            new_width = grid_map_update.width + expand_min_x + expand_max_x
            new_height = grid_map_update.height + expand_min_y + expand_max_y

            # Offsets
            offset_x = expand_min_x
            offset_y = expand_min_y

            # New origin
            new_origin_x = map_min_x - offset_x * res
            new_origin_y = map_min_y - offset_y * res

            # Create new data array initialized to unknown
            new_data = np.full((new_height, new_width), Constants.HexapodExplorerConst.GRID_UNKNOWN)

            # Copy old data
            old_h, old_w = grid_map_update.data.shape
            new_data[offset_y:offset_y+old_h, offset_x:offset_x+old_w] = grid_map_update.data

            # Update map properties
            grid_map_update.width = new_width
            grid_map_update.height = new_height
            grid_map_update.origin.position.x = new_origin_x
            grid_map_update.origin.position.y = new_origin_y
            grid_map_update.data = new_data
            
            # Re-calculate robot grid position with new origin
            robot_x_grid = self.real_to_grid(robot_x, grid_map_update, 'x')
            robot_y_grid = self.real_to_grid(robot_y, grid_map_update, 'y')

        # Ray tracing update
        for i in range(len(laser_scan.distances)):
            x_scan = xs[i]
            y_scan = ys[i]

            x_scan_grid = self.real_to_grid(x_scan, grid_map_update, 'x')
            y_scan_grid = self.real_to_grid(y_scan, grid_map_update, 'y')

            if x_scan_grid < 0 or x_scan_grid >= grid_map_update.width or y_scan_grid < 0 or y_scan_grid >= grid_map_update.height:
                continue

            grid_map_update = self.update_occupancy_grid(grid_map_update, robot_x_grid, robot_y_grid, x_scan_grid, y_scan_grid)

        return grid_map_update

    def fuse_map(self, grid_map, other_map):
        """ Method to fuse another occupancy grid map into the current one
        Args:
            grid_map: OccupancyGrid - current gridmap
            other_map: OccupancyGrid - other gridmap to fuse
        Returns:
            grid_map_update: OccupancyGrid - updated gridmap
        """
        grid_map_update = copy.deepcopy(grid_map)
        grid_map_update.data = np.reshape(grid_map_update.data, (grid_map_update.height, grid_map_update.width))
        
        other_data = np.reshape(other_map.data, (other_map.height, other_map.width))
        
        # Calculate bounds of other map
        other_min_x = other_map.origin.position.x
        other_max_x = other_min_x + other_map.width * other_map.resolution
        other_min_y = other_map.origin.position.y
        other_max_y = other_min_y + other_map.height * other_map.resolution
        
        # Current map bounds
        map_min_x = grid_map_update.origin.position.x
        map_max_x = map_min_x + grid_map_update.width * grid_map_update.resolution
        map_min_y = grid_map_update.origin.position.y
        map_max_y = map_min_y + grid_map_update.height * grid_map_update.resolution
        
        # Resize if needed
        if (other_min_x < map_min_x or other_max_x > map_max_x or 
            other_min_y < map_min_y or other_max_y > map_max_y):
            
            res = grid_map_update.resolution

            # Calculate expansion in cells
            expand_min_x = 0
            if other_min_x < map_min_x:
                expand_min_x = int(np.ceil((map_min_x - other_min_x) / res))
            
            expand_max_x = 0
            if other_max_x > map_max_x:
                expand_max_x = int(np.ceil((other_max_x - map_max_x) / res))

            expand_min_y = 0
            if other_min_y < map_min_y:
                expand_min_y = int(np.ceil((map_min_y - other_min_y) / res))
            
            expand_max_y = 0
            if other_max_y > map_max_y:
                expand_max_y = int(np.ceil((other_max_y - map_max_y) / res))

            # New dimensions
            new_width = grid_map_update.width + expand_min_x + expand_max_x
            new_height = grid_map_update.height + expand_min_y + expand_max_y

            # Offsets
            offset_x = expand_min_x
            offset_y = expand_min_y

            # New origin
            new_origin_x = map_min_x - offset_x * res
            new_origin_y = map_min_y - offset_y * res

            # Create new data array initialized to unknown
            new_data = np.full((new_height, new_width), Constants.HexapodExplorerConst.GRID_UNKNOWN)

            # Copy old data
            old_h, old_w = grid_map_update.data.shape
            new_data[offset_y:offset_y+old_h, offset_x:offset_x+old_w] = grid_map_update.data

            # Update map properties
            grid_map_update.width = new_width
            grid_map_update.height = new_height
            grid_map_update.origin.position.x = new_origin_x
            grid_map_update.origin.position.y = new_origin_y
            grid_map_update.data = new_data
            
        # Find indices in new map corresponding to other_map origin
        start_x = int(round((other_map.origin.position.x - grid_map_update.origin.position.x) / grid_map_update.resolution))
        start_y = int(round((other_map.origin.position.y - grid_map_update.origin.position.y) / grid_map_update.resolution))
        
        # Get the slice of grid_map corresponding to other_map
        target_slice = grid_map_update.data[start_y:start_y+other_map.height, start_x:start_x+other_map.width]
        
        # Only update where other_data is not GRID_UNKNOWN
        mask = (other_data != Constants.HexapodExplorerConst.GRID_UNKNOWN)
        
        # Bayesian fusion using log-odds
        p_target = target_slice[mask]
        p_other = other_data[mask]
        
        p_target = np.clip(p_target, Constants.HexapodExplorerConst.FUSION_CLIP_MIN, Constants.HexapodExplorerConst.FUSION_CLIP_MAX)
        p_other = np.clip(p_other, Constants.HexapodExplorerConst.FUSION_CLIP_MIN, Constants.HexapodExplorerConst.FUSION_CLIP_MAX)
        
        l_target = np.log(p_target / (1 - p_target))
        l_other = np.log(p_other / (1 - p_other))
        
        l_new = l_target + l_other
        
        p_new = 1.0 / (1.0 + np.exp(-l_new))
        
        target_slice[mask] = p_new
        
        grid_map_update.data[start_y:start_y+other_map.height, start_x:start_x+other_map.width] = target_slice
        
        return grid_map_update


    def bayesian_update(self, grid_map, x, y, measurement):
        """ Method to update the occupancy grid cell using the Bayesian update rule
        Args:
            grid_map: OccupancyGrid - gridmap to be updated
            x: int - x index of the cell to be updated
            y: int - y index of the cell to be updated
            measurement: float - measurement to be used for the update (0.0 free, 1.0 occupied)
        Returns:
            grid_map_update: OccupancyGrid - updated gridmap
        """

        if x < 0 or x >= grid_map.width or y < 0 or y >= grid_map.height:
            return grid_map

        p_occupied = grid_map.data[y, x]
        p_free = 1 - p_occupied

        if p_occupied < 0.0 or p_occupied > 1.0:
            return grid_map

        if measurement == Constants.HexapodExplorerConst.BAYESIAN_FREE:
            S_occupied = Constants.HexapodExplorerConst.SENSOR_MODEL_OCCUPIED_FREE
            S_free = Constants.HexapodExplorerConst.SENSOR_MODEL_FREE

        elif measurement == Constants.HexapodExplorerConst.BAYESIAN_OCCUPIED:
            S_occupied = Constants.HexapodExplorerConst.SENSOR_MODEL_OCCUPIED
            S_free = Constants.HexapodExplorerConst.SENSOR_MODEL_FREE_OCCUPIED

        else:
            return grid_map

        p_z_occupied = (1 + S_occupied - S_free) / 2
        p_z_free = 1 - p_z_occupied

        p_occupied_z = (p_z_occupied * p_occupied) / (p_z_occupied * p_occupied + p_z_free * p_free)

        grid_map.data[y, x] = p_occupied_z

        return grid_map
    

    def update_occupancy_grid(self, grid_map, x_start, y_start, x_end, y_end):
        """ Method to update the occupancy grid using Bresenham's line algorithm
        Args:
            grid_map: OccupancyGrid - gridmap to be updated
            x_start: int - x index of the start cell
            y_start: int - y index of the start cell
            x_end: int - x index of the end cell
            y_end: int - y index of the end cell
        Returns:
            grid_map: OccupancyGrid - updated gridmap
        """
        x_current = x_start
        y_current = y_start

        # Bresenham's line algorithm
        dx = abs(x_end - x_current)
        dy = abs(y_end - y_current)
        sx = 1 if x_current < x_end else -1
        sy = 1 if y_current < y_end else -1
        err = dx - dy

        while True:
            if x_current == x_end and y_current == y_end:
                break

            grid_map = self.bayesian_update(grid_map, x_current, y_current, 0.0)

            err2 = err * 2
            if err2 > -dy:
                err -= dy
                x_current += sx
            if err2 < dx:
                err += dx
                y_current += sy

        grid_map = self.bayesian_update(grid_map, x_end, y_end, 1.0)
        return grid_map
    

    def find_edge_cells(self, gridmap_data):
        """ Finds cells that are on the boundary between free and unknown space
        """
        mask = np.array([[1, 1, 1],
                         [1, 0, 1],
                         [1, 1, 1]])
        
        # Identify free cells
        free = (gridmap_data < Constants.HexapodExplorerConst.FREE_THRESHOLD).astype(int)

        # Convolve to find neighbors
        free_c = ndimg.convolve(free, mask, mode='constant', cval=0.0)

        # Cells with at least one free neighbor
        borders_free = free_c > 0

        # Identify unknown cells
        unknown = (
            (gridmap_data > Constants.HexapodExplorerConst.FREE_THRESHOLD) & 
            (gridmap_data < Constants.HexapodExplorerConst.OCCUPIED_THRESHOLD)
        ).astype(int)

        # Convolve to find neighbors
        unknwon_c = ndimg.convolve(unknown, mask, mode='constant', cval=0.0)

        # Cells with at least one unknown neighbor
        borders_unknown = unknwon_c > 0

        # Edge cells are free cells that border unknown cells
        is_edge_cell = free & borders_free & borders_unknown

        return is_edge_cell


    def find_free_edge_frontiers(self, grid_map):
        """Method to find the free-edge frontiers (edge clusters between the free and unknown areas)
        Args:
            grid_map: OccupancyGrid - gridmap of the environment
        Returns:
            frontier_list: Frontier[] - list of selected frontiers
        """
        gridmap_data = grid_map.data.reshape((grid_map.height, grid_map.width))

        # Find edge cells
        edge_cells_grid = self.find_edge_cells(gridmap_data)

        # Cluster edge cells
        labeled_image, num_labels = skm.label(edge_cells_grid, connectivity=2, return_num=True)

        frontiers = []

        # Sensor range in meters
        SENSOR_RANGE = 5
        SENSOR_RANGE_GRID = SENSOR_RANGE / grid_map.resolution

        for label in range(1, num_labels + 1):
            cluster = labeled_image == label
            points = np.argwhere(cluster)
            
            # Number of frontier cells
            num_cells = points.shape[0]
            
            # Calculate number of representatives based on assignment formula:
            # n_r = 1 + floor(f / D + 0.5)
            n_clusters = int(1 + math.floor(num_cells / SENSOR_RANGE_GRID + 0.5))
            
            if n_clusters > 1:
                # Use K-Means to split large frontiers
                kmeans = KMeans(n_clusters=n_clusters, n_init=10).fit(points)
                centers = kmeans.cluster_centers_
                
                for center in centers:
                    pose = Frontier()
                    pose.position.x = self.grid_to_real(center[1], grid_map, 'x')
                    pose.position.y = self.grid_to_real(center[0], grid_map, 'y')
                    frontiers.append(pose)
            else:
                # Small frontier, use centroid
                centroid = np.mean(points, axis=0)
                pose = Frontier()
                pose.position.x = self.grid_to_real(centroid[1], grid_map, 'x')
                pose.position.y = self.grid_to_real(centroid[0], grid_map, 'y')
                frontiers.append(pose)

        if len(frontiers):
            return frontiers

        return None


    def find_inf_frontiers(self, grid_map):
        """Method to find the frontiers based on information theory approach
        Args:
            grid_map: OccupancyGrid - gridmap of the environment
        Returns:
            frontier_list: Frontier[] - list of selected frontiers
        """
        # Get candidate frontiers
        frontiers = self.find_free_edge_frontiers(grid_map)
        
        if not frontiers:
            return None

        # Parameters
        R = int(math.ceil(Constants.HexapodExplorerConst.SENSOR_RANGE / grid_map.resolution))
        
        # Pre-calculate entropy for the whole map
        grid_data = grid_map.data.reshape((grid_map.height, grid_map.width))
        
        # Entropy: H(p) = -p*log(p) - (1-p)*log(1-p)
        p = grid_data
        entropy_map = np.zeros_like(p)
        
        # Avoid log(0)
        mask = (p > Constants.HexapodExplorerConst.FUSION_CLIP_MIN) & \
                (p < Constants.HexapodExplorerConst.FUSION_CLIP_MAX)
        p_valid = p[mask]
        entropy_map[mask] = -p_valid * np.log(p_valid) - (1 - p_valid) * np.log(1 - p_valid)
        
        # Create circular mask
        Y, X = np.ogrid[-R:R+1, -R:R+1]
        mask = X**2 + Y**2 <= R**2
        
        for frontier in frontiers:
            # Frontier position in grid
            frontier_x = self.real_to_grid(frontier.position.x, grid_map, 'x')
            frontier_y = self.real_to_grid(frontier.position.y, grid_map, 'y')
            
            # Define bounds for slicing
            x_start = max(0, frontier_x - R)
            x_end = min(grid_map.width, frontier_x + R + 1)
            y_start = max(0, frontier_y - R)
            y_end = min(grid_map.height, frontier_y + R + 1)
            
            # Define bounds for mask
            mask_x_start = R - (frontier_x - x_start)
            mask_x_end = mask_x_start + (x_end - x_start)
            mask_y_start = R - (frontier_y - y_start)
            mask_y_end = mask_y_start + (y_end - y_start)
            
            # Extract region and apply mask
            region = entropy_map[y_start:y_end, x_start:x_end]
            region_mask = mask[mask_y_start:mask_y_end, mask_x_start:mask_x_end]
            
            # Calculate utility (sum of entropy in masked region)
            utility = np.sum(region[region_mask])
            
            # Assign utility to frontier
            frontier.utility = utility
            
        return frontiers


    def grow_obstacles(self, grid_map, robot_size):
        """ Method to grow the obstacles to take into account the robot embodiment
        Args:
            grid_map: OccupancyGrid - gridmap for obstacle growing
            robot_size: float - size of the robot
        Returns:
            grid_map_grow: OccupancyGrid - gridmap with considered robot body embodiment
        """

        grid_map_grow = copy.deepcopy(grid_map)

        robot_size_in_grid = int(math.ceil(robot_size / grid_map.resolution))
        
        # binary obstacle map
        free_space = grid_map.data < Constants.HexapodExplorerConst.OCCUPIED_THRESHOLD
        
        # distance to the nearest obstacle
        distances = ndimg.distance_transform_edt(free_space)
        
        grid_map_grow.data[distances < robot_size_in_grid] = 1

        return grid_map_grow


    def euclidean_distance(self, pose1, pose2):
        """ Calculates the Euclidean distance between two poses
        Args:
            pose1: Pose - first pose
            pose2: Pose - second pose
        Returns:
            distance: float - Euclidean distance
        """
        return math.sqrt((pose1.position.x - pose2.position.x)**2 + (pose1.position.y - pose2.position.y)**2)

    def octile_distance(self, pose1, pose2):
        """ Calculates the Octile distance between two poses
        Args:
            pose1: Pose - first pose
            pose2: Pose - second pose
        Returns:
            distance: float - Octile distance
        """
        dx = abs(pose1.position.x - pose2.position.x)
        dy = abs(pose1.position.y - pose2.position.y)
        return (max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))
    
    def find_closest_free_cell(self, grid_map, pose):
        """ Method to find the closest free cell to the given pose using A* with directional heuristic
        Args:
            grid_map: OccupancyGrid - gridmap for obstacle growing
            pose: Pose - target pose
        Returns:
            closest_cell: (x, y) - grid coordinates of closest free cell
        """
        grid_x = self.real_to_grid(pose.position.x, grid_map, 'x')
        grid_y = self.real_to_grid(pose.position.y, grid_map, 'y')

        # If the original cell is within bounds and free, return the original pose
        if 0 <= grid_x < grid_map.width and 0 <= grid_y < grid_map.height:
            if grid_map.data[grid_y, grid_x] < Constants.HexapodExplorerConst.FREE_THRESHOLD:
                return (grid_x, grid_y)

        # Find the closest point inside the grid to start the search
        start_x = max(0, min(grid_x, grid_map.width - 1))
        start_y = max(0, min(grid_y, grid_map.height - 1))

        # Get robot yaw for heuristic
        try:
            yaw = pose.orientation.to_Euler()[0]
        except:
            yaw = 0.0

        # Priority queue for A*: (priority, cost, x, y)
        queue = []
        heapq.heappush(queue, (0, 0, start_x, start_y))
        
        visited = set([(start_x, start_y)])

        # diagonal distance
        sqrt2 = math.sqrt(2)

        while queue:
            priority, cost, cx, cy = heapq.heappop(queue)

            # Check if free
            if grid_map.data[cy, cx] < Constants.HexapodExplorerConst.FREE_THRESHOLD:
                return (cx, cy)

            # Expand neighbors (8-connectivity)
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue

                    nx, ny = cx + dx, cy + dy

                    if 0 <= nx < grid_map.width and 0 <= ny < grid_map.height:
                        if (nx, ny) not in visited:
                            visited.add((nx, ny))
                            
                            # Calculate step cost
                            step_dist = sqrt2 if (dx != 0 and dy != 0) else 1.0
                            new_cost = cost + step_dist
                            
                            # Heuristic: penalize deviation from robot heading
                            angle_to_node = math.atan2(ny - start_y, nx - start_x)
                            
                            # Angle difference in [-pi, pi]
                            angle_diff = angle_to_node - yaw
                            while angle_diff > math.pi:
                                angle_diff -= 2 * math.pi
                            while angle_diff < -math.pi:
                                angle_diff += 2 * math.pi
                            
                            # Normalize difference to [0, 1]
                            angle_penalty = abs(angle_diff) / math.pi
                            
                            h = new_cost * angle_penalty
                            
                            new_priority = new_cost + h
                            
                            heapq.heappush(queue, (new_priority, new_cost, nx, ny))

        return None


    def plan_path(self, grid_map, start, goal):
        """ Method to plan the path from start to the goal pose on the grid
        Args:
            grid_map: OccupancyGrid - gridmap for obstacle growing
            start: Pose - robot start pose
            goal: Pose - robot goal pose
        Returns:
            path: Path - path between the start and goal Pose on the map
            distance: float - distance of the planned path
        """

        # Find closest free cells for start and goal
        original_start = start
        original_goal = goal
        
        start_indices = self.find_closest_free_cell(grid_map, start)
        goal_indices = self.find_closest_free_cell(grid_map, goal)

        if start_indices is None or goal_indices is None:
            return None, float('inf')

        # Convert to grid coordinates for A* (using Pose container for octile_distance compatibility)
        goal_grid_pose = Pose()
        goal_grid_pose.position.x = goal_indices[0]
        goal_grid_pose.position.y = goal_indices[1]

        start_grid_pose = Pose()
        start_grid_pose.position.x = start_indices[0]
        start_grid_pose.position.y = start_indices[1]

        # A* Initialization
        queue = []
        counter = 0
        start_key = (start_indices[0], start_indices[1])
        heapq.heappush(queue, (self.octile_distance(start_grid_pose, goal_grid_pose), counter, 0, start_key))
        counter += 1
        
        closed = set()
        parent = {}
        g_score = {start_key: 0}

        # A* Main Loop
        while queue:
            cost_estimate, _, partial_cost, current_key = heapq.heappop(queue)
            
            if current_key in closed:
                continue
            
            current_pose = Pose()
            current_pose.position.x, current_pose.position.y = current_key

            # Goal reached
            if current_key == (goal_indices[0], goal_indices[1]):
                path = Path()
                key = current_key
                poses_reversed = []
                while key in parent:
                    pose = Pose()
                    pose.position.x = self.grid_to_real(key[0], grid_map, 'x')
                    pose.position.y = self.grid_to_real(key[1], grid_map, 'y')
                    poses_reversed.append(pose)
                    key = parent[key]
                
                # Start node reconstruction
                start_pose = Pose()
                start_pose.position.x = self.grid_to_real(start_indices[0], grid_map, 'x')
                start_pose.position.y = self.grid_to_real(start_indices[1], grid_map, 'y')
                poses_reversed.append(start_pose)
                
                path.poses = list(reversed(poses_reversed))
                
                # Append original goal if different from last path point
                if path.poses[-1].position.x != original_goal.position.x or \
                   path.poses[-1].position.y != original_goal.position.y:
                    path.poses.append(original_goal)

                simplified_path = self.simplify_path(grid_map, path)
                
                # If the start is in obstacle (or different), prepend the original start pose
                grid_x = self.real_to_grid(pose.position.x, grid_map, 'x')
                grid_y = self.real_to_grid(pose.position.y, grid_map, 'y')
                if 0 <= grid_x < grid_map.width and 0 <= grid_y < grid_map.height:
                    if grid_map.data[grid_y, grid_x] > Constants.HexapodExplorerConst.OCCUPIED_THRESHOLD:
                        simplified_path.poses.insert(0, original_start)

                return simplified_path, partial_cost

            closed.add(current_key)

            # Expand neighbors
            for dx in [1, 0, -1]:
                for dy in [1, 0, -1]:
                    if dx == 0 and dy == 0:
                        continue

                    new_x = current_key[0] + dx
                    new_y = current_key[1] + dy

                    new_key = (new_x, new_y)

                    if new_x < 0 or new_x >= grid_map.width or new_y < 0 or new_y >= grid_map.height:
                        continue

                    if grid_map.data[new_y, new_x] > 0.8:
                        continue
                    
                    if new_key in closed:
                        continue

                    distance_diff = np.sqrt(2) if dx != 0 and dy != 0 else 1

                    new_partial_cost = partial_cost + distance_diff

                    if new_key in g_score and g_score[new_key] <= new_partial_cost:
                        continue
                    
                    g_score[new_key] = new_partial_cost
                    parent[new_key] = current_key
                    
                    new_pose = Pose()
                    new_pose.position.x, new_pose.position.y = new_key
                    new_cost_estimate = new_partial_cost + self.octile_distance(new_pose, goal_grid_pose)
                    heapq.heappush(queue, (new_cost_estimate, counter, new_partial_cost, new_key))
                    counter += 1



        return None, float('inf')

    def solve_tsp(self, goals):
        """
        Compute the Open TSP order of goals starting at goals[0].
        Uses a Dummy Node strategy to convert ATSP to Open Path TSP.
        
        Parameters
        ----------
        goals: list Pose
            list of the TSP goal poses. goals[0] is the start (robot).
            
        Returns
        -------
        list int
            sequence of goal indices starting with 0
        """
        N = len(goals)
        if N <= 1:
            return [0]
        if N == 2:
            return [0, 1]
            
        # Calculate real distance matrix (NxN)
        real_dist = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                d = self.euclidean_distance(goals[i], goals[j])
                real_dist[i][j] = d
        
        # Create augmented matrix (N+1 x N+1) for Dummy Node
        # Index N is the Dummy Node
        aug_N = N + 1
        aug_matrix = np.zeros((aug_N, aug_N))
        
        # Copy real distances
        aug_matrix[0:N, 0:N] = real_dist
        
        # Large penalty
        penalty = np.sum(real_dist) + 10000
        
        # Set edges involving Dummy Node
        aug_matrix[0:N, N] = 0      # Any -> Dummy: 0 cost (path can end anywhere)
        aug_matrix[N, 0] = 0        # Dummy -> Start: 0 cost (close cycle)
        aug_matrix[N, 1:N] = penalty      # Dummy -> Others: penalty cost (force start at 0)
        
        # Solve ATSP
        sequence = solve_TSP(aug_matrix)
        
        # Post-process sequence
        if 0 in sequence:
            idx_0 = sequence.index(0)
            sequence = sequence[idx_0:] + sequence[:idx_0]
            
        if N in sequence:
            sequence.remove(N)
            
        return sequence
    
    def simplify_path(self, grid_map, path):
        """ Method to simplify the found path on the grid
        Args:
            grid_map: OccupancyGrid - gridmap for obstacle growing
            path: Path - path to be simplified
        Returns:
            path_simple: Path - simplified path
        """
        if grid_map is None or path is None:
            return None
        
        path_simplified = Path()
        path_simplified.poses.append(path.poses[0])
        
        last_index = 0
        while last_index < len(path.poses) - 1:
            best_next = last_index + 1
            for candidate_index in range(last_index + 2, len(path.poses)):
                if not self.bresenham_line(path.poses[last_index], path.poses[candidate_index], grid_map):
                    best_next = candidate_index
                else:
                    break
            
            path_simplified.poses.append(path.poses[best_next])
            last_index = best_next

        return path_simplified
    
    def bresenham_line(self, start, end, grid_map):
        """ Bresenham line algorithm to check for collisions between two poses on the grid
        Args:
            start: Pose - start pose
            end: Pose - end pose
            grid_map: OccupancyGrid - gridmap for obstacle growing
        Returns:
            collision: bool - True if there is a collision, False otherwise
        """
        x_current = self.real_to_grid(start.position.x, grid_map, 'x')
        y_current = self.real_to_grid(start.position.y, grid_map, 'y')
        x_target = self.real_to_grid(end.position.x, grid_map, 'x')
        y_target = self.real_to_grid(end.position.y, grid_map, 'y')

        delta_x = abs(x_target - x_current)
        delta_y = abs(y_target - y_current)
        step_x = 1 if x_current < x_target else -1
        step_y = 1 if y_current < y_target else -1
        error = delta_x - delta_y

        while True:
            if 0 <= x_current < grid_map.width and 0 <= y_current < grid_map.height:
                if grid_map.data[y_current, x_current] > Constants.HexapodExplorerConst.OCCUPIED_THRESHOLD:
                    return True
            else:
                return True
            
            if x_current == x_target and y_current == y_target:
                break
            
            error_doubled = error * 2
            if error_doubled > -delta_y:
                error -= delta_y
                x_current += step_x
            if error_doubled < delta_x:
                error += delta_x
                y_current += step_y

        return False