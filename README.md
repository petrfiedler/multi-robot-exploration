# Autonomous Multi-Robot Exploration System

This repository contains the implementation of an autonomous multi-robot exploration system designed to operate and validate within the CoppeliaSim simulator. The system handles robotic mapping, frontier detection, navigation planning, and swarm coordination in a decentralized manner.

## Key Features

### Mapping
- **Probabilistic Occupancy Grid:** Maintains a map representation using Bayes rule updates for laser scan evidence.
- **Multi-Robot Map Merging:** Converts probabilities to log-odds to correctly fuse accumulated map data across different robots.
- **Dynamic Resizing (m2):** Automatically expands the dimensions of the map (using numpy arrays) when sensor data exceeds the currently tracked bounds.

### Frontier Detection
- **Detection Algorithm:** Identifies frontiers by convolving the occupancy grid map with a 3x3 mask to find free cells adjacent to unknown areas.
- **Clustering (f1, f2):** Uses connected components labeling to group edge cells. If a boundary exceeds the sensor range, K-Means clustering is utilized to segment it into multiple distinct goals.
- **Information Gain (f3):** Computes entropy in a specific radius around each frontier to measure the informational utility of exploring that region.

### Planning
- **TSP Planning (p3):** Uses the LKH heuristic solver to compute globally optimized inspection routes. An open-path strategy (to prevent cycles back to the start) is achieved by introducing a zero-cost dummy node into the distance matrix.
- **Path Execution:** Goal navigation uses the A* search algorithm operating on a local configuration space map expanded by the robot's geometric radius.

### Multi-Robot Coordination
- **Decentralized Communication (a4):** Robots independently exchange poses and map updates via UDP broadcasting on dedicated threads. Payloads are serialized using `pickle` and compressed via `zlib` to reduce network bandwidth.
- **Task Allocation (a2):** Utilizes the MinPos strategy. Each robot locally filters the global frontier list, retaining and targeting only the frontiers that are closer to it than to any other known robot in the system.

## Setup & Usage

### Prerequisites
- Python 3.x
- Required libraries (`numpy`, etc.)
- CoppeliaSim (V-REP) Simulator
- LKH Solver (You can install it using the `./lkh/install.sh` script provided in the repository)

### Running the System
A bash script is provided to automatically bring up the simulator wrapper alongside two robotic instances for multi-robot exploration:

```bash
chmod +x run_multirobot.sh
./run_multirobot.sh
```

**What the script does:**
1. Starts the `SimulatorWrapper`.
2. Initializes and launches Robot 0 (`python3 Explorer.py robot 0`).
3. Initializes and launches Robot 1 (`python3 Explorer.py robot 1`).
4. To cleanly tear down the entire system, simply press `Enter` in the terminal holding the script.
