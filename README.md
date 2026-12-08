# Autonomous Line-Follower Maze Navigation Robot

## Problem Statement

A turn that takes a robot closer to the goal can also lead it into a dead end. For a student robotics team, testing each navigation rule on a physical maze means repeatedly repositioning the robot and trying to reproduce the same approach to a wall. The team needs a repeatable way to compare navigation decisions before moving to hardware.

## Description

This repository implements the simulation phase of the maze robot project. A differential-drive robot explores a Gazebo maze using LiDAR to measure clearance and odometry to estimate the direction and distance to a goal. A tabular Q-learning agent learns which motion to choose from each discrete state. Training rewards reaching the goal and penalizes collisions; a separate evaluation program runs the learned policy without changing the table. Physical line sensing and hardware integration are outside the current implementation.

## Key Features

- Launch a basic obstacle course, a simple maze or a complex maze, with a graphical display or in headless mode.
- Compare two ways of describing the robot’s state: a grid position and heading, or LiDAR clearance combined with goal direction and distance.
- Train from configurable start poses and goals, save checkpoints and resume interrupted runs.
- Inspect laser scans, odometry and IMU readings through the ROS 2 bridge.
- Evaluate a saved policy with exploration disabled and export episode results for comparison.

## Technologies Used

- Python, NumPy and YAML for the Q-table, learning algorithm and experiment settings
- ROS 2 Jazzy, `rclpy` and `ros_gz_bridge` for robot control and sensor messages
- Gazebo Harmonic, SDF and URDF/Xacro for the maze worlds and robot model

## Tools Used

- colcon and rosdep for building the workspace and installing dependencies
- RViz2 for viewing the robot and sensor data
- pytest for checking the environment and learning logic
- Git and GitHub for version control and submission

## Team Members

| Name | Roll Number | Role |
|---|---|---|
| Harish Raghavendra M | 7376252AL135 | Project owner (AIML) |
| Vivin Kumar G | 7376251EI159 | Participant |
| Vaishnavi P | 7376252BT216 | Participant |
| Muhammad Zaid S | 7376242AL157 | Participant |
| Adnaam Fahad F | 7376242AL104 | Participant |
| ILLAMATHI M | 7376251IT185 | Participant (Information Technology) |

## How to Run

1. On Ubuntu 24.04 with ROS 2 Jazzy, Gazebo Harmonic, colcon and rosdep installed, build the workspace:

   ```bash
   git clone https://github.com/harishraghav489-tam/autonomous-maze-navigation-robot.git
   cd autonomous-maze-navigation-robot
   source /opt/ros/jazzy/setup.bash
   rosdep install --from-paths src --ignore-src -r -y
   colcon build
   source install/setup.bash
   ```

2. Run a small grid-maze learning check without starting Gazebo. The output reports whether the greedy policy reached the goal and how many steps it took:

   ```bash
   ros2 run maze_bot_rl stage0_grid_maze
   ```

3. Start the basic Gazebo world and leave it running:

   ```bash
   ros2 launch maze_bot_bringup maze_bringup.launch.py world:=basic
   ```

4. In a second terminal at the repository root, train a policy for this world:

   ```bash
   source /opt/ros/jazzy/setup.bash
   source install/setup.bash
   ros2 run maze_bot_rl train_q_learning --stage stage1_basic --episodes 200 --output-dir artifacts/stage1
   ```

5. When training finishes, keep Gazebo running and evaluate the saved table:

   ```bash
   ros2 run maze_bot_rl eval_q_learning --model-dir artifacts/stage1 --episodes 5
   ```
