import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


WORLD_TO_GZ_NAME = {
    'basic': 'basic_world',
    'simple_maze': 'simple_maze',
    'complex_maze': 'complex_maze',
}


def _launch_setup(context, *args, **kwargs):
    pkg_desc = get_package_share_directory('maze_bot_description')
    pkg_bringup = get_package_share_directory('maze_bot_bringup')

    world_key = LaunchConfiguration('world').perform(context)
    if world_key not in WORLD_TO_GZ_NAME:
        raise ValueError(
            f"Unknown world '{world_key}'. Choose from: {list(WORLD_TO_GZ_NAME.keys())}"
        )
    gz_world_name = WORLD_TO_GZ_NAME[world_key]

    maze_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_desc, 'launch', 'maze_sim.launch.py')
        ),
        launch_arguments={
            'world': world_key,
            'headless': LaunchConfiguration('headless'),
            'spawn_x': LaunchConfiguration('spawn_x'),
            'spawn_y': LaunchConfiguration('spawn_y'),
            'spawn_z': LaunchConfiguration('spawn_z'),
            'spawn_yaw': LaunchConfiguration('spawn_yaw'),
            'goal_x': LaunchConfiguration('goal_x'),
            'goal_y': LaunchConfiguration('goal_y'),
            'use_sim_time': 'true',
        }.items(),
    )

    bridge_yaml = os.path.join(pkg_bringup, 'config', 'bridge.yaml')
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        arguments=[
            '--ros-args',
            '-p', f'config_file:={bridge_yaml}',
            '--',
            f'/world/{gz_world_name}/control@ros_gz_interfaces/srv/ControlWorld',
            f'/world/{gz_world_name}/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
        parameters=[{'use_sim_time': True}],
    )

    rviz_config = os.path.join(pkg_bringup, 'rviz', 'maze_bot.rviz')
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return [maze_sim, bridge_node, rviz_node]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value='simple_maze',
            description='World to load: basic, simple_maze, or complex_maze',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo server-only without GUI (true/false)',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
            description='Launch RViz2 with maze_bot configuration (true/false)',
        ),
        DeclareLaunchArgument('spawn_x', default_value='auto'),
        DeclareLaunchArgument('spawn_y', default_value='auto'),
        DeclareLaunchArgument('spawn_z', default_value='0.05'),
        DeclareLaunchArgument('spawn_yaw', default_value='auto'),
        DeclareLaunchArgument('goal_x', default_value='auto'),
        DeclareLaunchArgument('goal_y', default_value='auto'),
        OpaqueFunction(function=_launch_setup),
    ])
