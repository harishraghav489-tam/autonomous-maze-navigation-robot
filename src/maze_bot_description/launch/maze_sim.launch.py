import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


WORLD_DEFAULTS = {
    'basic': {
        'file': 'basic_world.sdf',
        'spawn_x': '0.0',
        'spawn_y': '0.0',
        'spawn_yaw': '0.0',
        'goal_x': '3.5',
        'goal_y': '2.5',
    },
    'simple_maze': {
        'file': 'simple_maze.sdf',
        'spawn_x': '-3.5',
        'spawn_y': '-3.5',
        'spawn_yaw': '0.0',
        'goal_x': '3.5',
        'goal_y': '3.5',
    },
    'complex_maze': {
        'file': 'complex_maze.sdf',
        'spawn_x': '-4.5',
        'spawn_y': '-4.5',
        'spawn_yaw': '0.0',
        'goal_x': '4.5',
        'goal_y': '4.5',
    },
}


def _launch_setup(context, *args, **kwargs):
    pkg_desc = get_package_share_directory('maze_bot_description')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    world_key = LaunchConfiguration('world').perform(context)
    if world_key not in WORLD_DEFAULTS:
        raise ValueError(
            f"Unknown world '{world_key}'. Choose from: {list(WORLD_DEFAULTS.keys())}"
        )

    defaults = WORLD_DEFAULTS[world_key]
    world_path = os.path.join(pkg_desc, 'worlds', defaults['file'])

    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    gz_args = f"-r -s {world_path}" if headless else f"-r {world_path}"

    def _resolve(arg_name, fallback):
        val = LaunchConfiguration(arg_name).perform(context)
        return fallback if val == 'auto' else val

    spawn_x = _resolve('spawn_x', defaults['spawn_x'])
    spawn_y = _resolve('spawn_y', defaults['spawn_y'])
    spawn_z = LaunchConfiguration('spawn_z').perform(context)
    spawn_yaw = _resolve('spawn_yaw', defaults['spawn_yaw'])

    goal_x_arg = LaunchConfiguration('goal_x').perform(context)
    goal_y_arg = LaunchConfiguration('goal_y').perform(context)

    xacro_file = os.path.join(pkg_desc, 'urdf', 'maze_bot.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()

    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_xml,
            'use_sim_time': use_sim_time,
        }],
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': gz_args}.items(),
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-name', 'maze_bot',
            '-topic', 'robot_description',
            '-x', spawn_x,
            '-y', spawn_y,
            '-z', spawn_z,
            '-Y', spawn_yaw,
        ],
    )

    actions = [robot_state_publisher, gz_sim, spawn_robot]

    # Spawn a custom gold goal marker if user overrides goal_x or goal_y
    if goal_x_arg != 'auto' or goal_y_arg != 'auto':
        gx = defaults['goal_x'] if goal_x_arg == 'auto' else goal_x_arg
        gy = defaults['goal_y'] if goal_y_arg == 'auto' else goal_y_arg
        goal_sdf = os.path.join(pkg_desc, 'worlds', 'goal_marker.sdf')
        spawn_goal = Node(
            package='ros_gz_sim',
            executable='create',
            output='screen',
            arguments=[
                '-name', 'custom_goal_marker',
                '-file', goal_sdf,
                '-x', gx,
                '-y', gy,
                '-z', '0.004',
            ],
        )
        actions.append(spawn_goal)

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value='basic',
            description='World to load: basic, simple_maze, or complex_maze',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo server-only without GUI (true/false)',
        ),
        DeclareLaunchArgument(
            'spawn_x',
            default_value='auto',
            description='Robot spawn X coordinate (auto uses world start)',
        ),
        DeclareLaunchArgument(
            'spawn_y',
            default_value='auto',
            description='Robot spawn Y coordinate (auto uses world start)',
        ),
        DeclareLaunchArgument(
            'spawn_z',
            default_value='0.05',
            description='Robot spawn Z coordinate',
        ),
        DeclareLaunchArgument(
            'spawn_yaw',
            default_value='auto',
            description='Robot spawn yaw in radians (auto uses world start)',
        ),
        DeclareLaunchArgument(
            'goal_x',
            default_value='auto',
            description='Optional override for goal X coordinate',
        ),
        DeclareLaunchArgument(
            'goal_y',
            default_value='auto',
            description='Optional override for goal Y coordinate',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation clock (/clock) in robot_state_publisher',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
