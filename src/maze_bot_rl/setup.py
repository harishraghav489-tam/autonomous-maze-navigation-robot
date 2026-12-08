from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'maze_bot_rl'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='stark',
    maintainer_email='stark@example.com',
    description='Modular RL environment for ROS2-Gazebo autonomous maze navigation.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'random_agent_demo = maze_bot_rl.random_agent_demo:main',
            'stage0_grid_maze = maze_bot_rl.stage0_grid_maze:main',
            'train_q_learning = maze_bot_rl.train_node:main',
            'eval_q_learning = maze_bot_rl.eval_node:main',
        ],
    },
)
