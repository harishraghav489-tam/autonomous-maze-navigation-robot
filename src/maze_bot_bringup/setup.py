from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'maze_bot_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='stark',
    maintainer_email='stark@example.com',
    description='ROS2-Gazebo Harmonic communication bridge and control utilities.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sensor_monitor = maze_bot_bringup.sensor_monitor:main',
            'velocity_tester = maze_bot_bringup.velocity_tester:main',
            'sim_reset = maze_bot_bringup.sim_reset_node:main',
        ],
    },
)
