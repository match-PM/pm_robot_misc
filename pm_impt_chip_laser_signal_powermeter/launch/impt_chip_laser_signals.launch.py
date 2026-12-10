"""Launch both IMPT signal nodes and the Thorlabs PM100USB driver."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Create the three-node IMPT laser signal launch description."""
    driver_share = get_package_share_directory('thorlabs_pm100usb_driver')
    driver_parameters = os.path.join(
        driver_share,
        'config',
        'pm100usb.yaml',
    )
    return LaunchDescription([
        # Launch pipes node output, which disables ROS log colors by default.
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),
        DeclareLaunchArgument(
            'record_camera',
            default_value='true',
            description='Record the camera ROI video alongside the power.',
        ),
        Node(
            package='thorlabs_pm100usb_driver',
            executable='thorlabs_pm100usb_driver',
            name='thorlabs_pm100usb',
            output='screen',
            parameters=[driver_parameters],
        ),
        # Node(
        #     package='pm_impt_chip_laser_signal',
        #     executable='pm_impt_chip_laser_signal',
        #     output='screen',
        # ),
        Node(
            package='pm_impt_chip_laser_signal_powermeter',
            executable='pm_impt_chip_laser_signal_powermeter',
            output='screen',
            parameters=[{
                'record_camera': ParameterValue(
                    LaunchConfiguration('record_camera'),
                    value_type=bool,
                ),
            }],
        ),
    ])
