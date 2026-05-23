from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value=''),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('kp', default_value='0.005'),
        DeclareLaunchArgument('linear_x', default_value='0.6'),
        DeclareLaunchArgument('mock', default_value='false'),
        Node(
            package='f1tenth_vision_solution',
            executable='gate_runner',
            name='gate_runner',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'image_topic': LaunchConfiguration('image_topic'),
                'kp': LaunchConfiguration('kp'),
                'linear_x': LaunchConfiguration('linear_x'),
                'mock': LaunchConfiguration('mock'),
            }],
        ),
    ])
