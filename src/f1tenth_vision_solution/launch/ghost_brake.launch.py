from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value=''),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('linear_x_normal', default_value='1.0'),
        DeclareLaunchArgument('growth_threshold', default_value='1.20'),
        DeclareLaunchArgument('brake_hold_s', default_value='0.5'),
        DeclareLaunchArgument('mock', default_value='false'),
        Node(
            package='f1tenth_vision_solution',
            executable='ghost_brake',
            name='ghost_brake',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'image_topic': LaunchConfiguration('image_topic'),
                'linear_x_normal': LaunchConfiguration('linear_x_normal'),
                'growth_threshold': LaunchConfiguration('growth_threshold'),
                'brake_hold_s': LaunchConfiguration('brake_hold_s'),
                'mock': LaunchConfiguration('mock'),
            }],
        ),
    ])
