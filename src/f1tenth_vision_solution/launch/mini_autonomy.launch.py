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
        DeclareLaunchArgument('growth_threshold', default_value='1.20'),
        DeclareLaunchArgument('brake_hold_s', default_value='0.5'),
        DeclareLaunchArgument('infer_every_n', default_value='3'),
        DeclareLaunchArgument('conf', default_value='0.4'),
        DeclareLaunchArgument('mock', default_value='false'),
        Node(
            package='f1tenth_vision_solution',
            executable='mini_autonomy',
            name='mini_autonomy',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'image_topic': LaunchConfiguration('image_topic'),
                'kp': LaunchConfiguration('kp'),
                'linear_x': LaunchConfiguration('linear_x'),
                'growth_threshold': LaunchConfiguration('growth_threshold'),
                'brake_hold_s': LaunchConfiguration('brake_hold_s'),
                'infer_every_n': LaunchConfiguration('infer_every_n'),
                'conf': LaunchConfiguration('conf'),
                'mock': LaunchConfiguration('mock'),
            }],
        ),
    ])
