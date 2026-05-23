from setuptools import find_packages, setup
from glob import glob

package_name = 'f1tenth_vision_solution'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Tim Gladiatos',
    maintainer_email='dev@gladiatosui.com',
    description='Solusi referensi F1TENTH Mini-Autonomy (gate-follow + emergency brake). Internal, last-resort only.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'gate_runner = f1tenth_vision_solution.gate_runner:main',
            'ghost_brake = f1tenth_vision_solution.ghost_brake:main',
            'mini_autonomy = f1tenth_vision_solution.mini_autonomy:main',
        ],
    },
)
