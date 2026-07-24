from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'aeromind'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AeroMind Maintainers',
    maintainer_email='maintainers@aeromind.local',
    description='Natural-language mission control for PX4 drones with LLM planning and YOLO perception',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'brain_node = aeromind.brain_node:main',
            'yolo_detector = aeromind.yolo_detector:main',
        ],
    },
)
