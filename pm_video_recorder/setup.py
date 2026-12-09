from setuptools import find_packages, setup

package_name = 'pm_video_recorder'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pmlab',
    maintainer_email='pmlab@pmlab.local',
    description='PyQt ROS 2 multi-stream image topic recorder',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pm_video_recorder = pm_video_recorder.pm_video_recorder:main',
        ],
    },
)
