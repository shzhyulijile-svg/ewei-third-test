from setuptools import setup

package_name = 'pid_depth_control'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='asus@example.com',
    description='PID depth control simulation',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pid_controller  = pid_depth_control.pid_controller:main',
            'param_publisher = pid_depth_control.param_publisher:main',
        ],
    },
)
