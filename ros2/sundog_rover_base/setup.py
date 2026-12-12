from setuptools import find_packages, setup

package_name = 'sundog_rover_base'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chittesh',
    maintainer_email='iamchitteshd.@gmail.com',
    description='Base package for the SunDog delivery rover',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hello_node = sundog_rover_base.hello_node:main',
        ],
    },
)