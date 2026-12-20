from setuptools import find_packages, setup

package_name = "sundog_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Chittesh",
    maintainer_email="chittesh@sundog.local",
    description="Interactive panel dispatcher and future ML/MQTT bridge for Project SunDog.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "dispatch_node = sundog_bridge.dispatch_node:main",
        ],
    },
)