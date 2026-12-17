1. world sim open
```
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset RMW_IMPLEMENTATION CYCLONEDDS_URI ROS_DISCOVERY_SERVER ROS_STATIC_PEERS ROS_LOCALHOST_ONLY
source ~/jazzy_ws/install/setup.bash
ros2 daemon stop
ros2 launch sundog_sim sim_bridge.launch.py camera:=overview
```
2. auto nav
```
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset RMW_IMPLEMENTATION CYCLONEDDS_URI ROS_DISCOVERY_SERVER ROS_STATIC_PEERS ROS_LOCALHOST_ONLY
source ~/jazzy_ws/install/setup.bash
ros2 launch sundog_nav pi_nav.launch.py
```
3. run 3 cycles
```
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset RMW_IMPLEMENTATION CYCLONEDDS_URI ROS_DISCOVERY_SERVER ROS_STATIC_PEERS ROS_LOCALHOST_ONLY
source ~/jazzy_ws/install/setup.bash
ros2 run sundog_bridge dispatch_node
```
