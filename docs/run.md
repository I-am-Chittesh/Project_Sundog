```
sudo apt update && sudo apt install -y \
  python3-colcon-common-extensions \
  python3-pip \
  ros-jazzy-rosidl-default-generators \
  ros-jazzy-rosidl-default-runtime

# Install lightweight CPU ONNX Runtime for Pi 5 ARM64 (Ubuntu 24.04 needs --break-system-packages for user/system pip)
pip3 install --user --break-system-packages onnxruntime numpy
```

```
source /opt/ros/jazzy/setup.bash
cd ~/sundog_ws
colcon build --symlink-install

grep -q "ROS_DOMAIN_ID=42" ~/.bashrc || echo "export ROS_DOMAIN_ID=42" >> ~/.bashrc
grep -q "sundog_ws/install/setup.bash" ~/.bashrc || echo "source ~/sundog_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```


----

```
ls -lh ~/sundog_ws/install/sundog_nav/share/sundog_nav/models/policy_3d.onnx
python3 -c "import onnxruntime as ort; print('ORT OK:', ort.__version__)"
ros2 pkg executables sundog_nav
```

```
# Ignore sim/ if the folder exists on the Pi
[ -d ~/jazzy_ws/src/Project_Sundog/sim ] && touch ~/jazzy_ws/src/Project_Sundog/sim/COLCON_IGNORE

source /opt/ros/jazzy/setup.bash
cd ~/jazzy_ws
colcon build --symlink-install --packages-select sundog_interfaces sundog_nav sundog_bridge
source ~/jazzy_ws/install/setup.bash

# Update ~/.bashrc to source ~/jazzy_ws (not sundog_ws)
sed -i 's|sundog_ws|jazzy_ws|g' ~/.bashrc
grep -q "jazzy_ws/install/setup.bash" ~/.bashrc || echo "source ~/jazzy_ws/install/setup.bash" >> ~/.bashrc
grep -q "ROS_DOMAIN_ID=42" ~/.bashrc || echo "export ROS_DOMAIN_ID=42" >> ~/.bashrc

# Final Step 1 checks
ls -lh ~/jazzy_ws/install/sundog_nav/share/sundog_nav/models/policy_3d.onnx
python3 -c "import onnxruntime as ort; print('ORT OK:', ort.__version__)"
ros2 pkg executables sundog_nav
```

---

```
export ROS_DOMAIN_ID=42
unset ROS_LOCALHOST_ONLY ROS_AUTOMATIC_DISCOVERY_RANGE
source ~/sundog_ws/install/setup.bash

ros2 topic list --no-daemon
ros2 topic hz /scan --window 15
```

```
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.4}, angular: {z: 0.0}}"


ros2 service call /sundog/sim/reset std_srvs/srv/Trigger "{}"
```
```
export ROS_DOMAIN_ID=42
source ~/sundog_ws/install/setup.bash
ros2 launch sundog_nav pi_nav.launch.py
```
LAPTOP_IP=172.16.61.54
PI_IP=172.16.61.109

cat << EOF > ~/cyclonedds.xml
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain id="any">
    <General>
      <Interfaces>
        <NetworkInterface address="${PI_IP}" multicast="false"/>
      </Interfaces>
      <AllowMulticast>false</AllowMulticast>
    </General>
    <Discovery>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>
      <Peers>
        <Peer address="${PI_IP}"/>
        <Peer address="${LAPTOP_IP}"/>
      </Peers>
    </Discovery>
  </Domain>
</CycloneDDS>
EOF
cat ~/cyclonedds.xml

```
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/cyclonedds.xml
unset ROS_LOCALHOST_ONLY ROS_DISCOVERY_SERVER ROS_STATIC_PEERS
source ~/jazzy_ws/install/setup.bash
ros2 daemon stop
ros2 topic list --no-daemon --spin-time 5
ros2 topic hz /scan --window 15
```