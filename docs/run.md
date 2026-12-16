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