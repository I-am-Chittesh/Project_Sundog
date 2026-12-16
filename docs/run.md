```
sudo apt update && sudo apt install -y \
  python3-colcon-common-extensions \
  python3-pip \
  ros-jazzy-rosidl-default-generators \
  ros-jazzy-rosidl-default-runtime

# Install lightweight CPU ONNX Runtime for Pi 5 ARM64 (Ubuntu 24.04 needs --break-system-packages for user/system pip)
pip3 install --user --break-system-packages onnxruntime numpy
```
