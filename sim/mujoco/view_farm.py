from pathlib import Path
import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "solar_farm_10x10.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

print("Launching MuJoCo viewer... Close the window to exit.")
mujoco.viewer.launch(model, data)