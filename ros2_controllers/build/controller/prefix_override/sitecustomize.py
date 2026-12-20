import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/anshkamkhalia/formula-rc/ros2_controllers/install/controller'
