import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class TestListener(Node):

    def __init__(self):
        super().__init__('minimal_subscriber')
        self.subscription = self.create_subscription(
            String,
            "topic",
            self.listener_callback,
            10,
        )

    def listener_callback(self, msg):
        self.get_logger().info(f"i heard {msg.data}")

def main(args=None):
    rclpy.init(args=args)
    minimal_listener = TestListener()
    
    rclpy.spin(minimal_listener)

    minimal_listener.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()