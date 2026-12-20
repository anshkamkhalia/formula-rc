import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class TestPublisher(Node):

    def __init__(self):
        super().__init__('minimal_publisher')
        self.publisher_ = self.create_publisher(String, "topic", 10)
        timer = 0.5
        self.timer = self.create_timer(timer, self.timer_callback)
        self.i = 0

    def timer_callback(self):
        msg = String()
        msg.data = f"hello {self.i}"
        self.publisher_.publish(msg)
        self.i += 1
        self.get_logger().info(f"publishing {msg.data}")

def main(args=None):
    rclpy.init(args=args)
    minimal_publisher = TestPublisher()

    rclpy.spin(minimal_publisher)

    minimal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()