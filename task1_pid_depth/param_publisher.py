import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class ParamPublisher(Node):
    def __init__(self):
        super().__init__('param_publisher')
        self.pub = self.create_publisher(Float64MultiArray, 'pid_params', 10)

        # 在这里修改PID参数和目标深度
        self.kp           = 20.0
        self.ki           = 0.5
        self.kd           = 10.0
        self.target_depth = 20.0

        self.timer = self.create_timer(2.0, self.publish_params)
        self.publish_params()
        self.get_logger().info(
            f'参数发布者启动: Kp={self.kp} Ki={self.ki} Kd={self.kd} 目标={self.target_depth}m'
        )

    def publish_params(self):
        msg      = Float64MultiArray()
        msg.data = [self.kp, self.ki, self.kd, self.target_depth]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ParamPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
