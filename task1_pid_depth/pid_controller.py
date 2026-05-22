import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float64
import time


class PIDController(Node):
    def __init__(self):
        super().__init__('pid_controller')

        # 物理仿真参数
        self.depth = 0.0
        self.v     = 0.0
        self.m     = 10.0
        self.kv    = 1.0
        self.f_s   = 1.0

        # PID默认参数
        self.kp           = 20.0
        self.ki           = 0.5
        self.kd           = 10.0
        self.target_depth = 20.0

        self.integral   = 0.0
        self.prev_error = 0.0
        self.last_time  = time.time()
        self._log_cnt   = 0

        self.sub_params = self.create_subscription(
            Float64MultiArray, 'pid_params', self.param_callback, 10
        )
        self.pub_depth = self.create_publisher(Float64, 'current_depth', 10)
        self.timer = self.create_timer(0.02, self.control_loop)

        self.get_logger().info(
            f'PID控制器启动 目标={self.target_depth}m Kp={self.kp} Ki={self.ki} Kd={self.kd}'
        )

    def param_callback(self, msg):
        if len(msg.data) != 4:
            self.get_logger().warn('参数消息需要4个值[kp,ki,kd,target]')
            return
        self.kp, self.ki, self.kd, self.target_depth = msg.data
        self.integral   = 0.0
        self.prev_error = 0.0
        self.get_logger().info(
            f'参数更新 Kp={self.kp} Ki={self.ki} Kd={self.kd} 目标={self.target_depth}m'
        )

    def control_loop(self):
        now = time.time()
        dt  = now - self.last_time
        self.last_time = now
        if dt <= 0.0 or dt > 1.0:
            return

        error           = self.target_depth - self.depth
        self.integral  += error * dt
        derivative      = (error - self.prev_error) / dt
        self.prev_error = error

        F = self.kp * error + self.ki * self.integral + self.kd * derivative
        F = max(-50.0, min(50.0, F))

        a       = (F - self.kv * self.v - self.f_s) / self.m
        self.v += a * dt
        self.depth += self.v * dt

        if self.depth < 0.0:
            self.depth = 0.0
            self.v     = 0.0

        msg = Float64()
        msg.data = self.depth
        self.pub_depth.publish(msg)

        self._log_cnt += 1
        if self._log_cnt % 50 == 0:
            self.get_logger().info(
                f'深度={self.depth:.3f}m 速度={self.v:.3f}m/s 推力={F:.2f}N 误差={error:.3f}m'
            )


def main(args=None):
    rclpy.init(args=args)
    node = PIDController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
