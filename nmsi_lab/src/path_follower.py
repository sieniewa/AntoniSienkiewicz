#!/usr/bin/env python3

import copy
import math
import random
import time
from enum import Enum, auto

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Bool
from std_srvs.srv import Empty, Trigger
import tf2_geometry_msgs  # Registers PoseStamped transforms with tf2.
from tf2_ros import Buffer, TransformException, TransformListener


class TrainingPhase(Enum):
    IDLE = auto()
    NEED_RESET = auto()
    RESETTING = auto()
    WAITING_FOR_LOCALIZATION = auto()
    SETTLING_AFTER_RESET = auto()
    NEED_GOAL = auto()
    WAITING_FOR_PLAN = auto()
    EXECUTING = auto()


class PathFollower(Node):
    def __init__(self) -> None:
        super().__init__('path_follower')

        self.epsilon = self.declare_parameter('epsilon', 0.2).value
        self.reset_settle_time = self.declare_parameter('reset_settle_time', 1.0).value
        self.path_settle_time = self.declare_parameter('path_settle_time', 1.0).value
        self.q_file = self.declare_parameter('q_file', 'q_table_path_only.txt').value
        random_seed = self.declare_parameter('random_seed', 42).value
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError('epsilon must be between 0 and 1')
        if (not math.isfinite(self.reset_settle_time) or self.reset_settle_time < 0.0
                or not math.isfinite(self.path_settle_time) or self.path_settle_time < 0.0):
            raise ValueError('Settling times must be finite and nonnegative')

        self.fixed_frame = 'map'
        self.robot_frame = 'base_link'
        self.head_radius = 0.4


        # Akcje: (predkosc liniowa [m/s], predkosc katowa [rad/s]).
        self.actions = [
            (0.20,  0.0),  # 0: prosto
            (0.20,  0.4),  # 1: lekko w lewo
            (0.20, -0.4),  # 2: lekko w prawo
            (0.10,  0.8),  # 3: mocno w lewo
            (0.10, -0.8),  # 4: mocno w prawo
            (0.00,  1.0),  # 5: obrot w miejscu w lewo
            (0.00, -1.0),  # 6: obrot w miejscu w prawo
        ]
        self.action_count = len(self.actions)
        self.alpha = 0.1
        self.gamma = 0.98
        self.goal_tolerance = 0.1
        self.max_episode_steps = 3000
        self.q_table: dict[tuple[int, ...], list[float]] = {}
        self.random = random.Random(random_seed)
        self.load_q_table(self.q_file)


        self.path: Path | None = None
        self.map: OccupancyGrid | None = None
        self.collided: bool | None = None
        self.training = False
        self.training_phase = TrainingPhase.IDLE
        self.localization_after = self.get_clock().now()
        self.reset_settling_started = self.get_clock().now()
        self.path_received_at = self.get_clock().now()
        self.phase_started = time.monotonic()
        self.training_goal = PoseStamped()
        self.previous_state: tuple[int, ...] | None = None
        self.previous_action = 0
        self.previous_angle = 0.0
        self.episode_steps = 0
        self.failed_plans = 0
        self.pose_id = 1

        latched_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subscription = self.create_subscription(Path, '/path', self.path_callback, 10)
        self.map_subscription = self.create_subscription(
            OccupancyGrid, '/map_dilated', self.map_callback, latched_qos)
        self.amcl_subscription = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_callback, 10)
        self.collision_subscription = self.create_subscription(
            Bool, '/collision', self.collision_callback, latched_qos)
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.goal_publisher = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.stop_service = self.create_service(
            Trigger, '/stop_path_follower', self.stop_callback)
        self.learn_service = self.create_service(
            Trigger, '/start_learning', self.learn_callback)
        self.follow_service = self.create_service(
            Trigger, '/start_following', self.follow_callback)
        self.reset_client = self.create_client(Trigger, '/random_reset')
        self.amcl_update_client = self.create_client(Empty, '/request_nomotion_update')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.1, self.follow_path)

    def path_callback(self, path: Path) -> None:
        if not path.poses:
            self.clear_path()
            return
        if len(path.poses) < 2:
            self.get_logger().error(
                f'Path is too short, it has only {len(path.poses)} points and should have at least 2')
            return
        goal = path.poses[-1].pose.position
        expected = self.training_goal.pose.position
        if self.training and (
                self.training_phase != TrainingPhase.WAITING_FOR_PLAN
                or math.hypot(goal.x - expected.x, goal.y - expected.y) > 0.001):
            return
        self.stop_moving()
        self.previous_state = None
        self.episode_steps = 0
        self.pose_id = 1
        self.path = path
        self.path_received_at = self.get_clock().now()
        self.get_logger().info(
            f'Path registered. Goal: ({goal.x:.2f}, {goal.y:.2f}, {goal.z:.2f})')
        if self.training:
            self.failed_plans = 0
            self.training_phase = TrainingPhase.EXECUTING

    def map_callback(self, msg: OccupancyGrid) -> None:
        self.map = msg

    def amcl_callback(self, msg: PoseWithCovarianceStamped) -> None:
        if (self.training and self.training_phase == TrainingPhase.WAITING_FOR_LOCALIZATION
                and Time.from_msg(msg.header.stamp,
                                  clock_type=self.get_clock().clock_type) > self.localization_after):
            self.reset_settling_started = self.get_clock().now()
            self.training_phase = TrainingPhase.SETTLING_AFTER_RESET

    def collision_callback(self, msg: Bool) -> None:
        self.collided = msg.data

    def stop_callback(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        self.clear_path()
        response.success = True
        response.message = 'Path follower stopped'
        return response

    def learn_callback(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        if self.training_phase == TrainingPhase.RESETTING:
            response.message = 'A reset is still in progress'
        elif self.training:
            response.message = 'Already learning'
        else:
            self.clear_path()
            self.training = True
            self.training_phase = TrainingPhase.NEED_RESET
            self.get_logger().info(f'Learning started with epsilon = {self.epsilon:.3f}')
            response.success = True
            response.message = 'Learning started'
        return response

    def follow_callback(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        if self.training_phase == TrainingPhase.RESETTING:
            response.message = 'A reset is still in progress'
            return response
        if self.training:
            try:
                self.save_q_table(self.q_file)
            except (OSError, RuntimeError) as exc:
                response.message = str(exc)
                self.get_logger().error(str(exc))
                return response
        self.clear_path()
        self.training = False
        self.training_phase = TrainingPhase.IDLE
        response.success = True
        response.message = 'Following mode: waiting for a path'
        return response

    def follow_path(self) -> None:
        if self.training and self.path is None:
            self.prepare_training_episode()
            return
        if self.path is None or self.collided is None:
            return
        if (self.get_clock().now() - self.path_received_at).nanoseconds < self.path_settle_time * 1e9:
            return
        self.learning_loop()

    def prepare_training_episode(self) -> None:
        elapsed = time.monotonic() - self.phase_started
        if self.training_phase == TrainingPhase.NEED_RESET:
            if not self.reset_client.service_is_ready():
                self.get_logger().warning('Waiting for /random_reset', throttle_duration_sec=5.0)
                return
            if not self.amcl_update_client.service_is_ready():
                self.get_logger().warning(
                    'Waiting for /request_nomotion_update', throttle_duration_sec=5.0)
                return
            self.training_phase = TrainingPhase.RESETTING
            self.phase_started = time.monotonic()
            self.reset_client.call_async(Trigger.Request()).add_done_callback(self.reset_complete)
            return
        if self.training_phase == TrainingPhase.RESETTING:
            if elapsed > 20.0:
                self.get_logger().error(
                    'Waiting for random reset to complete; mode changes are blocked',
                    throttle_duration_sec=5.0)
            return
        if self.training_phase == TrainingPhase.WAITING_FOR_LOCALIZATION:
            if elapsed > 15.0:
                self.get_logger().error('AMCL did not publish a fresh pose after reset; learning stopped')
                self.training = False
                self.training_phase = TrainingPhase.IDLE
            return
        if self.training_phase == TrainingPhase.SETTLING_AFTER_RESET:
            if ((self.get_clock().now() - self.reset_settling_started).nanoseconds
                    < self.reset_settle_time * 1e9):
                return
            self.training_phase = TrainingPhase.NEED_GOAL
        if self.training_phase == TrainingPhase.WAITING_FOR_PLAN and elapsed > 10.0:
            self.failed_plans += 1
            if self.failed_plans >= 5:
                self.get_logger().warning(
                    f'No path after {self.failed_plans} attempts; resetting robot position')
                self.training_phase = TrainingPhase.NEED_RESET
                return
            self.get_logger().warning(
                f'No path to random goal ({self.failed_plans}/5); choosing another')
            self.training_phase = TrainingPhase.NEED_GOAL
        if self.training_phase != TrainingPhase.NEED_GOAL or self.collided is not False:
            return
        if self.map is None or not self.map.data:
            self.get_logger().warning('Waiting for /map_dilated', throttle_duration_sec=5.0)
            return
        try:
            robot = self.tf_buffer.lookup_transform(self.fixed_frame, self.robot_frame, Time())
        except TransformException as exc:
            self.get_logger().warning(f'Waiting for robot TF: {exc}', throttle_duration_sec=5.0)
            return
        info = self.map.info
        if (self.map.header.frame_id != self.fixed_frame or info.width == 0 or info.height == 0
                or info.resolution <= 0.0 or len(self.map.data) != info.width * info.height):
            self.get_logger().error('Invalid map for random goal; learning stopped')
            self.training = False
            self.training_phase = TrainingPhase.IDLE
            return
        q = info.origin.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        for _ in range(2000):
            index = self.random.randrange(len(self.map.data))
            if self.map.data[index] < 0 or self.map.data[index] >= 65:
                continue
            x = (index % info.width + 0.5) * info.resolution
            y = (index // info.width + 0.5) * info.resolution
            goal = PoseStamped()
            goal.header.frame_id = self.fixed_frame
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position.x = info.origin.position.x + math.cos(yaw) * x - math.sin(yaw) * y
            goal.pose.position.y = info.origin.position.y + math.sin(yaw) * x + math.cos(yaw) * y
            goal.pose.orientation.w = 1.0
            if math.hypot(goal.pose.position.x - robot.transform.translation.x,
                          goal.pose.position.y - robot.transform.translation.y) < 0.8:
                continue
            self.training_goal = goal
            self.goal_publisher.publish(goal)
            self.training_phase = TrainingPhase.WAITING_FOR_PLAN
            self.phase_started = time.monotonic()
            self.get_logger().info(f'Random goal: {goal.pose.position.x:.2f}, {goal.pose.position.y:.2f}')
            return
        self.get_logger().error('Cannot find a random free goal; learning stopped')
        self.training = False
        self.training_phase = TrainingPhase.IDLE

    def reset_complete(self, future) -> None:
        exc = future.exception()
        if exc is not None:
            self.get_logger().error(f'Random reset request failed: {exc}')
            self.training = False
            self.training_phase = TrainingPhase.IDLE
            return
        response = future.result()
        if not response.success:
            self.get_logger().error(f'Random reset failed: {response.message}')
            self.training = False
            self.training_phase = TrainingPhase.IDLE
            return
        self.failed_plans = 0
        self.localization_after = self.get_clock().now()
        self.training_phase = TrainingPhase.WAITING_FOR_LOCALIZATION
        self.phase_started = time.monotonic()
        self.amcl_update_client.call_async(Empty.Request())
        self.get_logger().info('Waiting for AMCL after reset')

    def find_head_point(self) -> PoseStamped | None:
        if self.path is None or not self.path.poses:
            self.get_logger().warning('Cannot find head point: no path')
            return None
        end = self.global_to_local(self.path.poses[-1])
        if self.distance(end) <= self.head_radius:
            return end
        for i in range(len(self.path.poses) - 1, 0, -1):
            start = self.global_to_local(self.path.poses[i - 1])
            x, y = start.pose.position.x, start.pose.position.y
            dx = end.pose.position.x - x
            dy = end.pose.position.y - y
            a = dx * dx + dy * dy
            b = 2.0 * (x * dx + y * dy)
            c = x * x + y * y - self.head_radius * self.head_radius
            discriminant = b * b - 4.0 * a * c
            if a > 0.0 and discriminant >= 0.0:
                root = math.sqrt(discriminant)
                for t in ((-b + root) / (2.0 * a), (-b - root) / (2.0 * a)):
                    if 0.0 <= t <= 1.0:
                        point = copy.deepcopy(end)
                        point.pose.position.x = x + t * dx
                        point.pose.position.y = y + t * dy
                        point.pose.position.z = (start.pose.position.z
                                                 + t * (end.pose.position.z - start.pose.position.z))


                        return point
            end = start
        self.get_logger().warning('Cannot find head point: path does not intersect the lookahead circle')
        return None


    # 1. Stan: kat do punktu trasy podzielony na 7 przedzialow.
    def discretize_state(self, observation):
        if observation is None:
            return None

        x = observation.pose.position.x
        y = observation.pose.position.y
        if not math.isfinite(x) or not math.isfinite(y):
            return None

        angle = math.degrees(math.atan2(y, x))
        for i, limit in enumerate((-100, -45, -15, 15, 45, 100)):
            if angle < limit:
                return (i,)
        return (6,)

    # 2. Wybor akcji: epsilon-greedy podczas uczenia.
    def choose_action(self, state):
        if self.training and self.random.random() < self.epsilon:
            return self.random.randrange(self.action_count)

        values = self.q_table.get(state, [0.0] * self.action_count)
        best = max(values)
        # Losowanie przy remisie, aby nie faworyzowac pierwszej akcji.
        return self.random.choice([i for i, q in enumerate(values) if q == best])

    # 3. Wykonanie akcji przez publikacje predkosci.
    def execute_action(self, action):
        if not isinstance(action, int) or not 0 <= action < self.action_count:
            self.get_logger().error(f'Invalid action: {action}')
            self.stop_moving()
            return

        twist = Twist()
        twist.linear.x, twist.angular.z = self.actions[action]
        self.publisher.publish(twist)

    # 4. Aktualizacja Q(s, a) po poznaniu skutku poprzedniej akcji.
    def update_q_table(self, state, action, reward, next_state, terminal):
        if not isinstance(action, int) or not 0 <= action < self.action_count:
            return
        if state is None or not math.isfinite(reward):
            return
        if not terminal and next_state is None:
            return

        values = self.q_table.setdefault(state, [0.0] * self.action_count)
        target = reward
        if not terminal:
            next_values = self.q_table.setdefault(next_state, [0.0] * self.action_count)
            target += self.gamma * max(next_values)

        values[action] += self.alpha * (target - values[action])

    # 5. Format wiersza: stan:Q0,Q1,...,Q6
    def save_q_table(self, filename):
        with open(filename, 'w') as f:
            for state, values in sorted(self.q_table.items()):
                f.write(f"{state[0]}:{','.join(map(str, values))}\n")

    # 6. Wczytanie Q-tablicy; niepoprawne wiersze pomijamy w calosci.
    def load_q_table(self, filename):
        self.q_table.clear()
        try:
            with open(filename, 'r', encoding='utf-8', errors='replace') as f:
                for line in f:
                    if not line.strip():
                        continue

                    try:
                        state_text, values_text = line.strip().split(':')
                        state = (int(state_text),)
                        values = [float(v) for v in values_text.split(',')]

                        if not 0 <= state[0] < 7:
                            raise ValueError('invalid state')
                        if len(values) != self.action_count:
                            raise ValueError('invalid action count')
                        if not all(math.isfinite(v) for v in values):
                            raise ValueError('invalid Q value')
                    except ValueError:
                        self.get_logger().warning('Invalid Q-table row, skipping')
                        continue

                    self.q_table[state] = values
        except FileNotFoundError:
            self.get_logger().info('No Q-table file; starting with empty table')
        except OSError as exc:
            self.q_table.clear()
            self.get_logger().warning(f'Cannot read Q-table: {exc}')

    # 7. Jeden krok uczenia, wykonywany przez timer co 100 ms.
    def learning_loop(self):
        if self.path is None or not self.path.poses or self.collided is None:
            self.stop_moving()
            self.previous_state = None
            return

        # Kolizja ma pierwszenstwo, nawet jesli TF nie dziala.
        reason = None
        state = None
        if self.collided:
            reason, reward = 'collision', -20.0
        else:
            try:
                goal = self.global_to_local(self.path.poses[-1])
                head = self.find_head_point()
            except TransformException:
                # Nie uczymy sie na podstawie brakujacych pomiarow.
                self.finish_episode('TF error')
                return

            goal_distance = self.distance(goal)
            if not math.isfinite(goal_distance):
                self.finish_episode('invalid observation')
                return

            if goal_distance < self.goal_tolerance:
                reason, reward = 'goal reached', 20.0
            elif head is None:
                reason, reward = 'off path', -10.0
            else:
                state = self.discretize_state(head)
                if state is None:
                    self.finish_episode('invalid observation')
                    return

                angle = math.atan2(head.pose.position.y, head.pose.position.x)
                if self.episode_steps >= self.max_episode_steps:
                    reason, reward = 'step limit', -10.0

        # Koniec epizodu: nagradzamy POPRZEDNIA akcje, bez kolejnej decyzji.
        if reason is not None:
            if self.training and self.previous_state is not None:
                self.update_q_table(self.previous_state, self.previous_action,
                                    reward, None, True)
            self.finish_episode(reason)
            return

        # Zwykly krok: nagroda za ruch w strone punktu i poprawe kata.
        # Pierwszy krok nie ma poprzedniej akcji, wiec pomijamy aktualizacje.
        if self.training and self.previous_state is not None:
            speed = self.actions[self.previous_action][0]
            reward = -0.02
            reward += 0.15 * (speed / 0.20) * math.cos(self.previous_angle)
            reward += 0.4 * (abs(self.previous_angle) - abs(angle))

            self.update_q_table(self.previous_state, self.previous_action,
                                reward, state, False)

        # Wybieramy akcje dopiero po ocenie poprzedniej.
        action = self.choose_action(state)
        self.execute_action(action)
        self.previous_state = state
        self.previous_action = action
        self.previous_angle = angle
        self.episode_steps += 1

    def finish_episode(self, reason: str) -> None:
        self.get_logger().info(
            f'Episode ended: {reason} after {self.episode_steps} steps, {len(self.q_table)} states')
        self.clear_path()
        if self.training:
            self.training_phase = TrainingPhase.NEED_RESET
            try:
                self.save_q_table(self.q_file)
            except (OSError, RuntimeError) as exc:
                self.get_logger().error(str(exc))

    def global_to_local(self, point: PoseStamped) -> PoseStamped:
        point = copy.deepcopy(point)
        point.header.stamp.sec = 0
        point.header.stamp.nanosec = 0
        return self.tf_buffer.transform(point, self.robot_frame)

    def stop_moving(self) -> None:
        self.publisher.publish(Twist())

    def clear_path(self) -> None:
        self.path = None
        self.previous_state = None
        self.pose_id = 1
        self.stop_moving()
        self.get_logger().info('Path cleared, waiting for a new path')

    @staticmethod
    def distance(point: PoseStamped) -> float:
        return math.hypot(point.pose.position.x, point.pose.position.y)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
