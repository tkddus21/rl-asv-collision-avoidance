import time
import numpy as np
import tkinter as tk
from PIL import ImageTk, Image

SHAPING_ALPHA = 1.0
GAMMA = 0.99
PhotoImage = ImageTk.PhotoImage
UNIT = 30  # 픽셀 수
HEIGHT = 20  # 그리드 월드 세로
WIDTH = 20  # 그리드 월드 가로

DIFF_PRESETS = {
    "easy": {
        "num_fixed": 10,
        "num_moving": 4,
        "step_penalty": -1.0,
        "fixed_penalty": -30,
        "moving_penalty": -50,
        "seed_policy": "ep",
        "obstacle_tick": 4
    },
    "medium": {
        "num_fixed": 15,
        "num_moving": 6,
        "step_penalty": -1.0,
        "fixed_penalty": -30,
        "moving_penalty": -50,
        "seed_policy": "ep",
        "obstacle_tick": 2
    },
    "hard": {
        "num_fixed": 20,
        "num_moving": 8,
        "step_penalty": -1.0,
        "fixed_penalty": -30,
        "moving_penalty": -50,
        "seed_policy": "ep",
        "obstacle_tick": 1
    }
}

class Env(tk.Tk):
    def __init__(self, difficulty="hard", seed=1, render_speed=0.1, max_episode_steps=600):
        """환경 클래스 초기화"""
        super(Env, self).__init__()
        assert difficulty in DIFF_PRESETS, f"unknown difficulty: {difficulty}"
        self.max_episode_steps = max_episode_steps
        self.difficulty = difficulty
        self.cfg_diff = DIFF_PRESETS[difficulty]
        self.title("Autonomous Ship")
        np.random.seed(seed)
        self.render_speed = render_speed
        self.action_space = ['u', 'd', 'l', 'r']  # 상하좌우 행동
        self.action_size = len(self.action_space)  # 4개 행동
        
        # 창 크기를 20x20 그리드에 맞춰 조정
        self.geometry('{0}x{1}'.format(WIDTH * UNIT, HEIGHT * UNIT + 50))

        # 장애물 설정
        self.moving_obstacles = []  # 이동 장애물 리스트
        self.fixed_obstacles = []   # 고정 장애물 리스트
        self.moving_directions = []  # 이동 장애물의 이동 방향
        self.moving_speeds = []      # 이동 장애물의 속도 범위
        self.step_counter = 0
        self.episode_counter = 0
        self.collision_count = 0
        self.penalty_schedule = {
            "kind": "linear",
            "k": 0.02,
            "max_mult": 3.0,
            "base": 1.0,
            "gamma": 1.02
        }

        self.moving_init = []
        self.dirs_init = []

        self.shapes = self.load_images()
        self.canvas = self._build_canvas()
        self.texts = []

        # 장애물 초기화
        self._init_obstacles()

    def load_images(self):
        return None, None, None

    def _build_canvas(self):
        """캔버스 구축 및 그리드 생성"""
        canvas = tk.Canvas(self, bg='white', height=HEIGHT * UNIT, width=WIDTH * UNIT)

        # 그리드 라인 생성 (세로선)
        for c in range(0, WIDTH * UNIT, UNIT):
            x0, y0, x1, y1 = c, 0, c, HEIGHT * UNIT
            canvas.create_line(x0, y0, x1, y1, fill='lightgray')

        # 그리드 라인 생성 (가로선)
        for r in range(0, HEIGHT * UNIT, UNIT):
            x0, y0, x1, y1 = 0, r, WIDTH * UNIT, r
            canvas.create_line(x0, y0, x1, y1, fill='lightgray')

        # 에이전트 생성 (시작 위치: 왼쪽 상단 [0,0])
        agent_x, agent_y = UNIT // 2, UNIT // 2
        self.rectangle = canvas.create_rectangle(
            agent_x - 10, agent_y - 10, agent_x + 10, agent_y + 10,
            fill='red', outline='darkred', width=2
        )

        # 목표 지점 생성 (오른쪽 하단 [19,19])
        goal_x, goal_y = WIDTH * UNIT - UNIT // 2, HEIGHT * UNIT - UNIT // 2
        self.circle = canvas.create_oval(
            goal_x - 12, goal_y - 12, goal_x + 12, goal_y + 12,
            fill='gold', outline='orange', width=2
        )
        canvas.pack()
        return canvas

    def _dist_to_goal(self, x, y):
        gx, gy = (WIDTH - 1), (HEIGHT - 1)
        return abs(gx - x) + abs(gy - y)

    def _phi(self, x, y):
        return -SHAPING_ALPHA * self._dist_to_goal(x, y)

    def _init_obstacles(self):
        """장애물들 초기화"""
        n_fixed = self.cfg_diff["num_fixed"]
        n_moving = self.cfg_diff["num_moving"]

        # 고정 장애물 생성
        fixed_positions = set()
        # 시작점 (0,0)과 목표점 (19,19) 주변은 피하면서 고정 장애물 배치
        while len(fixed_positions) < n_fixed:
            x = np.random.randint(2, WIDTH - 2)  # 가장자리 피하기
            y = np.random.randint(2, HEIGHT - 2)

            # 시작점과 목표점 근처는 피하기
            if (x < 3 and y < 3) or (x > WIDTH - 4 and y > HEIGHT - 4):
                continue

            fixed_positions.add((x, y))

        # 고정 장애물을 캔버스에 그리기
        for x, y in fixed_positions:
            pixel_x = x * UNIT + UNIT // 2
            pixel_y = y * UNIT + UNIT // 2
            obstacle = self.canvas.create_rectangle(
                pixel_x - 12, pixel_y - 12, pixel_x + 12, pixel_y + 12,
                fill='gray', outline='black', width=1
            )
            self.fixed_obstacles.append(((x, y), obstacle))

        # 이동 장애물 생성
        moving_positions = set()

        while len(moving_positions) < n_moving:
            x = np.random.randint(1, WIDTH - 1)
            y = np.random.randint(1, HEIGHT - 1)

            # 시작점, 목표점, 고정 장애물과 겹치지 않게
            if ((x, y) not in fixed_positions and
                (x, y) != (0, 0) and (x, y) != (19, 19) and
                not (x < 2 and y < 2) and not (x > WIDTH - 3 and y > HEIGHT - 3)):
                moving_positions.add((x, y))

        # 이동 장애물을 캔버스에 그리기
        for x, y in moving_positions:
            pixel_x = x * UNIT + UNIT // 2
            pixel_y = y * UNIT + UNIT // 2
            obstacle = self.canvas.create_oval(
                pixel_x - 10, pixel_y - 10, pixel_x + 10, pixel_y + 10,
                fill='purple', outline='darkviolet', width=2
            )

            # 랜덤한 이동 방향 설정
            direction = np.random.randint(0, 4)  # 0:상, 1:하, 2:좌, 3:우
            speed = 1

            self.moving_obstacles.append(((x, y), obstacle))
            self.moving_init.append(((x, y), obstacle))
            self.moving_directions.append(direction)
            self.dirs_init.append(direction)
            self.moving_speeds.append(speed)

    def _penalty_mult(self):
        ep = max(1, self.episode_counter)
        cfg = self.penalty_schedule
        if cfg["kind"] == "linear":
            mult = 1.0 + cfg["k"] * (ep - 1)
        elif cfg["kind"] == "exp":
            mult = cfg["base"] * (cfg["gamma"] ** (ep - 1))
        else:
            mult = 1.0
        return min(mult, cfg["max_mult"])

    def _clear_obstacles(self):
        for _, oid in self.fixed_obstacles:
            self.canvas.delete(oid)
        for _, oid in self.moving_obstacles:
            self.canvas.delete(oid)
        self.fixed_obstacles.clear()
        self.moving_obstacles.clear()
        self.moving_directions.clear()
        self.moving_speeds.clear()
        self.moving_init.clear()
        self.dirs_init.clear()

    def _reseed_obstacles(self):
        self._clear_obstacles()
        self._init_obstacles()

    def _move_obstacles(self):
        """이동 장애물들을 각각의 속도에 따라 이동"""
        for i, ((x, y), obstacle) in enumerate(self.moving_obstacles):
            speed = self.cfg_diff["obstacle_tick"]

            # 현재 스텝이 해당 장애물의 이동 주기인지 확인
            if self.step_counter % speed != 0:
                continue

            direction = self.moving_directions[i]
            new_x, new_y = x, y

            # 방향에 따른 이동 (1칸씩)
            if direction == 0:  # 상
                new_y = max(0, y - 1)
            elif direction == 2:  # 하
                new_y = min(HEIGHT - 1, y + 1)
            elif direction == 1:  # 좌
                new_x = max(0, x - 1)
            elif direction == 3:  # 우
                new_x = min(WIDTH - 1, x + 1)

            # 벽에 부딪히거나 고정 장애물에 부딪히면 방향 전환
            fixed_positions = {pos for pos, _ in self.fixed_obstacles}
            wall_collision = (new_x == x and new_y == y)  # 벽 충돌
            obstacle_collision = (new_x, new_y) in fixed_positions  # 고정 장애물 충돌
            safe_zone = (new_x < 3 and new_y < 3) or (new_x > 16 and new_y > 16)

            if wall_collision or obstacle_collision or safe_zone:
                # 방향 전환 (반대 방향)
                self.moving_directions[i] = (direction + 2) % 4
                # 새로운 방향으로 다시 이동 시도
                direction = self.moving_directions[i]
                new_x, new_y = x, y
                if direction == 0:  # 상
                    new_y = max(0, y - 1)
                elif direction == 2:  # 하
                    new_y = min(HEIGHT - 1, y + 1)
                elif direction == 1:  # 좌
                    new_x = max(0, x - 1)
                elif direction == 3:  # 우
                    new_x = min(WIDTH - 1, x + 1)

            # 여전히 이동할 수 없으면 랜덤 방향으로 변경
            if (new_x == x and new_y == y) or (new_x, new_y) in fixed_positions:
                self.moving_directions[i] = np.random.randint(0, 4)
                continue

            # 실제 이동 수행
            dx = (new_x - x) * UNIT
            dy = (new_y - y) * UNIT
            self.canvas.move(obstacle, dx, dy)
            self.moving_obstacles[i] = ((new_x, new_y), obstacle)

    def coords_to_state(self, coords):
        """픽셀 좌표를 그리드 좌표로 변환"""
        x = int((coords[0] - UNIT // 2) / UNIT)
        y = int((coords[1] - UNIT // 2) / UNIT)
        return [x, y]

    def state_to_coords(self, state):
        """그리드 좌표를 픽셀 좌표로 변환"""
        x = state[0] * UNIT + UNIT // 2
        y = state[1] * UNIT + UNIT // 2
        return [x, y]

    def reset(self):
        """환경 리셋 - 에이전트를 시작 위치로 이동하고 이동 장애물 속도 재설정"""
        self.update()
        time.sleep(0.1)

        # 스텝 카운터 초기화
        self.step_counter = 0
        self.episode_counter += 1
        self.collision_count = 0

        policy = self.cfg_diff.get("seed_policy")
        if policy == "fixed":
            # 초기화 시 저장해둔 초기 상태로 복원(방향/속도만 고정 유지)
            self.moving_obstacles = self.moving_init
            self.moving_directions = self.dirs_init
        elif policy == "slow":
            if self.episode_counter % 5 == 0:
                self._reseed_obstacles()
            else:
                for i in range(len(self.moving_speeds)):
                    self.moving_speeds[i] = 1
                    self.moving_directions[i] = np.random.randint(0, 4)
        elif policy == "ep":
            self._reseed_obstacles()
        else:
            # 기본: 위치는 유지, 방향/속도만 랜덤
            for i in range(len(self.moving_speeds)):
                self.moving_speeds[i] = 1
                self.moving_directions[i] = np.random.randint(0, 4)

        # 에이전트를 시작 위치 [0,0]으로 이동
        current_coords = self.canvas.coords(self.rectangle)
        start_x, start_y = UNIT // 2, UNIT // 2

        # 현재 위치에서 시작 위치로 이동할 거리 계산
        dx = start_x - (current_coords[0] + current_coords[2]) / 2
        dy = start_y - (current_coords[1] + current_coords[3]) / 2

        self.canvas.move(self.rectangle, dx, dy)
        self.render()
        return [0, 0]  # 시작 상태 [0,0] 반환

    def step(self, action):
        """행동 실행"""
        self.step_counter += 1
        self.render()

        # 이동 장애물들 먼저 이동 (각각의 속도에 따라)
        self._move_obstacles()

        # 현재 에이전트 위치 가져오기
        coords = self.canvas.coords(self.rectangle)
        current_x = (coords[0] + coords[2]) / 2
        current_y = (coords[1] + coords[3]) / 2

        # 현재 그리드 위치
        grid_x = int((current_x - UNIT // 2) / UNIT)
        grid_y = int((current_y - UNIT // 2) / UNIT)

        phi_s = self._phi(grid_x, grid_y)

        # 행동에 따른 새로운 위치 계산
        new_grid_x, new_grid_y = grid_x, grid_y

        if action == 0:  # 상
            new_grid_y = max(0, grid_y - 1)
        elif action == 1:  # 하
            new_grid_y = min(HEIGHT - 1, grid_y + 1)
        elif action == 2:  # 좌
            new_grid_x = max(0, grid_x - 1)
        elif action == 3:  # 우
            new_grid_x = min(WIDTH - 1, grid_x + 1)

        # 충돌 검사
        collision = False

        # 고정 장애물과 충돌 검사
        for (obs_x, obs_y), _ in self.fixed_obstacles:
            if new_grid_x == obs_x and new_grid_y == obs_y:
                collision = True
                break

        # 이동 장애물과 충돌 검사
        if not collision:
            for (obs_x, obs_y), _ in self.moving_obstacles:
                if new_grid_x == obs_x and new_grid_y == obs_y:
                    collision = True
                    break

        # 충돌이 없으면 이동
        if not collision:
            dx = (new_grid_x - grid_x) * UNIT
            dy = (new_grid_y - grid_y) * UNIT
            self.canvas.move(self.rectangle, dx, dy)
            grid_x, grid_y = new_grid_x, new_grid_y

        if collision:
            self.collision_count += 1
            # 에이전트를 가장 위로 올리기
            self.canvas.tag_raise(self.rectangle)

        # 보상 계산
        reward = 0
        done = False

        # 목표 도달 검사
        if grid_x == WIDTH - 1 and grid_y == HEIGHT - 1:
            reward = 100
            done = True
        elif collision:
            mult = self._penalty_mult()
            # 이동 장애물 충돌인지, 고정 장애물 충돌인지 판정
            collided_with_moving = any((grid_x == ox and grid_y == oy) for (ox, oy), _ in self.moving_obstacles)
            if collided_with_moving:
                reward = mult * self.cfg_diff["moving_penalty"]
            else:
                reward = mult * self.cfg_diff["fixed_penalty"]
        else:
            reward = -1

        next_state = [grid_x, grid_y]
        phi_sp = self._phi(next_state[0], next_state[1])
        shaping = GAMMA * phi_sp - phi_s
        reward += shaping

        if not done and self.max_episode_steps is not None:
            if self.step_counter >= self.max_episode_steps:
                done = True

        return next_state, reward, done

    def render(self):
        """화면 업데이트"""
        time.sleep(self.render_speed)
        self.update()

# 테스트 실행 예제
def run_random_policy(env, delay_ms=100):
    """랜덤 액션으로 step()을 반복 호출하는 테스트 루프"""
    def step_once():
        action = np.random.randint(0, env.action_size)
        next_state, reward, done = env.step(action)
        if done:
            print(f"[episode {env.episode_counter}] done -> state={next_state}, reward={reward:.2f}, collisions={env.collision_count}")
            env.reset()
        env.after(delay_ms, step_once)
    env.after(delay_ms, step_once)


if __name__ == "__main__":
    # 환경 생성
    env = Env()
    env.reset()

    # 랜덤 정책으로 테스트 루프 실행
    run_random_policy(env)

    # 환경 실행
    env.mainloop()