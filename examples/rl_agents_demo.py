import os
import time
import math
import traceback
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from collections import deque, namedtuple

# 같은 examples/ 폴더의 그리드월드 환경 (gridworld_env_demo.py)
from gridworld_env_demo import Env, WIDTH, HEIGHT

# ==================== 공통 설정 ====================
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
np.set_printoptions(suppress=True)

# ==================== 유틸 ====================
Transition = namedtuple("Transition", ["s", "a", "r", "s2", "done"])  # DQN 리플레이 버퍼용

# ==================== 모델들 ====================
class QNet(Model):
    def __init__(self, action_size):
        super().__init__()
        self.fc1 = Dense(256, activation='relu')
        self.fc2 = Dense(128, activation='relu')
        self.out = Dense(action_size, activation=None)

    def call(self, x, training=False):
        x = self.fc1(x)
        x = self.fc2(x)
        return self.out(x)


class ActorCritic(Model):
    def __init__(self, action_size):
        super().__init__()
        self.fc1 = Dense(256, activation='relu')
        self.fc2 = Dense(128, activation='relu')
        self.pi = Dense(action_size, activation=None)  # logits
        self.v = Dense(1, activation=None)

    def call(self, x, training=False):
        x = self.fc1(x)
        x = self.fc2(x)
        return self.pi(x), self.v(x)

# ==================== 에이전트: Deep SARSA ====================
class AgentSARSA:
    def __init__(self, state_size, action_size, lr=3e-4, gamma=0.98):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma

        self.epsilon_start = 1.0
        self.epsilon_final = 0.10
        self.epsilon_decay_episodes = 40
        self.epsilon = self.epsilon_start

        self.model = QNet(action_size)
        self.loss_fn = Huber(delta=1.0)
        self.optimizer = Adam(learning_rate=lr, clipnorm=5.0)

        dummy = tf.zeros((1, state_size), dtype=tf.float32)
        _ = self.model(dummy, training=False)

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=[None, None], dtype=tf.float32),
                tf.TensorSpec(shape=(), dtype=tf.int32),
                tf.TensorSpec(shape=(), dtype=tf.float32),
            ],
            reduce_retracing=True,
        )
        def _train_step_fn(state, action, target):
            with tf.GradientTape() as tape:
                q = self.model(state, training=True)[0]
                q_a = tf.gather(q, action)
                loss = self.loss_fn(tf.reshape(target, (1,)), tf.reshape(q_a, (1,)))
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            return loss

        self._train_step = _train_step_fn

    def select_action(self, state):  # state: (1, state_size)
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_size)
        s_t = tf.convert_to_tensor(state, dtype=tf.float32)
        q = self.model(s_t, training=False)[0].numpy()
        return int(np.argmax(q))

    def train_step(self, s, a, r, s2, a2, done):
        s = tf.convert_to_tensor(s, dtype=tf.float32)
        s2 = tf.convert_to_tensor(s2, dtype=tf.float32)
        a = tf.convert_to_tensor(a, dtype=tf.int32)
        if done:
            tgt = tf.convert_to_tensor(r, dtype=tf.float32)
        else:
            q_next = self.model(s2, training=False)[0][a2]
            tgt = tf.convert_to_tensor(r, dtype=tf.float32) + self.gamma * tf.cast(q_next, tf.float32)
        loss = self._train_step(s, a, tgt)
        return float(loss.numpy())

    def decay_eps(self, episode_idx):
        t = min(episode_idx / max(1, self.epsilon_decay_episodes), 1.0)
        cosine_w = 0.5 * (1 + math.cos(math.pi * t))
        self.epsilon = self.epsilon_final + (self.epsilon_start - self.epsilon_final) * cosine_w
        self.epsilon = float(np.clip(self.epsilon, self.epsilon_final, self.epsilon_start))

# ==================== 에이전트: DQN (Replay + Target + Double) ====================
class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(Transition(*args))

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buf), size=batch_size, replace=False)
        batch = [self.buf[i] for i in idx]
        s = np.concatenate([b.s for b in batch], axis=0)
        a = np.array([b.a for b in batch], dtype=np.int32)
        r = np.array([b.r for b in batch], dtype=np.float32)
        s2 = np.concatenate([b.s2 for b in batch], axis=0)
        d = np.array([b.done for b in batch], dtype=np.float32)
        return s, a, r, s2, d

    def __len__(self):
        return len(self.buf)


class AgentDQN:
    def __init__(self, state_size, action_size, lr=3e-4, gamma=0.99,
                 buffer_size=100_000, batch_size=64, target_update=500, double=True):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.double = double

        self.epsilon_start = 1.0
        self.epsilon_final = 0.05
        self.epsilon_decay_steps = 20_000
        self.epsilon = self.epsilon_start
        self.total_steps = 0

        self.q = QNet(action_size)
        self.q_target = QNet(action_size)
        self.optimizer = Adam(learning_rate=lr, clipnorm=5.0)
        self.loss_fn = Huber(delta=1.0)

        dummy = tf.zeros((1, state_size), dtype=tf.float32)
        _ = self.q(dummy, training=False)
        _ = self.q_target(dummy, training=False)
        self.q_target.set_weights(self.q.get_weights())

        self.replay = ReplayBuffer(buffer_size)
        self.target_update = target_update

    def select_action(self, state):
        self.total_steps += 1
        eps = self._epsilon_by_frame(self.total_steps)
        self.epsilon = eps
        if np.random.rand() < eps:
            return np.random.randint(self.action_size)
        q = self.q(tf.convert_to_tensor(state, tf.float32), training=False)[0].numpy()
        return int(np.argmax(q))

    def _epsilon_by_frame(self, frame):
        frac = min(1.0, frame / self.epsilon_decay_steps)
        return self.epsilon_final + (self.epsilon_start - self.epsilon_final) * (1.0 - frac)

    @tf.function(reduce_retracing=True)
    def _train_step(self, s, a, r, s2, d):
        with tf.GradientTape() as tape:
            q = self.q(s, training=True)
            q_a = tf.gather(q, a, batch_dims=1)

            if self.double:
                next_q = self.q(s2, training=False)  # online net for argmax
                next_actions = tf.argmax(next_q, axis=1, output_type=tf.int32)
                next_q_target = self.q_target(s2, training=False)
                next_q_max = tf.gather(next_q_target, next_actions, batch_dims=1)
            else:
                next_q_max = tf.reduce_max(self.q_target(s2, training=False), axis=1)

            target = r + (1.0 - d) * self.gamma * next_q_max
            loss = tf.reduce_mean(Huber(delta=1.0)(target, q_a))
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    def train_if_ready(self):
        if len(self.replay) < self.batch_size:
            return None
        s, a, r, s2, d = self.replay.sample(self.batch_size)
        loss = self._train_step(tf.convert_to_tensor(s, tf.float32),
                                tf.convert_to_tensor(a, tf.int32),
                                tf.convert_to_tensor(r, tf.float32),
                                tf.convert_to_tensor(s2, tf.float32),
                                tf.convert_to_tensor(d, tf.float32))
        if self.total_steps % self.target_update == 0:
            self.q_target.set_weights(self.q.get_weights())
        return float(loss.numpy())

# ==================== 에이전트: A2C ====================
class AgentA2C:
    def __init__(self, state_size, action_size, lr=3e-4, gamma=0.99, entropy_coef=0.01, value_coef=0.5):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        self.model = ActorCritic(action_size)
        dummy = tf.zeros((1, state_size), dtype=tf.float32)
        _ = self.model(dummy, training=False)
        self.optimizer = Adam(learning_rate=lr, clipnorm=5.0)

    def select_action(self, state):
        logits, _ = self.model(tf.convert_to_tensor(state, tf.float32), training=False)
        probs = tf.nn.softmax(logits[0]).numpy()
        return int(np.random.choice(self.action_size, p=probs))

    def _compute_returns(self, rewards, dones, last_v, gamma):
        G = []
        g = float(last_v)
        for r, d in zip(reversed(rewards), reversed(dones)):
            g = r + gamma * g * (1.0 - d)
            G.append(g)
        return list(reversed(G))

    def update(self, states, actions, rewards, dones):
        # states: [T, state_size], actions: [T]
        s = tf.convert_to_tensor(np.array(states), dtype=np.float32)
        a = tf.convert_to_tensor(np.array(actions), dtype=np.int32)
        r = np.array(rewards, dtype=np.float32)
        d = np.array(dones, dtype=np.float32)

        # bootstrap from last state value
        last_state = tf.convert_to_tensor(states[-1][None, :], tf.float32)
        _, last_v = self.model(last_state, training=False)
        last_v = float(last_v.numpy()[0, 0])
        returns = np.array(self._compute_returns(r, d, last_v, self.gamma), dtype=np.float32)

        with tf.GradientTape() as tape:
            logits, values = self.model(s, training=True)
            values = tf.squeeze(values, axis=1)
            adv = returns - values

            logp_all = tf.nn.log_softmax(logits)
            logp_a = tf.gather(logp_all, a, batch_dims=1)
            entropy = -tf.reduce_mean(tf.reduce_sum(tf.nn.softmax(logits) * logp_all, axis=1))

            policy_loss = -tf.reduce_mean(logp_a * tf.stop_gradient(adv))
            value_loss = tf.reduce_mean(tf.square(adv))
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return float(loss.numpy())

# ==================== 에이전트: PPO (clip) ====================
class AgentPPO:
    def __init__(self, state_size, action_size, lr=3e-4, gamma=0.99, lam=0.95,
                 clip_ratio=0.2, train_epochs=4, minibatch_size=256, entropy_coef=0.0, value_coef=0.5):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.train_epochs = train_epochs
        self.minibatch_size = minibatch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        self.model = ActorCritic(action_size)
        dummy = tf.zeros((1, state_size), dtype=tf.float32)
        _ = self.model(dummy, training=False)
        self.optimizer = Adam(learning_rate=lr, clipnorm=5.0)

    def select_action(self, state):
        logits, v = self.model(tf.convert_to_tensor(state, tf.float32), training=False)
        probs = tf.nn.softmax(logits[0]).numpy()
        a = int(np.random.choice(self.action_size, p=probs))
        logp = float(np.log(probs[a] + 1e-8))
        v = float(v.numpy()[0, 0])
        return a, logp, v

    def _gae(self, rewards, dones, values, last_v):
        T = len(rewards)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            v_next = last_v if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * v_next * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1.0 - dones[t]) * gae
            adv[t] = gae
        ret = adv + values
        return adv, ret

    def update(self, states, actions, old_logps, rewards, dones, values):
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int32)
        old_logps = np.array(old_logps, dtype=np.float32)
        rewards = np.array(rewards, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        values = np.array(values, dtype=np.float32)

        # bootstrap from last state
        last_state = tf.convert_to_tensor(states[-1][None, :], tf.float32)
        _, last_v = self.model(last_state, training=False)
        last_v = float(last_v.numpy()[0, 0])
        adv, ret = self._gae(rewards, dones, values, last_v)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        ds = states.shape[0]
        idxs = np.arange(ds)

        @tf.function(reduce_retracing=True)
        def _train_minibatch(s_mb, a_mb, oldlog_mb, adv_mb, ret_mb):
            with tf.GradientTape() as tape:
                logits, v = self.model(s_mb, training=True)
                v = tf.squeeze(v, axis=1)
                logp_all = tf.nn.log_softmax(logits)
                logp_a = tf.gather(logp_all, a_mb, batch_dims=1)
                ratio = tf.exp(logp_a - oldlog_mb)
                unclipped = ratio * adv_mb
                clipped = tf.clip_by_value(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv_mb
                pg_loss = -tf.reduce_mean(tf.minimum(unclipped, clipped))

                value_loss = tf.reduce_mean(tf.square(ret_mb - v))
                entropy = -tf.reduce_mean(tf.reduce_sum(tf.nn.softmax(logits) * logp_all, axis=1))
                loss = pg_loss + self.value_coef * value_loss - self.entropy_coef * entropy
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            return loss

        for _ in range(self.train_epochs):
            np.random.shuffle(idxs)
            for start in range(0, ds, self.minibatch_size):
                end = start + self.minibatch_size
                mb = idxs[start:end]
                _ = _train_minibatch(tf.convert_to_tensor(states[mb], tf.float32),
                                     tf.convert_to_tensor(actions[mb], tf.int32),
                                     tf.convert_to_tensor(old_logps[mb], tf.float32),
                                     tf.convert_to_tensor(adv[mb], tf.float32),
                                     tf.convert_to_tensor(ret[mb], tf.float32))

# ==================== 평가 ====================
def evaluate_policy(agent_select_action, env, state_size, episodes=10):
    """평가 시: 평균 리턴, 성공률, 평균 충돌수, 충돌 발생 비율(%) 를 반환.

    Env.step()은 (next_state, reward, done) 3-tuple만 반환하므로(info 없음),
    목표 도달 여부는 최종 그리드 좌표로, 충돌 횟수는 Env가 직접 세는
    collision_count의 에피소드 시작 대비 증가량으로 판정한다.
    """
    returns, successes = [], 0
    collisions_per_ep = []
    any_collision_cnt = 0
    for _ in range(episodes):
        s = env.reset()
        s = np.reshape(s, [1, state_size]).astype(np.float32)
        done, ep_ret = False, 0.0
        collisions_before = env.collision_count
        next_state = s[0]
        while not done:
            a = agent_select_action(s)
            next_state, r, done = env.step(a)
            s = np.reshape(next_state, [1, state_size]).astype(np.float32)
            ep_ret += r
        ep_colls = env.collision_count - collisions_before
        reached_goal = (next_state[0] == WIDTH - 1 and next_state[1] == HEIGHT - 1)
        if reached_goal:
            successes += 1
        if ep_colls > 0:
            any_collision_cnt += 1
        returns.append(ep_ret)
        collisions_per_ep.append(ep_colls)
    avg_return = float(np.mean(returns))
    success_rate = successes / episodes
    avg_collisions = float(np.mean(collisions_per_ep)) if collisions_per_ep else 0.0
    collision_rate = any_collision_cnt / episodes
    return avg_return, success_rate, avg_collisions, collision_rate

# ==================== 학습 루프 ====================
STATE_SIZE = 2  # Env의 상태는 [grid_x, grid_y]


def _reshape(state):
    return np.reshape(state, [1, STATE_SIZE]).astype(np.float32)


def train_sarsa(env, agent, episodes, log_every=10):
    for ep in range(1, episodes + 1):
        s = _reshape(env.reset())
        a = agent.select_action(s)
        done, ep_ret = False, 0.0
        while not done:
            s2_raw, r, done = env.step(a)
            s2 = _reshape(s2_raw)
            a2 = 0 if done else agent.select_action(s2)
            agent.train_step(s, a, r, s2, a2, done)
            s, a = s2, a2
            ep_ret += r
        agent.decay_eps(ep)
        if ep % log_every == 0:
            print(f"[SARSA] episode {ep}/{episodes} return={ep_ret:.1f} eps={agent.epsilon:.3f}")


def train_dqn(env, agent, episodes, log_every=10):
    for ep in range(1, episodes + 1):
        s = _reshape(env.reset())
        done, ep_ret = False, 0.0
        while not done:
            a = agent.select_action(s)
            s2_raw, r, done = env.step(a)
            s2 = _reshape(s2_raw)
            agent.replay.push(s, a, r, s2, float(done))
            agent.train_if_ready()
            s = s2
            ep_ret += r
        if ep % log_every == 0:
            print(f"[DQN] episode {ep}/{episodes} return={ep_ret:.1f} eps={agent.epsilon:.3f}")


def train_a2c(env, agent, episodes, log_every=10):
    for ep in range(1, episodes + 1):
        s = _reshape(env.reset())
        done = False
        states, actions, rewards, dones = [], [], [], []
        while not done:
            a = agent.select_action(s)
            s2_raw, r, done = env.step(a)
            states.append(s[0])
            actions.append(a)
            rewards.append(r)
            dones.append(float(done))
            s = _reshape(s2_raw)
        loss = agent.update(states, actions, rewards, dones)
        if ep % log_every == 0:
            print(f"[A2C] episode {ep}/{episodes} return={sum(rewards):.1f} loss={loss:.3f}")


def train_ppo(env, agent, episodes, log_every=10):
    for ep in range(1, episodes + 1):
        s = _reshape(env.reset())
        done = False
        states, actions, logps, rewards, dones, values = [], [], [], [], [], []
        while not done:
            a, logp, v = agent.select_action(s)
            s2_raw, r, done = env.step(a)
            states.append(s[0])
            actions.append(a)
            logps.append(logp)
            rewards.append(r)
            dones.append(float(done))
            values.append(v)
            s = _reshape(s2_raw)
        agent.update(states, actions, logps, rewards, dones, values)
        if ep % log_every == 0:
            print(f"[PPO] episode {ep}/{episodes} return={sum(rewards):.1f}")


_TRAINERS = {
    "sarsa": (AgentSARSA, train_sarsa, lambda a: a.select_action),
    "dqn": (AgentDQN, train_dqn, lambda a: a.select_action),
    "a2c": (AgentA2C, train_a2c, lambda a: a.select_action),
    "ppo": (AgentPPO, train_ppo, lambda a: (lambda s: a.select_action(s)[0])),
}


def parse_args():
    parser = argparse.ArgumentParser(description="그리드월드 환경에서 RL 에이전트 학습/평가 예제")
    parser.add_argument("--agent", choices=sorted(_TRAINERS), default="dqn")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--episodes", type=int, default=50, help="학습 에피소드 수")
    parser.add_argument("--eval-episodes", type=int, default=5, help="평가 에피소드 수")
    return parser.parse_args()


def main():
    args = parse_args()
    agent_cls, train_fn, select_action_of = _TRAINERS[args.agent]

    env = Env(difficulty=args.difficulty)
    agent = agent_cls(STATE_SIZE, env.action_size)

    try:
        print(f"=== {args.agent.upper()} 학습 시작 ({args.episodes} episodes, difficulty={args.difficulty}) ===")
        env.render_speed = 0.0  # 학습 중에는 렌더링 지연 없이 빠르게 진행
        train_fn(env, agent, args.episodes)

        print(f"=== {args.agent.upper()} 평가 ({args.eval_episodes} episodes) ===")
        env.render_speed = 0.05  # 평가 중에는 눈으로 볼 수 있게 살짝 지연
        avg_return, success_rate, avg_collisions, collision_rate = evaluate_policy(
            select_action_of(agent), env, STATE_SIZE, episodes=args.eval_episodes
        )
        print(f"avg_return={avg_return:.2f} success_rate={success_rate:.2%} "
              f"avg_collisions={avg_collisions:.2f} collision_rate={collision_rate:.2%}")
    except Exception:
        traceback.print_exc()
    finally:
        env.destroy()


if __name__ == "__main__":
    main()