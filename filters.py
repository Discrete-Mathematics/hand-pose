"""自适应低通滤波模块（One Euro Filter）——解决实时关键点抖动问题。

核心思想：
- 当手静止或微动（速度慢）时，降低截止频率 -> 强平滑，骨架稳如泰山；
- 当手快速移动（速度快）时，提高截止频率 -> 弱平滑，画面几乎无拖影延迟。
"""
import numpy as np


def _smoothing_factor(dt: float, cutoff: float | np.ndarray) -> float | np.ndarray:
    """将截止频率 (Hz) 换算为指数平滑系数 alpha ∈ (0, 1]，支持标量或逐关节数组。"""
    r = 2.0 * np.pi * cutoff * dt
    alpha = r / (r + 1.0)
    return float(alpha) if np.ndim(cutoff) == 0 else alpha


def _exponential_smooth(alpha: float | np.ndarray, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
    """一阶指数滑动平均：y = alpha * 当前值 + (1 - alpha) * 上一帧结果。"""
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter:
    """支持任意数组形状（如 (21, 2) 或 (21, 3)）的纯 NumPy One Euro 滤波器。

    参数说明：
    - min_cutoff: 静止时的最小截止频率（越小越稳，但太小会有轻微滞后）
    - beta:       速度响应系数（越大，挥手时跟手越快）
    - d_cutoff:   估算速度本身的低通截止频率
    """

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        """丢失目标（如手移出画面）时清空历史状态，避免重现时被旧位置拉偏。"""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None or x.shape != self._x_prev.shape:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(t)
            return x.copy()

        dt = max(float(t) - self._t_prev, 1e-4)

        # 1. 计算当前帧相对于上一帧平滑结果的速度 dx，并用 d_cutoff 平滑速度
        dx = (x - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = _exponential_smooth(a_d, dx, self._dx_prev)

        # 2. 根据平滑后的逐关节运动速度动态调整截止频率
        #    避免 19 个静止关节拉低单个活动指尖的自适应截止频率
        if x.ndim >= 2:
            speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        else:
            speed = np.abs(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed

        # 3. 用逐关节动态截止频率对坐标做最终平滑
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smooth(a, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat
