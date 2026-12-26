# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.optim import Optimizer

class MyOptimizer(Optimizer):
    """
    Custom Tinygrad optimizer implementing Adam with bias correction.
    - Subclasses tinygrad.nn.optim.Optimizer.
    - Implements schedule_step() returning all updated tensors to realize.
    """
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-5):
        super().__init__(params, lr)
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.t = Tensor([0], requires_grad=False).contiguous()

        # First moment (mean) and second moment (variance) buffers
        self.m = [
            Tensor.zeros(*p.shape, dtype=p.dtype, requires_grad=False).contiguous()
            for p in self.params
        ]
        self.v = [
            Tensor.zeros(*p.shape, dtype=p.dtype, requires_grad=False).contiguous()
            for p in self.params
        ]

    def schedule_step(self):
        self.t.assign(self.t + 1)
        to_realize = [self.t]

        # Bias correction terms
        bc1 = 1.0 - (self.b1 ** self.t)
        bc2 = 1.0 - (self.b2 ** self.t)

        for i, p in enumerate(self.params):
            g = p.grad
            if g is None:
                continue

            # Update biased first and second moment estimates
            self.m[i].assign(self.b1 * self.m[i] + (1.0 - self.b1) * g)
            self.v[i].assign(self.b2 * self.v[i] + (1.0 - self.b2) * (g * g))

            # Compute bias-corrected moments
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2

            # Update parameter in-place using assign()
            p.assign(p.detach() - self.lr * m_hat / (v_hat.sqrt() + self.eps))

            to_realize.extend([p, self.m[i], self.v[i]])

        return to_realize