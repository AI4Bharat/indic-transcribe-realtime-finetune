"""Pure-Python fake tensor for CPU tests (no torch/numpy): supports what averaging uses."""


class PyTensor:
    def __init__(self, values, shape=None, dtype="torch.float32"):
        self.values = [float(v) for v in values]
        self.shape = tuple(shape) if shape is not None else (len(self.values),)
        self.dtype = dtype

    def float(self):
        return PyTensor(self.values, self.shape, "torch.float32")

    def __add__(self, o):
        return PyTensor([a + b for a, b in zip(self.values, o.values)], self.shape, self.dtype)

    def __truediv__(self, n):
        return PyTensor([a / n for a in self.values], self.shape, self.dtype)
