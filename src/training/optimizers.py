class SGD:

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def step(self, params, grads):
        for name in params:
            params[name][...] -= self.learning_rate * grads[name]