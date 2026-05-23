import numpy as np

class NelderMeadOptimizer:
    def __init__(self, func, alpha=1.0, beta=0.5, gamma=2.0, max_iter=1000, tol=1e-6):
        self.func = func
        self.alpha = alpha  #отр
        self.beta = beta    #сж
        self.gamma = gamma  #раст
        self.max_iter = max_iter
        self.tol = tol
        self.history = []

    def optimize(self, x0):
        n = len(x0)
        simplex = np.zeros((n + 1, n))
        simplex[0] = x0
        
        for i in range(n):
            point = np.array(x0, dtype=float)
            point[i] = point[i] + 1.0 if point[i] != 0 else 0.00025
            simplex[i + 1] = point

        self.history = []

        for iteration in range(self.max_iter):
            #сорт
            simplex = np.array(sorted(simplex, key=lambda p: self.func(p)))
            best, good, worst = simplex[0], simplex[-2], simplex[-1]
            
            f_best, f_worst = self.func(best), self.func(worst)
            self.history.append((iteration, best.copy(), f_best))

            #проверка сходимости
            if abs(f_worst - f_best) < self.tol:
                break

            centroid = np.mean(simplex[:-1], axis=0)

            #отр
            xr = centroid + self.alpha * (centroid - worst)
            f_xr = self.func(xr)

            if self.func(best) <= f_xr < self.func(good):
                simplex[-1] = xr
                continue

            #раст
            if f_xr < self.func(best):
                xe = centroid + self.gamma * (xr - centroid)
                if self.func(xe) < f_xr:
                    simplex[-1] = xe
                else:
                    simplex[-1] = xr
                continue

            #сж
            xc = centroid + self.beta * (worst - centroid)
            if self.func(xc) < f_worst:
                simplex[-1] = xc
                continue

            #гл сж
            for i in range(1, len(simplex)):
                simplex[i] = best + 0.5 * (simplex[i] - best)

        return simplex[0], self.func(simplex[0])

