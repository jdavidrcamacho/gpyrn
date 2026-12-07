from pathlib import Path

import matplotlib.pylab as plt
import numpy as np

from gpyrn import kernels
from gpyrn import means as mean_functions
from gpyrn import variational

plt.close("all")
plt.rcParams["figure.figsize"] = [8, 4]

time = np.linspace(0, 100, 25)
y1 = 20 * np.sin(2 * np.pi * time / 31)
rng = np.random.default_rng(42)
y1err = rng.uniform(0.1, 1.0, time.size)
output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)

data_figure = plt.figure()
plt.errorbar(time, y1, y1err, fmt="ob", markersize=7, label="y1")
plt.xlabel("Time (days)")
plt.ylabel("Measurements")
plt.grid(which="major", alpha=0.5)


gprn = variational.MeanFieldInference(1, time, y1, y1err)

nodes = [kernels.Periodic(15, 31, 0.5)]
weight = [kernels.SquaredExponential(1, 1)]
means = [mean_functions.Constant(0)]
jitter = [0.5]

elbo, m, v, _ = gprn.calculate_elbo(
    nodes, weight, means, jitter, max_iter=5000, mu="init", var="init"
)
print("ELBO =", elbo)

nodes = [kernels.Periodic(15, 31, 0.5)]
weight = [kernels.SquaredExponential(1, 100)]
means = [mean_functions.Constant(0)]
jitter = [0.5]

elbo, m, v, _ = gprn.calculate_elbo(
    nodes, weight, means, jitter, max_iter=5000, mu="init", var="init"
)
print("ELBO =", elbo)

tstar = np.linspace(time.min(), time.max(), 1000)
mean, _ = gprn.predict_from_variational_parameters(
    nodes, weight, means, jitter, tstar, m, v
)

prediction_figure = plt.figure()
plt.errorbar(time, y1, y1err, fmt="ob", markersize=7, label="data")
plt.plot(tstar, mean, "--k", linewidth=2, label="predictive")
plt.xlabel("Time (days)")
plt.ylabel("Measurements")
plt.legend(loc="upper right", facecolor="white", framealpha=1, edgecolor="black")
plt.grid(which="major", alpha=0.5)

prediction_figure.savefig(
    output_dir / "one_dataset_prediction.png", dpi=150, bbox_inches="tight"
)
plt.close(data_figure)
plt.close(prediction_figure)
