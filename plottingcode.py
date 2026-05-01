##This code will load the .json files and plot them:
#Claude was used significantly to quickly plot results
import json
import matplotlib.pyplot as plt
import numpy as np

#dim v estimate study
dim_FILES = {
    "Sphere":           "sphere_results.json",
    "Torus":            "torous_results.json",
    "MNIST (clean)":    "mnist_results.json",
}

def load(path):
    with open(path) as f:
        return json.load(f)

def plot_dim_dataset(name, data, ax):
    dims = data["dims"]
    for estimator, estimates in data["results"].items():
        ax.plot(dims, estimates, marker='o', label=estimator)
    ax.plot(dims, dims, 'k--', label='true dim')
    ax.plot(dims, dims, 'k*', markersize=10)
    ax.set_title(name)
    ax.set_xlabel("True dimension")
    ax.set_ylabel("Estimated dimension")
    ax.legend(fontsize=7)

ncols = 3
nrows = int(np.ceil(len(dim_FILES) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
axes = axes.flatten()

for ax, (name, path) in zip(axes, dim_FILES.items()):
    data = load(path)
    plot_dim_dataset(name, data, ax)

for ax in axes[len(dim_FILES):]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig("estimator_comparison.png", bbox_inches="tight")
plt.show()


#code to plot the noise experiments
noise_FILES = [
    ("MNIST noisy (fine)",   "mnist_results_noisy_fine.json", "nls",      "Noise level"),
    ("MNIST noisy (coarse)", "mnist_results_noisy_coarse.json",   "nls",      "Noise level"),
]

ds_FILE = ("MNIST varied datasize size", "mnist_results_varied_ds.json", "ds_sizes", "Dataset size")

def plot_noise_dataset(name, data, xkey, xlabel, ax):
    xs = data[xkey]
    for estimator, estimates in data["results"].items():
        ax.plot(xs, estimates, marker='o', label=estimator)
    ax.axhline(5, color='k', linestyle='--', label='true dim')
    ax.set_title(name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Estimated dimension")
    ax.legend(fontsize=7)

fig2, axes2 = plt.subplots(1, len(noise_FILES), figsize=(5 * len(noise_FILES), 4))

for ax, (name, path, xkey, xlabel) in zip(axes2, noise_FILES):
    data = load(path)
    plot_noise_dataset(name, data, xkey, xlabel, ax)

plt.tight_layout()
plt.savefig("noise_comparison.png", bbox_inches="tight")
plt.show()

#dataset comparison
name, path, xkey, xlabel = ds_FILE
fig3, ax3 = plt.subplots(figsize=(6, 4))
plot_noise_dataset(name, load(path), xkey, xlabel, ax3)
plt.tight_layout()
plt.savefig("ds_size_comparison.png", bbox_inches="tight")
plt.show()

#runtime versus datasize (claude generated)
rt_data = load("mnist_results_runtime.json")
fig4, ax4 = plt.subplots(figsize=(6, 4))
ds_sizes = rt_data["ds_sizes"]
for estimator, times in rt_data["runtimes"].items():
    ax4.plot(ds_sizes, times, marker='o', label=estimator)
ax4.set_title("Runtime vs. Dataset Size")
ax4.set_xlabel("Dataset size")
ax4.set_ylabel("Runtime (s)")
ax4.legend(fontsize=7)
plt.tight_layout()
plt.savefig("runtime_comparison.png", bbox_inches="tight")
plt.show()

#estimate vs ambient dimension (claude generated)
amb_data = load("dim_v_ambient_results.json")
fig5, ax5 = plt.subplots(figsize=(6, 4))
ambient_dims = amb_data["ambient_dims"]
for estimator, estimates in amb_data["results"].items():
    ax5.plot(ambient_dims, estimates, marker='o', label=estimator)
ax5.set_title("Estimated Dimension vs. Ambient Dimension")
ax5.set_xlabel("Ambient dimension")
ax5.set_ylabel("Estimated dimension")
ax5.legend(fontsize=7)
plt.tight_layout()
plt.savefig("ambient_dim_comparison.png", bbox_inches="tight")
plt.show()