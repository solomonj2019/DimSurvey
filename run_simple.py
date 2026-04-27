#this code serves as a backbone for how we will organize tasks, and later parallelize dimension estimate acorss all estimators
from src.estimators.estimators import estimate
from src.data.generators import sample_sphere, sample_torus, add_noise, embed_via_random_orthonormal
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms #for MNIST
from src.data.autoencoder_dataset_generator import generate_bottle_necked_dataset
import json
#fix for reproducibility
RANDOM_STATE = 0

def run_estimation(method, data, k = 10):
    if method not in ['levina-bickel', 'twonn', 'danco', 'mind', 'fisher']:
        print("METHOD NOT VALID")
    
    #case for KNN based methods:
    if method in ['levina-bickel', 'danco', 'mind']:
        dim_estimate = estimate(data, method = method, k = k)
        return dim_estimate
    if method in ["twonn", "fisher"]:
        dim_estimate = estimate(data, method)
        return dim_estimate
    
#this will house the code to run the SMAE estimation
def run_SMAE_estimation(data, lambdas):
    pass
            
#Code generate d-dimensional sphereical data; returned data is (n, d+1) with intrinsic dim d
def instantiate_sphere(d, n=1000, noiselevel = 0, random_state = RANDOM_STATE):
    X = sample_sphere(d, n, random_state = random_state)
    X = add_noise(X, noiselevel)
    return X

#Code to generate d-dimensional torous data--returned data is (n, 4d) with intrinsic dim d
def instantiate_torous(d, n = 1000, noiselevel = 0, random_state = RANDOM_STATE):
    X = sample_torus(d, n, random_state = random_state)
    X = add_noise(X, noiselevel)
    return X

#Instantiate MNIST Dataset (Partially CLAUDE generated)
def instantiate_MNIST(d, n=1000, noise_level = 0, random_state=RANDOM_STATE):

    ds = datasets.MNIST(root='MNISTNew', train=True, download=True, transform=transforms.ToTensor())
    X = ds.data.float()/255.0
    X = X.reshape(X.shape[0], -1)  #shape into 784 dimension
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False) #select subset of indices
    X = X[idx].numpy()
    #train the autoencoder and return the dataset:
    X = generate_bottle_necked_dataset(X, d, noise_level = noise_level, nHidden = 128, epochs = 5)
    return X

#TODO: Add code to implement the faces dataset
def instantiate_FACES():
    pass

#this should just plot a 2d sphere (CLAUDE GENERATED)
def test_sphere():
    X = instantiate_sphere(d=2, noiselevel=0.1)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=1, alpha=0.5)
    ax.set_title('2-sphere (d=2)')
    plt.tight_layout()
    plt.show()

#This plots a 2d Torous (mostly CLAUDE GENERATED)
#note this code projects the 4d torous data into 3d space
def test_torus():
    X = instantiate_torous(d=2, noiselevel=0.05)  
    print(X.shape)
    theta = np.arctan2(X[:, 1], X[:, 0])  
    phi   = np.arctan2(X[:, 3], X[:, 2])  
    R, r = 1, 1
    x = (R + r * np.cos(theta)) * np.cos(phi)
    y = (R + r * np.cos(theta)) * np.sin(phi)
    z = r * np.sin(theta)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, s=1, alpha=0.5)
    ax.set_title('2-torus (d=2)')
    plt.tight_layout()
    plt.show()
    

#run the torous experiment with no noise (estimate versus true dimension)
def run_torous_experiment(methods, amb_dim, intrinsic_dims, k=10, n = 1000):
    
    results = {}
    for m in methods:
        results[m] = []
    
    for l in intrinsic_dims:
        X = instantiate_torous(l, n = n)
        #embed in higher dimensional space of dimension amb_dim
        X = embed_via_random_orthonormal(X, amb_dim)
        for m in methods:   
            est = run_estimation(m, X, k = k)
            results[m].append(est)
            
    return intrinsic_dims, results
            

#run the sphere experimence with no noise (estimate verus true dimension)
def run_sphere_experiment(methods, amb_dim, intrinsic_dims, k=10, n = 1000):
    
    results = {}
    for m in methods:
        results[m] = []
    
    for l in intrinsic_dims:
        X = instantiate_sphere(l, n = n)
        #embed in higher dimensional space amb_dim
        X = embed_via_random_orthonormal(X, amb_dim)
        for m in methods:   
            est = run_estimation(m, X, k = k)
            results[m].append(est)
            
    return intrinsic_dims, results
            

#X = instantiate_MNIST(10, n=1000)
if __name__ == "__main__":
    
    #CONFIG (which experiments to run):
    
    RUN_DIM_V_EST_SPHERE = False #run dim v est for sphere
    RUN_DIM_V_EST_TOR = False #run dim v est for torous
    
    #METHODS FOR THESE:
    methods = ['levina-bickel', 'danco', 'twonn', 'mind', 'fisher']
    amb_dim = 150
    dims = [2, 3, 5, 10, 15, 20, 25, 30]
    k = 15
    
    
    if RUN_DIM_V_EST_TOR:

        torous_results,dims = run_torous_experiment(methods, amb_dim, dims, k, n=5000)
        print(torous_results)
        print(dims)

        with open('torous_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': torous_results}, f, indent=2)
    if RUN_DIM_V_EST_TOR:     

        sphere_results,dims = run_sphere_experiment(methods, amb_dim, dims, k, n=5000)
        print(sphere_results)
        print(dims)

        with open('sphere_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': sphere_results}, f, indent=2)
    


    # dims = [2, 3, 5, 10, 20, 50, 100]
    # n = 2000
    # k = 5

    # print(f"{'True d':>8} {'MiND estimate':>15}")
    # print("-" * 26)
    # for d in dims:
    #     X = instantiate_torous(d, n=n, noiselevel=0)
    #     X = embed_via_random_orthonormal(X, 250)
    #     print(X.shape)
    #     est = run_estimation('levina-bickel', X, k=k)
    #     print(f"{d:>8} {est:>15.2f}")


    # ds = datasets.MNIST(root='MNISTNew', train=True, download=True, transform=transforms.ToTensor())
    # X = ds.data.float() / 255.0   #normalize
    # print(X.shape)
    # X = X.reshape(X.shape[0], -1)
    # X_orig = X[:1000].numpy()
    # #train the autoencoder and return the dataset:
    # d = 5
    # X_hat = generate_bottle_necked_dataset(X_orig, d, noise_level=0, nHidden=256, epochs=10)

    # #Claude code to save example figures
    # fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    # for i in range(8):
    #     axes[0, i].imshow(X_orig[i].reshape(28, 28), cmap='gray')
    #     axes[0, i].axis('off')
    #     axes[1, i].imshow(X_hat[i].reshape(28, 28), cmap='gray')
    #     axes[1, i].axis('off')
    # axes[0, 0].set_title('Original', loc='left')
    # axes[1, 0].set_title('Reconstructed', loc='left')
    # plt.tight_layout()
    # plt.savefig('reconstruction.png')
    # plt.close()
    # print("running danco")
    # print(run_estimation('danco', X))



