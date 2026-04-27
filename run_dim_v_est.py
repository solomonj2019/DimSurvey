#this code serves as a backbone for how we will organize tasks, and later parallelize dimension estimate acorss all estimators
from src.estimators.estimators import estimate
from src.data.generators import sample_sphere, sample_torus, add_noise, embed_via_random_orthonormal
import matplotlib.pyplot as plt
import numpy as np
from src.data.autoencoder_dataset_generator import generate_bottle_necked_dataset, generate_smaller_datasets
import json
from torchvision import datasets, transforms #for MNIST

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

#TODO: Add code to implement the faces dataset (time permitting)
def instantiate_FACES():
    pass

#this should just plot a 2d sphere (CLAUDE GENERATED) --verify correctness of datagen
def test_sphere():
    X = instantiate_sphere(d=2, noiselevel=0.1)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=1, alpha=0.5)
    ax.set_title('2-sphere (d=2)')
    plt.tight_layout()
    plt.show()

#This plots a 2d Torous (mostly CLAUDE GENERATED)
#note this code projects the 4d torous data into 3d space to verify correctness of data gen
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

    
    
def run_noise_experiment_MNIST(methods, noise_levels, amb_dim, n = 5000, k = 10, dir = "MNIST_data"): 
    
    results = {}
    for m in methods:
        results[m] = []
        
    #load the dataset with no noise:
    filename = f"MNIST_{n}_{0}_{amb_dim}.npy"
    X = np.load(f"{dir}/{filename}")
    
    #note, there is some redundant code--we have code to generate the noisey data direclty, but this is
    #faster than regenerating them all 
    for noise_level in noise_levels:
        
        X_noised = add_noise(X, noise_level, random_state=RANDOM_STATE)
        
        for m in methods:
            est = run_estimation(m, X_noised, k=k)
            results[m].append(est)

    with open('mnist_results_noisy_2.json', 'w') as f:
        json.dump({'nls': noise_levels, 'results': results}, f, indent=2)
    
    return results
    
    
    
    

if __name__ == "__main__":
    
    #If we need to generate datsaets (should be set to false after first run)
    GENERATE_MNIST_VARIED_SIZES = True #If you need to generate MNIST of varied sizes
    GENERATE_SETS_MNIST = False #whether we need to create the MNIST datasets, or just load them; can add code to figure out automatically, but this is fine
    
    #CONFIG (which experiments to run):
    #Each experiment within the if statement has it's own set of paramters to be run--should be edited there
    RUN_DIM_V_EST_SPHERE = False #run dim v est for sphere
    RUN_DIM_V_EST_TOR = False #run dim v est for torous
    RUN_DIM_V_EST_MNIST = False #run dim v. est for MNIST Bottlenecked
    RUN_DIM_V_NOISE = False #run dimension estimate v. noise
    RUN_DIM_V_VARIED_SIZES = False #run dimension versus varied dataset sizes

    
    
    #Paramters first 3 experiments FOR THESE:
    methods = ['levina-bickel', 'danco', 'twonn', 'mind', 'fisher']
    amb_dim = 150
    dims = [2, 3, 5, 10, 15, 20, 25, 30]
    k = 5
    epochs = 100 #epochs for training the dim_bottleneck autoencoder
    n = 5000 #number of samples for the trials
    nhidden = 256 #for autoencoder
    
    if RUN_DIM_V_EST_TOR:

        dims,torous_results = run_torous_experiment(methods, amb_dim, dims, k, n=n)
        print(torous_results)
        print(dims)

        with open('torous_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': torous_results}, f, indent=2)

    if RUN_DIM_V_EST_SPHERE:

        dims,sphere_results = run_sphere_experiment(methods, amb_dim, dims, k, n=n)
        print(sphere_results)
        print(dims)

        with open('sphere_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': sphere_results}, f, indent=2)
            
    if RUN_DIM_V_EST_MNIST:

        dir = 'MNIST_data'
        noise_level = 0

        if GENERATE_SETS_MNIST:
            for d in dims:
                ds = datasets.MNIST(root='MNISTNew', train=True, download=True, transform=transforms.ToTensor())
                X = ds.data.float()/255.0
                X = X.reshape(X.shape[0], -1)
                X_orig = X[:n].numpy()
                #this will save the datasets to be loaded on the next run; noiselevel is fixed at 0
                X_hat = generate_bottle_necked_dataset(X_orig, d, noise_level=0, nHidden=nhidden, epochs=epochs)

        #load the datasets
        results = {}
        for m in methods:
            results[m] = []
            
        for d in dims:
            filename = f"MNIST_{n}_{noise_level}_{d}.npy"
            X = np.load(f"{dir}/{filename}")
            for m in methods:
                est = run_estimation(m, X, k=k)
                results[m].append(est)

        with open('mnist_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': results}, f, indent=2)
    
    
    #this experiment computes the estimate as the noise is varied
    #here we fix a dimension
    if RUN_DIM_V_NOISE:
        true_dimension = 5 #This is the lowerbound of all MNIST trials, so we know that this will bottleneck the dim
        nls = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
        run_noise_experiment_MNIST(methods, nls, true_dimension, n = 5000, k = k)
        
    #generates datasets if needed
    if GENERATE_MNIST_VARIED_SIZES:
        N = 10000 #how many samples to train on.  this shouldnt really matter as long as it is bigger
        true_dim = 5
        ds_sizes = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
        
        ds = datasets.MNIST(root='MNISTNew', train=True, download=True, transform=transforms.ToTensor())
        X = ds.data.float()/255.0
        X = X.reshape(X.shape[0], -1)
        X_orig = X[:N].numpy()
        
        generate_smaller_datasets(X_orig, true_dim, ds_sizes, nHidden = 128, epochs = 100, save_path = "MNIST_data")

        
    if RUN_DIM_V_VARIED_SIZES:
        pass


        
            
            
            
    





