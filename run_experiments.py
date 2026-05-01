#this code serves as a backbone for how we will organize tasks, and later parallelize dimension estimate acorss all estimators
#claude used to fill in some details of functions--heavy usage is denoted in the code
from src.estimators.estimators import estimate
from src.data.generators import sample_sphere, sample_torus, add_noise, embed_via_random_orthonormal
from masked_sae_prototype import estimate_SMAE #protoype implementation
import matplotlib.pyplot as plt
import numpy as np
from src.data.autoencoder_dataset_generator import generate_bottle_necked_dataset, generate_smaller_datasets
import json
import time
from torchvision import datasets, transforms #for MNIST
from masked_ae_CALEB import masked_ae_estimate #Caleb implementation


#fix for reproducibility
RANDOM_STATE = 0

#ensure hyp params go to appropriate methods
def run_estimation(method, data, k = 10, lambdas =  [1e-3, 2e-3, 5e-3, 7.5e-3, 1e-2, 0.3], plot_path = None, true_dim = None): #old parameters for legacy implementation of SMAE
    if method not in ['levina-bickel', 'twonn', 'danco', 'mind', 'fisher', 'smae', 'lpca']:
        print("METHOD NOT VALID")
    
    #case for KNN based methods:
    if method in ['levina-bickel', 'danco', 'mind']:
        dim_estimate = estimate(data, method = method, k = k)
        return dim_estimate
    if method in ["twonn", "fisher", 'lpca']:
        dim_estimate = estimate(data, method)
        return dim_estimate
    if method in ['smae']:
        #uncomment for prototype implementation
        #amb_dim = data.shape[1]
        #est, results = estimate_SMAE(data, amb_dim, lambdas = lambdas, plot_path = plot_path, true_dim = true_dim)
        est = masked_ae_estimate(data, nlatent =  40, nhidden = 128, lambdas = lambdas, epochs = 5)
        print(est)
        return est
        
    
# #this will house the code to run the SMAE estimation
# def run_SMAE_estimation(data, lambdas):
#     pass

            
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
# def instantiate_FACES():
#     pass
#this was implemented in different file.

#this should just plot a 2d sphere (CLAUDE GENERATED) --verify correctness of datagen
def test_sphere():
    X = instantiate_sphere(d=2, noiselevel=0.1)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=1, alpha=0.5)
    ax.set_title('2-sphere (d=2)')
    plt.tight_layout()
    plt.savefig("noisysphere0.1.png")



#This plots a 2d Torous (mostly CLAUDE GENERATED)
#note this code projects the 4d torous data into 3d space to verify correctness of data gen
def test_torus():
    X = instantiate_torous(d=2, noiselevel=0.1)  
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
    plt.savefig("noisytorus0.1.png")


    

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
        
        plot_path = f"elbow_sphere_d{l}.png"

        for m in methods:
            est = run_estimation(m, X, k = k, plot_path = plot_path ) #plot path not needed for Caleb implementation
            results[m].append(est)
            
    return intrinsic_dims, results

    
def run_noise_experiment_MNIST(methods, noise_levels, true_dim, n = 5000, k = 10, dir = "MNIST_data"): 
    
    results = {}
    for m in methods:
        results[m] = []
        
    #load the dataset with no noise:
    filename = f"MNIST_{n}_{0}_{true_dim}.npy"
    X = np.load(f"{dir}/{filename}")
    
    #note, there is some redundant code--we have code to generate the noisey data direclty, but this is
    #faster than regenerating them all 
    for noise_level in noise_levels:
        
        X_noised = add_noise(X, noise_level, random_state=RANDOM_STATE)
        
        plot_path = f"mnist_noisye_d{true_dim}_nl_{noise_level}.png"
        for m in methods:
            est = run_estimation(m, X_noised, k=k, plot_path=plot_path)
            results[m].append(est)

    with open('mnist_results_noisy_2.json', 'w') as f:
        json.dump({'nls': noise_levels, 'results': results}, f, indent=2)
    
    return results
    
#assume that the datasets are already generated
def run_varied_ds_experiment_MNIST(methods, true_dim, ds_sizes, N=10000, k=10, data_dir="MNIST_data"):

    results = {}
    for m in methods:
        results[m] = []

    for ds_size in ds_sizes:
        filename = f"MNIST_{N}_ds_size_{ds_size}_{true_dim}.npy"
        X = np.load(f"{data_dir}/{filename}")
        for m in methods:
            est = run_estimation(m, X, k=k)
            results[m].append(est)

    with open('mnist_results_varied_ds.json', 'w') as f:
        json.dump({'ds_sizes': ds_sizes, 'results': results}, f, indent=2)

    return results


def run_ds_v_rt_experiment(methods, true_dim, ds_sizes, N=10000, k=10, data_dir="MNIST_data"):

    runtimes = {}
    for m in methods:
        runtimes[m] = []

    for ds_size in ds_sizes:
        filename = f"MNIST_{N}_ds_size_{ds_size}_{true_dim}.npy"
        X = np.load(f"{data_dir}/{filename}")
        for m in methods:
            t = time.time()
            run_estimation(m, X, k=k)
            rt = time.time() - t
            runtimes[m].append(rt)

    with open('mnist_results_runtime.json', 'w') as f:
        json.dump({'ds_sizes': ds_sizes, 'runtimes': runtimes}, f, indent=2)

    return runtimes

def run_dim_v_ambient(methods, ambient_dims, true_dim, N = 10000, k = 10):
    
    results = {}
    for m in methods:
        results[m] = []
        
    for ad in ambient_dims:
        X = instantiate_torous(true_dim, n = N)
        X = embed_via_random_orthonormal(X, ad)
        for m in methods:
            est = run_estimation(m, X, k = k)
            results[m].append(est)

    with open('dim_v_ambient_results.json', 'w') as f:
        json.dump({'ambient_dims': ambient_dims, 'results': results}, f, indent=2)

    return ambient_dims, results

def run_k_v_noise(methods, ks, noise_levels, N=10000, true_dim=5, data_dir="MNIST_data"):

    #results[method][k][noise_level] = estimate
    #claude to help with storing results properly
    results = {m: {k: {} for k in ks} for m in methods}

    filename = f"MNIST_{N}_{0}_{true_dim}.npy"
    X = np.load(f"{data_dir}/{filename}")

    for k in ks:
        for nl in noise_levels:
            X_noised = add_noise(X, nl, random_state=RANDOM_STATE)
            print("params")
            print(nl)
            print(k)
            for m in methods:
                est = run_estimation(m, X_noised, k=k)
                results[m][k][nl] = np.abs(true_dim - est) #put estimate error

    with open('k_v_noise_results.json', 'w') as f:
        json.dump({'ks': ks, 'noise_levels': noise_levels, 'results': results}, f, indent=2)

    return results

    
        
    


if __name__ == "__main__":
    
    #If we need to generate datsaets (should be set to false after first run)
    #claude used to help load and save data
    GENERATE_MNIST_VARIED_SIZES = False #If you need to generate MNIST of varied sizes
    GENERATE_SETS_MNIST = False #whether we need to create the MNIST datasets, or just load them; can add code to figure out automatically, but this is fine
    
    VISUALIZE_DS = False #if we want to visualzie the datasets
    
    #CONFIG (which experiments to run):
    #Each experiment within the if statement has it's own set of paramters to be run--should be edited there
    RUN_DIM_V_EST_SPHERE = False #run dim v est for sphere
    RUN_DIM_V_EST_TOR = False #run dim v est for torous
    RUN_DIM_V_EST_MNIST = False #run dim v. est for MNIST Bottlenecked
    RUN_DIM_V_NOISE = False #run dimension estimate v. noise
    RUN_DIM_V_VARIED_SIZES = False #run dimension versus varied dataset sizes
    RUN_SIZE_V_RUNTIME = False #expeirment to test the run time of each method against the dataset size
    RUN_DIM_V_AMBIENT = False #experiment to test if the dimension estimate is dependent on the ambient dimension
    RUN_DIM_V_K_NOISE = True #code to run dimension versus k with varied noise level
    
    
    
    #Paramters first 3 experiments FOR THESE:
    #methods = ['levina-bickel', 'danco', 'twonn', 'mind', 'fisher', 'smae']
    methods =  ['lpca', 'levina-bickel', 'danco', 'twonn', 'mind', 'fisher', 'smae'] 
    amb_dim = 150 #for T and S dataset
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
            plot_path = f"elbow_MNIST_d{d}.png"
            filename = f"MNIST_{n}_{noise_level}_{d}.npy"
            X = np.load(f"{dir}/{filename}")
            for m in methods:
                est = run_estimation(m, X, k=k, plot_path=plot_path, true_dim = d)
                results[m].append(est)

        with open('mnist_results.json', 'w') as f:
            json.dump({'dims': dims, 'results': results}, f, indent=2)
    
    
    #NOTE: adjust k for each experiment in the run statement!
    
    #this experiment computes the estimate as the noise is varied
    #here we fix a dimension
    if RUN_DIM_V_NOISE:
        true_dimension = 5 #This is the lowerbound of all MNIST trials, so we know that this will bottleneck the dim
        #nls = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
        nls = [0.0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.3, 0.35]
        run_noise_experiment_MNIST(methods, nls, true_dimension, n = 5000, k = 10)
        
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
        print("RUNNING VARIED DATASET SIZE")
        ds_sizes = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
        true_dim = 5
        N = 10000
        
        run_varied_ds_experiment_MNIST(methods, true_dim, ds_sizes, N=10000, k=10, data_dir="MNIST_data")

    if RUN_SIZE_V_RUNTIME:
        print("RUNNING VARIED DATASET SIZE")
        ds_sizes = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
        true_dim = 5
        N = 10000
        
        run_ds_v_rt_experiment(methods, true_dim, ds_sizes, N=10000, k=10, data_dir="MNIST_data")
        
    if RUN_DIM_V_AMBIENT: #do this on the torous dataset
        ambient_dims = [10, 20, 30, 50, 60, 70, 80]
        true_dim = 5
        N = 10000
        
        run_dim_v_ambient(methods, ambient_dims, true_dim, N = 10000, k = 10)
        
    if VISUALIZE_DS:
        test_sphere()
        test_torus()
    
    if RUN_DIM_V_K_NOISE:
        ks = [10, 20, 30, 40]
        nls = [0.01, 0.05, 0.1, 0.15]
        methods =  ['levina-bickel', 'danco', 'twonn', 'mind'] 
        run_k_v_noise(methods, ks, nls, N = 5000)
        

    
            
            
            
    





