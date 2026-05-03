import numpy as np

#sample points in Rd unit sphere
RANDOM_STATE = 0
def sample_sphere(d, n, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    X = rng.normal(size=(n, d+1)) #dimension is one greater, since we only sample "shell"
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X/(norms + 1e-12)

#simple d-dimensional torus
#implemented with help of LLM
def sample_torus(d, n, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    
    #randomly sample angles
    angles = rng.uniform(0, 2 * np.pi, size=(n, d))
    
    coords = []
    #embed in 2*d space
    for j in range(d):
        coords.append(np.cos(angles[:, j]))
        coords.append(np.sin(angles[:, j]))
    
    return np.vstack(coords).T  

#this method embeds the data set X in a D dimensional space using a linear transform
#Here, a random matrix A is generated, and Q is used to generate an orthornormal basis for this space, which is applied to the data
def embed_via_random_orthonormal(X, D, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    A = rng.normal(size=(D, d))
    Q, _ = np.linalg.qr(A)
    return X @ Q.T

#function to add noise to dataset
def add_noise(X, sigma, random_state=RANDOM_STATE):
    if sigma is None: #Experiments with no noise
        return X
    rng = np.random.default_rng(random_state)
    noise = rng.normal(scale=sigma, size=X.shape)
    return X + noise
