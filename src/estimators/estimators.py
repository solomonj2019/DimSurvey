import numpy as np
from sklearn.neighbors import NearestNeighbors

try:
    import skdim
    from skdim import id
    SKDIM_AVAILABLE = True
except Exception:
    print("NO SKDIM")
    SKDIM_AVAILABLE = False


#Levina-Bickel LME estimator--implementation based off of LLM generation, but checked carefully
def levina_bickel_mle(X, k=10):
    n, D = X.shape
    if k >= n:
        raise ValueError("k must be < n")
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(X)
    dists, _ = nn.kneighbors(X)
    dists = dists[:, 1:]
    T_k = dists[:, -1]
    logs = np.log(T_k[:, None] / dists[:, :-1])
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_local = (np.mean(logs, axis=1))
        inv_local = np.where(inv_local <= 0, np.nan, inv_local)
        d_local = 1.0 / inv_local

    return np.nanmean(d_local)

#use skdim implementations when avaliable:
def twonn_wrapper(X): #no k
    if not SKDIM_AVAILABLE:
        raise RuntimeError("SkDim not available")
    
    print("RUNING TWONN")
    estimator = id.TwoNN()
    out = estimator.fit_transform(X)
    return float(out)

def danco_wrapper(X, k = 10):
    #print(k)
    if not SKDIM_AVAILABLE:
        raise RuntimeError("SkDim not available")
    estimator = id.DANCo(k = k, D = 50) #change to X.shape[1], when wanting to do full DANCo (tempoarily reduced for faster computation).
    out = estimator.fit_transform(X)
    
    print("DANCO") #bugfix
    print(out)
    return float(out)

def mind_wrapper(X, k = 10):
    #print(k)
    print(k)
    #scikit MiND_ML Implementation:
    if not SKDIM_AVAILABLE:
        raise RuntimeError("SkDim not available")
    #add X.shape[1] as the upper bound for search
    estimator = id.MiND_ML(k=k, ver='MLi', D =  50) #X.shape[1]) #temporarily changed for rt experiment
   
    out = estimator.fit_transform(X)
    return float(out)

def lpca_wrapper(X):
    
    #no option for hyperparameters here; outside scope of writeup
    estimater = id.lPCA()
    out = estimater.fit_transform(X)
    
    return float(out)
    

def fisher_wrapper(X):
    #print("RUNNING FISHER")
    if not SKDIM_AVAILABLE:
        raise RuntimeError("SkDim not available")
    estimator = id.FisherS()
    
    out = estimator.fit_transform(X)
    return float(out)

def estimate(X, method='levina-bickel', **kwargs):

    
    methods = {
        'lpca': lpca_wrapper,
        'levina-bickel': levina_bickel_mle,
        'twonn': twonn_wrapper,
        'danco': danco_wrapper,
        'mind': mind_wrapper,
        'fisher': fisher_wrapper
    }
    if method not in methods:
        raise ValueError(f"Unknown method: {method}")
    if kwargs:
        return methods[method](X, **kwargs)
    else:
        #print("RUN WITHOUT KWARGS") #uncomment to make sure kwargs go to appropriate methdos (this should be fisher and twonn)
        #print(method)
        return methods[method](X)
