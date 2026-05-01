#this code implements the masked AE
#claude was used to fill in details of some functions (tagged if used).
import torch as torch
import torch.nn as nn 

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Standard AE: 
class AE(nn.Module):
    def __init__(self,nambient = 28*28, nlatent = 64, nhidden = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(nambient, nhidden),
            nn.Tanh(),
            nn.Linear(nhidden, nlatent)
        )
        self.decoder = nn.Sequential(
            nn.Linear(nlatent, nhidden),
            nn.Tanh(),
            nn.Linear(nhidden, nambient),
            nn.Sigmoid() #assume data are normalized
        )
        
        #mask (enforce sparsity on w)
        self.w = nn.Parameter(0.01*torch.randn(nlatent))
        
    def forward(self, x):
        z = self.encoder(x)
        #normalzie output
        #z = z/(z.norm(dim=1, keepdim=True))
        #apply mask
        z = z*self.w #apply mask
        x_hat = self.decoder(z)
        return x_hat, z
    

        

class MAEestimatorX():

    def __init__(self, X, nlatent=64, nhidden=128, nambient = 28*28, lambdas=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2], lr=1e-3, epochs=5, threshold=1e-2, batch_size=128):

        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()

        self.nhidden = nhidden
        self.nlatent = nlatent
        self.lambdas = lambdas
        self.lr = lr
        self.epochs = epochs
        self.threshold = threshold
        self.nambient = nambient #this is needed to instantiate the autoencoder. 

        ds = TensorDataset(X)
        
        #train and test are same!! -- this is intentional
        self.train_loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        self.results = []

    #evaluate autoencoder on teh dataset with imposed sparsity: here we enact exact zeros in w.
    #Claude helped with this code
    def evaluate_full(self, model):
        model.eval()
        total_recon = 0

        threshold = self.threshold
        with torch.no_grad():
            w_thresh = model.w.data.clone()
            w_thresh[w_thresh.abs() < threshold] = 0.0
            model.w.data = w_thresh
            for (x,) in self.test_loader:
                x = x.to(device)
                x_hat, _ = model(x)
                recon = F.mse_loss(x_hat, x.view(x.size(0), -1), reduction='mean')
                total_recon += recon.item()

        total_recon/=len(self.test_loader.dataset)

        w = model.w.detach().cpu()
        active = (w.abs() > 0).sum().item()

        return total_recon, active
    
    #train over a variety of lambdas, report MSE.  Claude helped with this code
    def sweep_lambdas(self):
        epochs = self.epochs
        for lambda_w in self.lambdas:
            print(f"\nLAMBDA = {lambda_w}")

            model = AE(nambient=self.nambient, nlatent=self.nlatent).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

            #training loop for each AE
            for epoch in range(epochs):
                model.train()
                total_loss = 0

                for (x,) in self.train_loader:
                    x = x.to(device)

                    optimizer.zero_grad()
                    x_hat, z = model(x)

                    recon_loss = F.mse_loss(x_hat, x.view(x.size(0), -1), reduction='mean')
                    sparsity_loss = torch.norm(model.w, 1)
                    
                    ##|| d(e(x)) - x ||_2^2 + \lambda ||w||_1
                    loss = recon_loss + lambda_w*sparsity_loss
                    
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()

                print(f"Epoch {epoch+1}: loss = {total_loss/len(self.train_loader):.4f}")

            recon, active = self.evaluate_full(model)
            self.results.append((lambda_w, recon, active))
            #print(model.w)

            print(f"lambda: {lambda_w:.5f} | recon: {recon:.6f} | dim: {active}")


        return self.results



#plotting code (CLAUDE generated)
def plot_results(results, save_path=None, true_dim=None):
    sorted_results = sorted(results, key=lambda x: x[2])
    _, recons, dims = zip(*sorted_results)

    plt.figure()
    plt.plot(dims, recons, marker='o')
    plt.xlabel("Active latent dimensions")
    plt.ylabel("Reconstruction error")
    title = "MSE v. Active Dimension"
    if true_dim is not None:
        title += f" (true dim={true_dim})"
    plt.title(title)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


#rudimentary estimate--find the dimension such that the drop off gives hte largest descrease in MSE.  
#this was implemented using LLM, but logic is straightfoward in how this is computed. 
##NOTE: FOR ACTUAL ESTIMATE, one should look at the result and find the ELBOW, this is not a reliable approximation of that
#Caleb's code does a better implementation using KNEEDLE algorithm
def estimate_dim(results):
    sorted_results = sorted(results, key=lambda x: x[2])
    dims = [r[2] for r in sorted_results]
    recons = [r[1] for r in sorted_results]

    max_drop, elbow_dim = -1, dims[-1]
    for i in range(len(dims) - 1):
        drop = recons[i] - recons[i + 1]
        if drop > max_drop:
            max_drop = drop
            elbow_dim = dims[i + 1]

    return elbow_dim

#wrapper to perform estimation with given lambda grid
def estimate_SMAE(X,ambient_dim, true_dim = None, lambdas =[1e-3, 5e-3, 1e-2, 0.3, 0.65], epochs = 5, plot = True, plot_path = "elbow.png"):
    estimator = MAEestimatorX(
        X,
        nambient=ambient_dim,
        nlatent=40, #64
        nhidden=64, #256
        lambdas=lambdas,
        lr=1e-3,
        epochs=epochs
    )
    
    if plot:
        results = estimator.sweep_lambdas()
        plot_results(results, save_path=plot_path, true_dim=true_dim)
        
        
    #get estimate from results: here we take it to be the point that has the largest drop off in values
    estimate = estimate_dim(results)
    return estimate, results
    
    
        
if __name__ == "__main__":
    
    #test run
    X = np.load("MNIST_data/MNIST_5000_0_2.npy")

    lambdas = [1e-3, 2e-3, 5e-3, 7.5e-3, 1e-2, 0.3]

    estimate, results = estimate_SMAE(X, lambdas = lambdas, plot_path = "MNIST_5000_0_2_elbow.png", epochs = 5)
    print(results)
    
    print("ESTIMATE")
    print(estimate)



