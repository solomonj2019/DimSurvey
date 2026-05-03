#This file houses code to generate a dimensionally-bottlenecked dataset using an autoencoder.
#claude used to help standardize saving format and in other referenced places
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms #for MNIST

#for reproducibility:
RANDOM_STATE = 0

#basic autoencoder to trian 
class SimpleAutoEncoder(nn.Module):

    def __init__(self, nAmbient, nHidden, nLatent):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(nAmbient, nHidden),
            nn.ReLU(),
            nn.Linear(nHidden, nLatent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(nLatent, nHidden),
            nn.ReLU(),
            nn.Linear(nHidden, nAmbient)
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
    
def train(model, X, epochs = 20, batch_size = 128, lr =  1e-3):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    ds = TensorDataset(torch.from_numpy(X.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    #Claude help with training loop
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in dl:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()*batch.size(0)
        print(f"epoch {epoch+1}/{epochs}  loss={epoch_loss/len(ds):.6f}")

    return model


def generate_bottle_necked_dataset(X, dim_bottleneck, noise_level = 0, nHidden = 128, epochs = 5, save_path = "MNIST_data"):

    ambient_dim = X.shape[1]
    autoencoder = SimpleAutoEncoder(ambient_dim, nHidden, dim_bottleneck)

    ae = train(autoencoder, X, epochs = epochs) #can add more arguments for better customization of the training, but for MNIST this is ok.

    #generate the dataset: (pass through bottleneck add noise and save) some Claude help here.
    X_tensor = torch.from_numpy(X.astype(np.float32))
    with torch.no_grad():
        Z = ae.encode(X_tensor)
        X_hat = ae.decode(Z).numpy()

        X_hat = X_hat + noise_level * np.random.randn(*X_hat.shape).astype(np.float32)

    filename = f"MNIST_{X.shape[0]}_{noise_level}_{dim_bottleneck}.npy"
    path = f"{save_path}/{filename}" if save_path else filename
    if save_path:
        os.makedirs(save_path, exist_ok=True)
    np.save(path, X_hat)
    
    model_filename = f"ae_{X.shape[0]}_{dim_bottleneck}.pt"
    model_path = f"models/{model_filename}" 
    torch.save(ae.state_dict(), model_path)

    return X_hat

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



def generate_smaller_datasets(X, dim_bottleneck, ds_sizes, nHidden = 128, epochs = 5, save_path = "MNIST_data"):

    ambient_dim = X.shape[1]
    autoencoder = SimpleAutoEncoder(ambient_dim, nHidden, dim_bottleneck)

    #train on full dataset
    ae = train(autoencoder, X, epochs = epochs) #can add more arguments for better customization of the training, but for MNIST this is ok.

    #generate the dataset: (pass through bottleneck)
    X_tensor = torch.from_numpy(X.astype(np.float32))
    with torch.no_grad():
        Z = ae.encode(X_tensor)
        X_hat = ae.decode(Z).numpy()



    for ds_size in ds_sizes:
        filename = f"MNIST_{X.shape[0]}_ds_size_{ds_size}_{dim_bottleneck}.npy"
        path = f"{save_path}/{filename}" if save_path else filename
        np.save(path, X_hat[:ds_size])

    model_filename = f"ae_{X.shape[0]}_{dim_bottleneck}.pt"
    model_path = f"models/{model_filename}"
    torch.save(ae.state_dict(), model_path)

    return X_hat