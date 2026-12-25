"""Unconditional fully connected GAN, 28x28."""
from torch import nn
class Generator(nn.Module):
    def __init__(self,z_dim=100):
        super().__init__();self.net=nn.Sequential(nn.Linear(z_dim,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,784),nn.Tanh())
    def forward(self,z,y=None):return self.net(z).view(-1,1,28,28)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Flatten(),nn.Linear(784,512),nn.LeakyReLU(.2),nn.Linear(512,256),nn.LeakyReLU(.2),nn.Linear(256,1))
    def forward(self,x,y=None):return self.net(x).flatten()
