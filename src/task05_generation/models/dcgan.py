"""MNIST-adapted convolutional GAN, never silently resizes to 64px."""
from torch import nn
class Generator(nn.Module):
    def __init__(self,z_dim=100):
        super().__init__();self.project=nn.Linear(z_dim,128*7*7)
        self.net=nn.Sequential(nn.BatchNorm2d(128),nn.ReLU(),nn.ConvTranspose2d(128,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.ConvTranspose2d(64,1,4,2,1),nn.Tanh())
    def forward(self,z,y=None):return self.net(self.project(z).view(-1,128,7,7))
class Discriminator(nn.Module):
    def __init__(self,input_channels=1):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(input_channels,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(64*7*7,1))
    def forward(self,x,y=None):return self.net(x).flatten()
