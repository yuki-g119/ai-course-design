"""Labels condition both G and D; no mismatch-negative objective added."""
import torch
from torch import nn
from .dcgan import Generator as ConvGenerator,Discriminator as ConvDiscriminator
class Generator(nn.Module):
    def __init__(self,z_dim=100,embedding_dim=16):
        super().__init__();self.embedding=nn.Embedding(10,embedding_dim);self.generator=ConvGenerator(z_dim+embedding_dim)
    def forward(self,z,y):return self.generator(torch.cat([z,self.embedding(y)],1))
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(10,28*28);self.discriminator=ConvDiscriminator(2)
    def forward(self,x,y):return self.discriminator(torch.cat([x,self.embedding(y).view(-1,1,28,28)],1))
