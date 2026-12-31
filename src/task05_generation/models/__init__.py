import torch
from torch import nn
from . import vanilla,dcgan,conditional
def build(name,z_dim=100):
    base={'dcgan_diag_fix':'dcgan','cgan_diag_fix':'cgan','cgan_mismatch':'cgan'}.get(name,name)
    module={'vanilla':vanilla,'dcgan':dcgan,'cgan':conditional}[base]
    g,d=module.Generator(z_dim),module.Discriminator()
    def init(m):
        if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)):nn.init.normal_(m.weight,0,.02)
        if isinstance(m,nn.BatchNorm2d):nn.init.normal_(m.weight,1,.02);nn.init.zeros_(m.bias)
    g.apply(init);d.apply(init)
    if name=='dcgan_diag_fix':d.net[3]=nn.Identity()
    return g,d
