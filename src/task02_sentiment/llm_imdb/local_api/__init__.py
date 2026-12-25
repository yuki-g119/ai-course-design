"""Local inference for the frozen IMDB models."""
import os
import sys
from ..data import PRIVATE

os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(PRIVATE/'api_deps'))
