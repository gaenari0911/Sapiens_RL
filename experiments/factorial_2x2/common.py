from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'training/plus_550.pt'
# Per-axis transformation of the original bounded gait command.
RANGES={'fixed':(0.,0.,0.),'yaw':(0.,0.,.15),'steer':(0.,.05,.15),'all':(.10,.05,.15),'small':(.04,.02,.06)}
def mapped(cmd,limits):
    return torch.stack([.5+(2*cmd[:,0]-1)*limits[...,0],cmd[:,1]*limits[...,1]/.25,cmd[:,2]*limits[...,2]/.6],1)
def enable(sw,limits):
    def command(pos,walk):
        return torch.where(sw.active[:,None],mapped(walk,limits),walk)
    sw._corridor_commands=command

