"""PART 1: matched, independent lower PPO arms using the original corridor."""
import torch
from .hurdle_gate import install_eval
from .policy import OnnxPolicy

ARMS = "ABCD"
CENTERS_M = (.05, .10, .15)
SIGMA_M = .06


class FootfallStudy:
  def __init__(self, per_arm, device, chain, gate, seed=41):
    self.paths = chain, gate
    self.n = per_arm
    rows = torch.arange(4*per_arm,device=device)
    self.arm = rows // per_arm
    self.row = rows % per_arm
    self.centers = torch.tensor(CENTERS_M,device=device)
    self.episode = torch.full_like(rows,-1)
    gen = torch.Generator(device=device).manual_seed(seed)
    # Shared reset sequence per local row, indexed by episode, not simulator time.
    self.random = torch.rand(1024,per_arm,4,device=device,generator=gen)
    self.run = torch.zeros(len(rows),2,device=device,dtype=torch.long)
    self.age = torch.full_like(self.run,999)
    self.pending = torch.zeros_like(self.run,dtype=torch.float32)
    self.plant = torch.zeros_like(self.pending)
    self.entered = torch.zeros_like(self.run,dtype=torch.bool)
    self.touchdown = torch.zeros_like(rows,dtype=torch.bool)

  def prepare(self,nav):
    chain,gate = self.paths
    nav.hurdle_switch.policy = OnnxPolicy(chain/"lower_400.onnx",nav.device,cpu_threads=1)
    install_eval(nav,nav._env_ids*0+2,gate,[16])
    ground = nav.section_rewards.feet_ground
    names = [s.primary_name for s in ground._slots if s.field_name=="found"]
    assert len(names)==2 and "left" in names[0] and "right" in names[1]

  def start(self,ids):
    self.episode[ids] += 1

  def draws(self,ids):
    return self.random[self.episode[ids].remainder(len(self.random)),self.row[ids]]

  def clear(self,ids):
    self.run[ids] = 0
    self.age[ids] = 999
    self.pending[ids] = 0.
    self.plant[ids] = 0.
    self.entered[ids] = False
    self.touchdown[ids] = False

  def compute(self, env, info, fail):
    points = env.env.sim.data.geom_xpos[:,env.foot_ids]
    gap = points[...,1]-env.origin[:,None,None,1]-env.hurdle_y[:,None,None]-env.half-env.foot_radius
    bottom = points[...,2]-env.origin[:,None,None,2]-env.foot_radius
    return self.reward(env.bar, gap, bottom, env.height, env.ground.data.found>0,
                       info["foot_contact"],info["first_clean_ground_landing"],
                       info["clean"],fail)

  def reward(self,bar,gap,bottom,height,ground,hit,clean_first,clean_bar,fail):
    # Match the recorded definition: gap at onset of the last >=2-frame
    # ground stance of the opposite foot, strictly before first entry.
    front = gap.amin(2)
    at_bar = (front<=0.) | hit
    new = at_bar & ~self.entered
    lead = ~self.entered.any(1) & (at_bar.sum(1)==1)
    opposite = (~at_bar) & lead[:,None] & (self.age<20)
    bonus = 1.5*torch.exp(-.5*((self.plant-self.centers[bar,None])/SIGMA_M).square())
    placement = (bonus*opposite).sum(1)
    floor = ground & (bottom.amin(2)<.02) & ~at_bar
    self.pending = torch.where(floor & (self.run==0),front,self.pending)
    self.run = torch.where(floor,self.run+1,0)
    self.plant = torch.where(self.run>=2,self.pending,self.plant)
    self.age = torch.where(self.run>=2,0,self.age+1)
    # At each foot's first entry score only collision points near the front edge.
    near = gap <= front[:,:,None]+.035
    margin = bottom.masked_fill(~near,torch.inf).amin(2)-height[:,None]
    clearance = (.75*(margin/.04).clamp(-1.,1.)*new).sum(1)
    self.entered |= at_bar
    landing = 2.*(clean_first & ~self.touchdown) + 3.*clean_bar
    self.touchdown |= clean_first
    return {key:torch.where((self.arm>=threshold)&~fail,value,0.)
            for key,threshold,value in (("plant",1,placement),("edge_clearance",2,clearance),
                                        ("clean_extra",3,landing))}

