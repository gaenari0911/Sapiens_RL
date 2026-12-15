import eval90, json,sys
from common import *
from types import SimpleNamespace
from analyze_integrated_lap import analyze
arm=sys.argv[1]
i=int(sys.argv[2])
checkpoint=ROOT/arm/f'plus_{550+i}.pt'
cfg=torch.load(checkpoint,map_location='cpu',weights_only=True)['infos']['factorial']
assert cfg['arm']==arm
previous=eval90.setup_switch
def install(e):
    gate=previous(e)
    enable(e.hurdle_switch,e.last_command.new_tensor(cfg['command_range']))
    return gate
eval90.setup_switch=install
out=ROOT/arm/f'eval_{i}'
args=SimpleNamespace(checkpoint=checkpoint,runs=64,seed=2026121353,out=out/'lap',device='cuda:0')
eval90.run(args)
ref=ROOT.parent.parent/'lap/initial.pt'
def state(p):return torch.load(p,map_location='cpu',weights_only=True)
torch.testing.assert_close(state(ref),state(args.out/'initial.pt'),rtol=0,atol=0)
print('paired initial verified')
analyze(args.out)
(out/'VERIFIED').touch()

