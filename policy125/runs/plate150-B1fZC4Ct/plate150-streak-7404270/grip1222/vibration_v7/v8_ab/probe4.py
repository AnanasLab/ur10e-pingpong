import sys
sys.argv=['probe','8192','96','16384','0']
exec(open('train_cuda.py').read().split("log(phase='init'")[0])
@t.no_grad()
def probe():
    world.reset(seed)
    other=World(lib,N,False); other.fixed=True;other.reset(seed)
    seen=t.zeros(N,device='cuda',dtype=t.bool)
    errors=t.zeros(N,device='cuda')
    for _ in range(260):
        action=net(world.x)[:,:6].contiguous()
        world.advance(action);other.advance(action)
        cut=(world.transition[:,3]==2)&~seen
        errors+=cut*(world.x-other.x).abs().amax(1)
        seen|=world.transition[:,3]>0
    five=(other.heights[:N//4,4]>0).sum().item()
    print('5th apexes',five,'max obs difference',errors.max().item())
    assert five>0 and errors.max()==0
    code=t.arange(3,device='cuda')
    print(gae_step(8,code,54,10,0,1))
    assert t.allclose(gae_step(8,code,54,10,0,1),t.tensor([71.818075,8,61.973],device='cuda'))
probe()
