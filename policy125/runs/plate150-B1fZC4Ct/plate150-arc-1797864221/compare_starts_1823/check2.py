import numpy as np,torch as t
from torch import nn
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).parent.resolve()))
from tiny import evaltiny
from pathlib import Path
from stroke import WIDTH,LAGS
ARCH='tiny'
source=Path(__file__).with_name('training.txt').read_text()
exec(source[source.index('class Tiny('):source.index('    with t.no_grad():')]+ '    return m\n')
z=dict(np.load(Path(__file__).with_name('j9u64.npz')))
model=net('cpu')
model.load_state_dict({k:t.tensor(v) for k,v in z.items()})
obs=np.random.default_rng(42).normal(size=(256,288)).astype('float32')
error=np.max(abs(model(t.tensor(obs)).detach().numpy()-evaltiny(obs,z)))
diff=abs(t.tanh(model(t.tensor(obs))[:,:6]).detach().numpy()-np.tanh(evaltiny(obs,z)[:,:6]))
print('float32 abs error, max applied action delta',error,diff.max())
double=net('cpu').double();double.load_state_dict({k:t.tensor(v,dtype=t.float64) for k,v in z.items()})
zz={k:v.astype('float64') for k,v in z.items()}
dif=np.max(abs(double(t.tensor(obs,dtype=t.float64)).detach().numpy()-evaltiny(obs,zz)))
print('double abs error',dif);assert dif<1.e-9

