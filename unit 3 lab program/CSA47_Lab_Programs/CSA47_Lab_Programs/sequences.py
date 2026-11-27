import numpy as np
import torch
from torch import nn
from common import reset, split, fit

class SimpleRNN(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.recurrent=nn.RNN(1,24,batch_first=True,nonlinearity='tanh')
        self.readout=nn.Linear(24,outputs)
    def forward(self,x):
        _,hidden=self.recurrent(x)
        return self.readout(hidden[-1])

def exp47(args):
    rng=reset()
    n,t=800,16
    y=np.tile([0,1],n//2)
    offsets=rng.normal(0,.5,(n,1))
    trend=(2*y[:,None]-1)*np.sin(np.linspace(0,2*np.pi,t))[None,:]
    x=offsets+trend+rng.normal(0,.25,(n,t))
    print('Synthetic sensor data. Class 0: negative excursion first. Class 1: positive excursion first.')
    train,test=split(x[:,:,None],y)
    model=SimpleRNN(2)
    fit(model,train,test,args,lr=.01)
    model.eval()
    with torch.inference_mode():
        reversed_test=torch.tensor(test[0][:,::-1].copy(),dtype=torch.float32)
        p=model(reversed_test).argmax(1).numpy()
    print('Reversal swaps the order of excursions. Reversed-sequence accuracy:',
          np.mean(p==1-test[1]))

def exp48(args):
    import matplotlib.pyplot as plt
    rng=reset()
    if args.series:
        temp=np.loadtxt(args.series,delimiter=',',ndmin=1)
        if temp.ndim!=1 or len(temp)<60 or not np.isfinite(temp).all():
            raise SystemExit('Supply at least 60 finite daily values in one CSV column, with no header.')
    else:
        t=np.arange(730)
        temp=27+4*np.sin(2*np.pi*t/365)+1.2*np.cos(2*np.pi*t/30)+rng.normal(0,.45,len(t))
        print('Synthetic daily temperature series.')
    t=len(temp)
    cutoff=int(.8*t)
    mean,sd=temp[:cutoff].mean(),max(temp[:cutoff].std(),1e-8)
    z=(temp-mean)/sd
    n=14
    window=np.lib.stride_tricks.sliding_window_view(z,n+1)
    x,y=window[:,:n,None].copy(),window[:,n].copy()
    boundary=cutoff-n
    print(f'Chronological split: {boundary} training targets, {len(y)-boundary} test targets.')
    model=SimpleRNN(1)
    pred,_=fit(model,(x[:boundary],y[:boundary]),(x[boundary:],y[boundary:]),args,nn.MSELoss())
    pred=pred*sd+mean
    print('Test RMSE:',np.sqrt(np.mean((pred-temp[cutoff:])**2)),
          'Persistence RMSE:',np.sqrt(np.mean((temp[cutoff-1:-1]-temp[cutoff:])**2)))
    model.eval()
    with torch.inference_mode():
        future=model(torch.tensor(z[-n:][None,:,None],dtype=torch.float32)).item()*sd+mean
    print('Next temperature forecast:',future)
    plt.plot(np.arange(cutoff,t),temp[cutoff:],label='Actual')
    plt.plot(np.arange(cutoff,t),pred,label='Forecast')
    plt.xlabel('Day'); plt.ylabel('Temperature'); plt.legend()
    plt.tight_layout(); plt.savefig(args.output/'exp48_forecast.png'); plt.close()
