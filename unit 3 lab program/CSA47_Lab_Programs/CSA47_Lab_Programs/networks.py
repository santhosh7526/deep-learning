import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_iris, load_digits, load_diabetes, load_breast_cancer, make_classification
from sklearn.metrics import classification_report, confusion_matrix
from common import reset, mlp, split, fit, compare_plot

def exp25(args):
    x = np.array([[0,0],[0,1],[1,0],[1,1]])
    # OR and AND are two hidden threshold units. XOR is OR minus AND.
    hidden = (x @ np.ones((2,2)) + [-.5,-1.5] > 0).astype(int)
    output = (hidden @ [1,-1] - .5 > 0).astype(int)
    print(np.column_stack((x,hidden,output)))
    assert output.tolist() == [0,1,1,0]

def exp26(args):
    data = load_iris()
    train, test = split(data.data,data.target,scale=True)
    reset()
    pred, _ = fit(mlp(4,[16,8],3),train,test,args,lr=.02)
    print(classification_report(test[1],pred,target_names=data.target_names,
                                labels=[0,1,2],zero_division=0))

def exp27(args):
    import matplotlib.pyplot as plt
    x=np.linspace(-6,6,401)
    for name,y in [('Sigmoid',1/(1+np.exp(-x))),('Tanh',np.tanh(x)),('ReLU',np.maximum(x,0))]:
        plt.plot(x,y,label=name)
    plt.xlabel('Input'); plt.ylabel('Activation'); plt.legend()
    plt.savefig(args.output/'exp27_activations.png'); plt.close()
    print('Sigmoid and tanh saturate at large magnitudes. ReLU is zero on the negative half and linear on the positive half.')

def exp28(args):
    rng=reset()
    x=rng.normal(size=(1200,10))
    y=(x[:,0]-.7*x[:,1]+x[:,2]*x[:,3]+rng.normal(0,.35,len(x))>0).astype(int)
    print('Synthetic churn benchmark, 1,200 records.')
    train,test=split(x,y,scale=True)
    histories={}
    for activation in (nn.ReLU,nn.Sigmoid,nn.Tanh):
        print(activation.__name__)
        reset()
        _, histories[activation.__name__]=fit(mlp(10,[32,16],1,activation),
                      train,test,args,nn.BCEWithLogitsLoss())
    compare_plot(histories,args.output/'exp28_activations.png')

def exp29(args):
    x=np.array([[.2,.6,.1]])
    w1=np.array([[.4,-.2],[.1,.5],[-.6,.2]])
    w2=np.array([[.4,-.3],[-.1,.5]])
    z=x@w1+[.1,-.2]
    h=np.maximum(z,0)
    logits=h@w2+[.05,.01]
    p=np.exp(logits-logits.max()); p/=p.sum()
    print('Hidden preactivations:',z,'\nHidden values:',h,'\nOutput logits:',logits,
          '\nClass probabilities:',p,'\nClass index:',p.argmax())

def exp30(args):
    rng=reset()
    data=load_digits()
    (x,y),(xt,yt)=split(data.data/16,data.target)
    w1=rng.normal(0,.15,(64,32)); b1=np.zeros(32)
    w2=rng.normal(0,.15,(32,10)); b2=np.zeros(10)
    def forward(v):
        h=np.maximum(v@w1+b1,0)
        z=h@w2+b2
        p=np.exp(z-z.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
        return h,p
    for i in range(args.epochs):
        for idx in np.array_split(rng.permutation(len(x)),22):
            h,p=forward(x[idx])
            dz=(p-np.eye(10)[y[idx]])/len(idx)
            dh=(dz@w2.T)*(h>0)
            grads=(x[idx].T@dh,dh.sum(0),h.T@dz,dz.sum(0))
            for p,g in zip((w1,b1,w2,b2),grads):
                p-=.25*g
        _,p=forward(x)
        print(i+1,'cross-entropy:',-np.log(p[np.arange(len(y)),y]).mean())
    print('Test accuracy:',np.mean(forward(xt)[1].argmax(1)==yt))

def exp31(args):
    rng=reset()
    x=np.column_stack((rng.uniform(500,3200,900),rng.integers(1,6,900),
                       rng.integers(0,50,900)))
    y=20+0.21*x[:,0]+12*x[:,1]-2.7*x[:,2]+rng.normal(0,25,900)
    print('Synthetic housing data. Targets are in thousands of currency units.')
    train,test=split(x,y,False,True)
    mu,sd=train[1].mean(),train[1].std()
    pred,_=fit(mlp(3,[32,16],1),(train[0],(train[1]-mu)/sd),
               (test[0],(test[1]-mu)/sd),args,nn.MSELoss(),lr=.01)
    pred=pred*sd+mu
    print('Actual / predicted / residual:\n',np.round(np.c_[test[1],pred,test[1]-pred][:8],2))
    print('Test RMSE and MAE:',np.sqrt(np.mean((test[1]-pred)**2)),np.mean(np.abs(test[1]-pred)))

def exp32(args):
    reset()
    x,y=make_classification(n_samples=2000,n_features=12,n_informative=7,
                             weights=[.92,.08],random_state=42)
    print('Synthetic transactions. BCE = mean(softplus(logit) - label * logit).')
    train,test=split(x,y,scale=True)
    pred,_=fit(mlp(12,[32,16],1),train,test,args,nn.BCEWithLogitsLoss())
    print(classification_report(test[1],pred,target_names=['legitimate','fraud'],zero_division=0))
    print(confusion_matrix(test[1],pred,labels=[0,1]))

def exp33(args):
    reset()
    x,y=make_classification(n_samples=1200,n_features=10,n_informative=7,random_state=42)
    print('Synthetic product screening features.')
    train,test=split(x,y,scale=True)
    histories={}
    for opt in ('SGD','RMSprop','Adam'):
        print(opt)
        reset()
        _, histories[opt]=fit(mlp(10,[32,16],2),train,test,args,optimizer=opt,lr=.01)
        print('First epoch with train loss ≤0.40:',
              next((i+1 for i,z in enumerate(histories[opt]) if z<=.40),'unreached'))
    compare_plot(histories,args.output/'exp33_optimizers.png')

def exp35(args):
    rng=reset()
    x=rng.normal(size=(400,12))
    y=(x[:,0]+.8*x[:,1]+.5*x[:,2]*x[:,3]+rng.normal(0,.5,len(x))>0).astype(int)
    print('Synthetic student performance, small training subset.')
    train,test=split(x,y,scale=True,train_limit=80)
    histories={}
    for prob in (0,.35):
        print('Dropout:',prob)
        reset()
        _, histories[str(prob)]=fit(mlp(12,[128,64],2,dropout=prob),train,test,args)
    compare_plot(histories,args.output/'exp35_dropout.png')

def exp36(args):
    reset()
    x,y=make_classification(n_samples=650,n_features=14,n_informative=6,n_classes=3,
                             random_state=42)
    print('Synthetic customer segmentation benchmark.')
    train,test=split(x,y,scale=True,train_limit=120)
    for strength in (0,.01):
        print('L2:',strength)
        reset()
        model=mlp(14,[80,40],3)
        fit(model,train,test,args,optimizer='SGD',lr=.12,l2=strength)
        print('Weight-only L2 norm:',
              sum(p.detach().square().sum() for p in model.parameters() if p.ndim==2).sqrt().item())

def exp37(args):
    data=load_breast_cancer()
    train,test=split(data.data,data.target,scale=True,train_limit=160)
    for prob in (0,.30):
        print('Dropout:',prob)
        reset()
        pred,_=fit(mlp(30,[64,32],2,dropout=prob),train,test,args)
        print('Test confusion matrix:\n',confusion_matrix(test[1],pred,labels=[0,1]))
