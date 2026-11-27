import csv
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

PAD, BOS, EOS, UNK = range(4)

class Translator(nn.Module):
    def __init__(self, source_size, target_size):
        super().__init__()
        self.source_embedding=nn.Embedding(source_size,32,padding_idx=PAD)
        self.target_embedding=nn.Embedding(target_size,32,padding_idx=PAD)
        self.encoder=nn.LSTM(32,64,batch_first=True)
        self.decoder=nn.LSTM(32,64,batch_first=True)
        self.head=nn.Linear(64,target_size)

    def encode(self, x):
        packed=nn.utils.rnn.pack_padded_sequence(
            self.source_embedding(x),(x!=PAD).sum(1),batch_first=True,enforce_sorted=False)
        return self.encoder(packed)[1]

    def forward(self, x, y):
        states,_=self.decoder(self.target_embedding(y),self.encode(x))
        return self.head(states)

    def translate(self, x, limit):
        state=self.encode(x)
        token=torch.full((len(x),1),BOS,dtype=torch.long)
        result=[]
        for _ in range(limit):
            h,state=self.decoder(self.target_embedding(token),state)
            scores=self.head(h[:,-1])
            scores[:,[PAD,BOS]]=-torch.inf
            token=scores.argmax(1,keepdim=True)
            result.append(token)
        return torch.cat(result,dim=1)

def pairs(args):
    if args.parallel:
        with args.parallel.open(encoding='utf-8-sig',newline='') as f:
            return list(dict.fromkeys((r['source'].lower().strip(),r['target'].lower().strip())
                                       for r in csv.DictReader(f)
                                       if r['source'].strip() and r['target'].strip()))
    print('Small English–Spanish phrase benchmark')
    subjects=[('i','yo'),('you','tú'),('we','nosotros')]
    verbs=[('want',['quiero','quieres','queremos']),('buy',['compro','compras','compramos']),
           ('see',['veo','ves','vemos']),('need',['necesito','necesitas','necesitamos'])]
    objects=[('the book','el libro'),('the shirt','la camisa'),('the bread','el pan'),
             ('the coffee','el café'),('the bag','la bolsa'),('the ticket','el boleto'),
             ('the fruit','la fruta'),('the hat','el sombrero')]
    return [(f'{en} {v} {obj}',f'{es} {conj[i]} {out}') for i,(en,es) in enumerate(subjects)
            for v,conj in verbs for obj,out in objects]

def exp65(a):
    rows=pairs(a)
    sources=sorted({s for s,_ in rows})
    if len(sources)<12:
        raise ValueError('Provide at least 12 unique source phrases.')
    train_sources=set(train_test_split(sources,test_size=.25,random_state=42)[0])
    train=[r for r in rows if r[0] in train_sources]
    # Keep one canonical target per source for exact-match evaluation.
    test=list(dict((s,t) for s,t in rows if s not in train_sources).items())
    def vocab(side):
        return {token:i+4 for i,token in enumerate(sorted({w for row in train for w in row[side].split()}))}
    sv,tv=vocab(0),vocab(1)
    reverse={i:w for w,i in tv.items()}
    def tensor(rows,side,dictionary):
        return nn.utils.rnn.pad_sequence(
            [torch.tensor([BOS]+[dictionary.get(w,UNK) for w in pair[side].split()]+[EOS])
             for pair in rows],batch_first=True,padding_value=PAD)
    x,y=tensor(train,0,sv),tensor(train,1,tv)
    xt=tensor(test,0,sv)
    model=Translator(len(sv)+4,len(tv)+4)
    opt=torch.optim.Adam(model.parameters(),lr=.008)
    for _ in range(a.epochs):
        for ids in torch.randperm(len(x)).split(16):
            opt.zero_grad()
            logits=model(x[ids],y[ids,:-1])
            loss=nn.functional.cross_entropy(logits.transpose(1,2),y[ids,1:],ignore_index=PAD)
            loss.backward(); opt.step()
    model.eval()
    with torch.inference_mode():
        pred=model.translate(xt,y.shape[1]+2).tolist()
    predictions=[]
    for ids in pred:
        ids=ids[:ids.index(EOS)] if EOS in ids else ids
        predictions.append(' '.join(reverse.get(i,'<unk>') for i in ids))
    print('Train/test pairs:',len(train),len(test))
    print('Held-out greedy exact match:',np.mean([p==t for p,(_,t) in zip(predictions,test)]))
    for (s,t),p in list(zip(test,predictions))[:6]:
        print(f'{s} | predicted: {p} | reference: {t}')

def exp66(a):
    rng=np.random.default_rng(42)
    y=rng.integers(0,2,800)
    x=np.zeros((800,60,2),dtype=np.float32)
    x[:,0,0]=2*y-1
    x[:,:,1]=rng.normal(0,.05,(len(x),x.shape[1]))
    x,y=torch.from_numpy(x),torch.from_numpy(y)
    print('Delayed-bit test: only step 1 has the label. Noise channel is independent.')
    for kind in (nn.RNN,nn.LSTM):
        for length in (8,60):
            torch.manual_seed(42)
            cell=kind(2,24,batch_first=True)
            head=nn.Linear(24,2)
            optimizer=torch.optim.Adam([*cell.parameters(),*head.parameters()],lr=.003)
            for _ in range(a.epochs):
                for ids in torch.randperm(600).split(32):
                    optimizer.zero_grad()
                    seq,_=cell(x[ids,:length])
                    loss=nn.functional.cross_entropy(head(seq[:,-1]),y[ids])
                    loss.backward(); optimizer.step()
            with torch.inference_mode():
                seq,_=cell(x[600:,:length])
                accuracy=(head(seq[:,-1]).argmax(1)==y[600:]).float().mean().item()
            exam=x[600:632,:length].clone().requires_grad_()
            seq,_=cell(exam)
            grad,=torch.autograd.grad(head(seq[:,-1]).square().mean(),exam)
            print(kind.__name__,'steps:',length,'accuracy:',round(accuracy,4),
                  'first vs last input gradient norms:',f'{grad[:,0].norm():.3e}',f'{grad[:,-1].norm():.3e}')
    print('Compare to a majority-label predictor:',float(torch.bincount(y[600:]).max()/200))

def exp80(a):
    data=load_breast_cancer()
    x,xt,y,yt=train_test_split(data.data,data.target,test_size=.25,random_state=42,stratify=data.target)
    scaler=StandardScaler().fit(x)
    x=torch.tensor(scaler.transform(x),dtype=torch.float32)
    xt=torch.tensor(scaler.transform(xt),dtype=torch.float32)
    y=torch.from_numpy(y)
    model=nn.Sequential(nn.Linear(30,64),nn.ReLU(),nn.Dropout(.15),
                        nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(a.epochs):
        for ids in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x[ids]),y[ids])
            loss.backward(); opt.step()
    model.eval()
    with torch.inference_mode():
        prob=model(xt).softmax(1).numpy()
    pred=prob.argmax(1)
    print('Research-only benchmark: Wisconsin breast cancer dataset. Train/test:',len(y),len(yt))
    print(classification_report(yt,pred,target_names=data.target_names,zero_division=0))
    print('ROC AUC, malignant as positive:',roc_auc_score(yt==0,prob[:,0]))
    print('Confusion matrix (malignant, benign):\n',confusion_matrix(yt,pred,labels=[0,1]))
    print('First held-out example probabilities:',dict(zip(data.target_names,prob[0].round(4))))
    torch.save(dict(weights=model.state_dict(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                    features=list(data.feature_names),labels=list(data.target_names)),a.output/'exp80_model.pt')
