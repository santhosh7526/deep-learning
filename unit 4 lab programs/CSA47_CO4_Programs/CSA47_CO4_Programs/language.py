"""Token RNN classification, language modelling, and tree composition."""
import csv
import math
import re
import numpy as np
import torch
from torch import nn
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split

def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())

def vocab(sequences):
    tokens=sorted({word for seq in sequences for word in seq})
    return {word:i+2 for i,word in enumerate(tokens)}

def encode(tokens, dictionary):
    return [dictionary.get(t,1) for t in tokens] or [1]

class TextRNN(nn.Module):
    def __init__(self,size,outputs,lm=False):
        super().__init__()
        self.embedding=nn.Embedding(size,24,padding_idx=0)
        self.rnn=nn.RNN(24,48,batch_first=True)
        self.fc=nn.Linear(48,outputs)
        self.lm=lm

    def forward(self,x,lengths=None):
        h,_=self.rnn(self.embedding(x))
        if self.lm:
            return self.fc(h)
        return self.fc(h[torch.arange(len(x)),lengths-1])

def demo_reviews(complaints):
    if complaints:
        cues=[
            ("billing",["wrong charge","incorrect invoice","billed twice","refund amount"]),
            ("delivery",["late shipment","missing delivery","parcel delayed","package lost"]),
            ("technical",["app freezes","cannot log in","website crashes","reset failed"])]
    else:
        cues=[
            ("negative",["very disappointing","poor value","unreliable","did not work"]),
            ("positive",["very satisfying","great value","reliable","worked perfectly"])]
    return [(f"{p} {cue} {s}",label)
            for label,patterns in cues for cue in patterns
            for p in ("overall","from my experience","so far","in this case")
            for s in ("this week","for my order","as reported","on my account")]

def classification(args, complaints=False):
    if args.csv:
        with args.csv.open(encoding="utf-8-sig",newline="") as f:
            rows=[(row["text"],row["label"]) for row in csv.DictReader(f)]
    else:
        rows=demo_reviews(complaints)
        print("Template-generated teaching examples")
    rows=list(dict.fromkeys((tuple(words(text)),label.strip()) for text,label in rows))
    labels=sorted({label for _,label in rows})
    if len(labels)<2 or (not complaints and len(labels)!=2):
        raise ValueError("Supply at least two classes; experiment 49 requires exactly two.")
    train,test=train_test_split(rows,test_size=.25,random_state=42,stratify=[r[1] for r in rows])
    dictionary=vocab(tokens for tokens,_ in train)
    def pack(rows):
        ids=[torch.tensor(encode(tokens,dictionary)) for tokens,_ in rows]
        x=nn.utils.rnn.pad_sequence(ids,batch_first=True)
        lengths=torch.tensor([len(z) for z in ids])
        y=torch.tensor([labels.index(label) for _,label in rows])
        return x,lengths,y
    x,l,y=pack(train)
    xt,lt,yt=pack(test)
    model=TextRNN(len(dictionary)+2,len(labels))
    opt=torch.optim.Adam(model.parameters(),lr=.004)
    for epoch in range(args.epochs):
        losses=[]
        for i in torch.randperm(len(y)).split(16):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x[i],l[i]),y[i])
            loss.backward()
            opt.step()
            losses.append(loss.item()*len(i))
        print(f"Epoch {epoch+1} train loss={sum(losses)/len(y):.4f}")
    model.eval()
    with torch.inference_mode():
        pred=model(xt,lt).argmax(1)
    print(f"Split: {len(y)} train, {len(yt)} test")
    print(classification_report(yt,pred,labels=list(range(len(labels))),
                               target_names=labels,zero_division=0))
    print("Confusion matrix rows=true, columns=predicted")
    print(confusion_matrix(yt,pred,labels=list(range(len(labels)))))
    if args.prompt:
        ids=torch.tensor([encode(words(args.prompt),dictionary)])
        with torch.inference_mode():
            print("Prediction:",labels[int(model(ids,torch.tensor([ids.shape[1]])).argmax())])

def exp49(args): classification(args)
def exp63(args): classification(args,complaints=True)

def language_model(args, character):
    if args.text:
        raw=args.text.read_text(encoding="utf-8").lower()
    else:
        raw=(
            "the river carries light through the quiet valley.\n"
            "the birds return to the valley when the weather warms.\n"
            "the trees catch morning light beside the river.\n"
            "the wind carries a song across the quiet valley.\n"
        )*45
        print("Repeated teaching corpus")
    tokenize=list if character else words
    tokens=tokenize(raw)
    boundary=int(len(tokens)*.8)
    length=24 if character else 6
    if min(boundary,len(tokens)-boundary)<=length:
        raise ValueError("Provide a longer text corpus.")
    dictionary=vocab([tokens[:boundary]])
    reverse={v:k for k,v in dictionary.items()}
    size=len(dictionary)+2
    def windows(ts):
        ids=torch.tensor(encode(ts,dictionary))
        blocks=ids.unfold(0,length+1,1)
        return blocks[:,:-1].contiguous(),blocks[:,1:].contiguous()
    x,y=windows(tokens[:boundary])
    xt,yt=windows(tokens[boundary:])
    model=TextRNN(size,size,lm=True)
    opt=torch.optim.Adam(model.parameters(),lr=.004)
    for epoch in range(args.epochs):
        total=0
        for i in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x[i]).flatten(0,1),y[i].flatten())
            loss.backward()
            opt.step()
            total+=loss.item()*len(i)
        print(f"Epoch {epoch+1} train CE={total/len(x):.4f}")
    pred=[]
    loss_sum=0
    with torch.inference_mode():
        for b,t in zip(xt.split(128),yt[:,-1].split(128)):
            logits=model(b)[:,-1]
            loss_sum+=nn.functional.cross_entropy(logits,t,reduction="sum").item()
            pred.append(logits.argmax(1))
        print("Held-out next-token accuracy:",(torch.cat(pred)==yt[:,-1]).float().mean().item())
        print("Perplexity:",math.exp(loss_sum/len(xt)))
        starter=tokenize(args.prompt.lower()) if args.prompt else tokenize("the river")
        ids=encode(starter,dictionary)
        generated=[]
        for _ in range(120 if character else 1):
            logits=model(torch.tensor([ids[-length:]]))[0,-1]
            logits[:2]=-torch.inf
            if character:
                i=int(torch.multinomial((logits/.75).softmax(0),1))
            else:
                choices=logits.topk(min(3,len(dictionary))).indices.tolist()
                print("Next-word suggestions:",[reverse[j] for j in choices])
                break
            ids.append(i)
            generated.append(reverse[i])
        if character:
            print("Generated text:\n"+"".join(starter+generated))

def exp50(args): language_model(args,True)
def exp53(args): language_model(args,False)

class TreeRNN(nn.Module):
    def __init__(self,size,hidden=24):
        super().__init__()
        self.embedding=nn.Embedding(size,hidden)
        self.compose=nn.Linear(2*hidden,hidden)
        self.readout=nn.Linear(hidden,2)

    def represent(self,node):
        if isinstance(node,int):
            return self.embedding(torch.tensor(node))
        left,right=node
        return torch.tanh(self.compose(torch.cat((self.represent(left),self.represent(right)))))

    def forward(self,tree):
        return self.readout(self.represent(tree))

def exp64(args):
    nouns=["service","product","delivery","quality","support","package"]
    adjectives=["good","excellent","reliable","bad","poor","awful"]
    dictionary={w:i for i,w in enumerate(nouns+adjectives+["not","very"])}
    train,test=[],[]
    for i,noun in enumerate(nouns):
        for j,adjective in enumerate(adjectives):
            examples=test if (i+j)%4==0 else train
            sentiment=int(j<3)
            for modifier,flip in [("very",0),("not",1)]:
                tree=(dictionary[noun],(dictionary[modifier],dictionary[adjective]))
                text=f"{noun} {modifier} {adjective}"
                examples.append((tree,sentiment^flip,text))
    model=TreeRNN(len(dictionary))
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    for epoch in range(args.epochs):
        total=0
        for batch in torch.randperm(len(train)).split(12):
            examples=[train[i] for i in batch.tolist()]
            scores=torch.stack([model(tree) for tree,_,_ in examples])
            targets=torch.tensor([label for _,label,_ in examples])
            loss=nn.functional.cross_entropy(scores,targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(examples)
        print(f"Epoch {epoch+1} train loss={total/len(train):.4f}")
    print(f"Explicit binary phrase trees: {len(train)} train, {len(test)} test")
    print("Test noun–adjective pairs were held out with both modifiers.")
    with torch.inference_mode():
        predictions=[int(model(tree).argmax()) for tree,_,_ in test]
        for (_,label,text),pred in list(zip(test,predictions))[:8]:
            print(text,"actual:",("negative","positive")[label],
                  "predicted:",("negative","positive")[pred])
    print("Test accuracy:",np.mean(np.array(predictions)==[y for _,y,_ in test]))
    print("The shared composition layer combines the modifier and adjective before processing the sentence root.")
