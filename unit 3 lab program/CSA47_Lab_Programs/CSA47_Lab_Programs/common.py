import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def reset():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return np.random.default_rng(42)

def mlp(inputs, hidden, outputs, activation=nn.ReLU, dropout=0):
    layers = []
    for width in hidden:
        layers += [nn.Linear(inputs, width), activation()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))

def split(x, y, stratify=True, scale=False, train_limit=None):
    a, b, c, d = train_test_split(x, y, test_size=.25, random_state=42,
                                   stratify=y if stratify else None)
    if train_limit and train_limit < len(c):
        a, _, c, _ = train_test_split(a, c, train_size=train_limit, random_state=43,
                                        stratify=c if stratify else None)
    if scale:
        scaler = StandardScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
    print(f'Split: {len(c)} train, {len(d)} test')
    return (a, c), (b, d)

def fit(model, train, test, args, loss=None, optimizer='Adam', lr=.003,
        l2=0, transform=None):
    tensors = lambda x: torch.as_tensor(x, dtype=torch.float32)
    x, y = tensors(train[0]), torch.as_tensor(train[1])
    xt, yt = tensors(test[0]), torch.as_tensor(test[1])
    loss = loss or nn.CrossEntropyLoss()
    regression = isinstance(loss, nn.MSELoss)
    binary = isinstance(loss, nn.BCEWithLogitsLoss)
    if regression or binary:
        y, yt = y.float().reshape(-1,1), yt.float().reshape(-1,1)
    else:
        y, yt = y.long(), yt.long()
    opt = getattr(torch.optim, optimizer)(model.parameters(), lr=lr, weight_decay=l2)
    rng = torch.Generator().manual_seed(42)
    history = []
    for i in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(y), generator=rng).split(64):
            batch = x[ids] if transform is None else transform(x[ids])
            opt.zero_grad()
            error = loss(model(batch), y[ids])
            error.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            train_logits = torch.cat([model(z) for z in x.split(128)])
            test_logits = torch.cat([model(z) for z in xt.split(128)])
            predict = lambda z: z if regression else (z >= 0).long() if binary else z.argmax(1)
            pred = predict(test_logits)
            a, b = loss(train_logits, y).item(), loss(test_logits, yt).item()
            if regression:
                metric = f'test RMSE={np.sqrt(b):.4f}'
            else:
                tr_acc = (predict(train_logits) == y).float().mean().item()
                te_acc = (pred == yt).float().mean().item()
                metric = f'train accuracy={tr_acc:.3f} test accuracy={te_acc:.3f}'
            history.append(a)
            print(f'epoch {i+1:02d}: train loss={a:.4f} test loss={b:.4f} {metric}')
    return pred.numpy().reshape(-1), history

def cnn(outputs=2, width=16, kernel=3, batchnorm=False):
    layers = []
    for a, b in ((1, width),(width,2*width)):
        layers.append(nn.Conv2d(a,b,kernel,padding=kernel//2))
        if batchnorm:
            layers.append(nn.BatchNorm2d(b))
        layers += [nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(2*width, outputs))

def compare_plot(histories, path):
    import matplotlib.pyplot as plt
    for name, values in histories.items():
        plt.plot(range(1,len(values)+1),values,label=name)
    plt.xlabel('Epoch'); plt.ylabel('Training loss'); plt.legend()
    plt.tight_layout(); plt.savefig(path); plt.close()
