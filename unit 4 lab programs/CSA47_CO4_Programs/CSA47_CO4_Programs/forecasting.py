"""Chronological one-step forecasting with a shared benchmark protocol."""
import numpy as np
import torch
from torch import nn

CELLS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}

class Forecast(nn.Module):
    def __init__(self, kind, features, hidden, layers):
        super().__init__()
        self.recurrent = CELLS[kind](features, hidden, layers, batch_first=True)
        self.readout = nn.Linear(hidden, 1)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.readout(sequence[:, -1]).squeeze(1)

def demo_series(domain):
    rng = np.random.default_rng(42)
    t = np.arange(480)
    noise = rng.normal(size=len(t))
    if domain == "stock":
        return (100 + .07*t + 4*np.sin(t/14) + np.cumsum(.45*noise))[:, None]
    if domain == "electricity":
        return (400 + .16*t + 30*np.sin(2*np.pi*t/7) + 12*noise)[:, None]
    if domain == "sales":
        return (90 + .08*t + 13*np.sin(2*np.pi*t/7) + 6*np.cos(t/24) + 5*noise)[:, None]
    a = np.sin(t/17)
    b = np.sin((t+5)/30)
    if domain == "weather":
        return np.column_stack((25+5*a+noise*.4, 68-9*a+4*b, 1014+5*b+noise))
    return np.column_stack((60+4*a+noise*.5, 98+3*b+noise, .2+.02*a+.035*b))

def load_series(args, domain):
    if args.csv:
        series = np.loadtxt(args.csv, delimiter=",", ndmin=2)
        print("Using supplied CSV")
    else:
        series = demo_series(domain)
        print("Simulated benchmark:", domain)
    if len(series) < 160 or not np.isfinite(series).all():
        raise ValueError("Supply at least 160 finite rows of data.")
    if args.target < 0 or args.target >= series.shape[1]:
        raise ValueError("--target must be a valid zero-based column index.")
    if domain in ("weather", "machine") and series.shape[1] < 3:
        raise ValueError("Multivariate experiments require at least three columns.")
    return series

def metrics(y, p):
    error = np.asarray(y)-np.asarray(p)
    mse = np.mean(error**2)
    return dict(MAE=np.mean(abs(error)), MSE=mse, RMSE=np.sqrt(mse))

def report(name, y, p):
    print(name, " ".join(f"{k}={v:.4f}" for k,v in metrics(y,p).items()))

def train(series, target, epochs, kind="RNN", lookback=14, hidden=24,
          layers=1, lr=.003, batch=32, first_target=30):
    torch.manual_seed(42)
    n = len(series)
    end_train, end_val = int(.65*n), int(.8*n)
    mean = series[:end_train].mean(0)
    sd = np.maximum(series[:end_train].std(0), 1e-8)
    if not 1 <= lookback <= first_target < end_train:
        raise ValueError("Invalid lookback or training boundary.")
    normalized = ((series-mean)/sd).astype("float32")
    windows = np.stack([normalized[i-lookback:i] for i in range(first_target,n)])
    x = torch.from_numpy(windows)
    y = torch.from_numpy(normalized[first_target:,target])
    tr, va = end_train-first_target, end_val-first_target
    model = Forecast(kind, series.shape[1], hidden, layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    shuffle = torch.Generator().manual_seed(42)
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(tr,generator=shuffle).split(batch):
            opt.zero_grad()
            error = nn.functional.mse_loss(model(x[ids]), y[ids])
            error.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        validation = model(x[tr:va]).numpy()*sd[target]+mean[target]
    validation_rmse = metrics(series[end_train:end_val,target], validation)["RMSE"]
    return model, x[va:], normalized, validation_rmse, mean[target], sd[target]

def experiment(args, configs, domain):
    series = load_series(args, domain)
    test_start = int(.8*len(series))
    actual = series[test_start:,args.target]
    print(f"Chronological train/validation/test targets: {int(.65*len(series))-30}/{test_start-int(.65*len(series))}/{len(actual)}")
    runs = []
    for config in configs:
        model, x, norm, score, mean, sd = train(series,args.target,args.epochs,**config)
        runs.append((score,config,model,x,norm,mean,sd))
        print(config,"validation RMSE:",round(score,4))
    selected = min(runs,key=lambda run:run[0])
    print("Selected on validation:",selected[1])
    # For a hyperparameter search, use the test set only for the selected setting.
    for score,config,model,x,norm,mean,sd in ([selected] if args.number==61 else runs):
        length=config.get("lookback",14)
        with torch.inference_mode():
            pred=model(x).numpy()*sd+mean
            window=torch.from_numpy(norm[-length:][None])
            forecast=model(window).item()*sd+mean
        report(f"Test {config}",actual,pred)
        print(f"First actual/predicted pair: {actual[0]:.3f}/{pred[0]:.3f}; next forecast: {forecast:.3f}")
    report("Test persistence",actual,series[test_start-1:-1,args.target])

def exp51(a): experiment(a,[{"kind":"RNN"}],"stock")
def exp52(a): experiment(a,[{"kind":"RNN"}],"electricity")
def exp54(a): experiment(a,[{"kind":k} for k in ("RNN","LSTM")],"sales")
def exp55(a): experiment(a,[{"kind":"LSTM"}],"stock")
def exp56(a): experiment(a,[{"kind":"GRU"}],"weather")
def exp57(a): experiment(a,[{"kind":k} for k in CELLS],"sales")
def exp58(a): experiment(a,[{"kind":"RNN","layers":2}],"machine")
def exp60(a): experiment(a,[{"lookback":k} for k in (7,14,30)],"weather")
def exp61(a):
    from itertools import product
    configs = [{"kind":"LSTM","lr":lr,"hidden":h,"batch":b}
               for lr,h,b in product((.001,.01),(16,32),(16,64))]
    experiment(a,configs,"sales")
def exp62(a): experiment(a,[{"kind":"RNN"}],"electricity")
