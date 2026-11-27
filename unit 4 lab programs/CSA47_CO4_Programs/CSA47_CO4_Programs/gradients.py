"""Backpropagation through time in a scalar tanh recurrence."""
import torch

def exp59(args):
    import matplotlib.pyplot as plt
    print("h[t] = tanh(w*h[t-1]); h[0]=0 locks tanh derivative at 1.")
    print("The measured |dh[40]/dh[t]| therefore equals |w|**(40-t).")
    for weight in (.5,.9,1.0,1.1):
        states=[torch.tensor(0.,dtype=torch.float64,requires_grad=True)]
        for _ in range(40):
            states.append(torch.tanh(weight*states[-1]))
        gradients=torch.autograd.grad(states[-1],states)
        magnitudes=[abs(g.item()) for g in gradients]
        print(f"w={weight:.1f}:",{s:f"{magnitudes[s]:.3e}" for s in (0,10,20,30,40)})
        plt.semilogy(range(41),magnitudes,label=f"w={weight}")
    plt.xlabel("Hidden state time step")
    plt.ylabel("|d final state / d hidden state|")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output/"exp59_gradient_decay.png")
    plt.close()
    print("At nonzero states the tanh derivative can shrink the gradient further.")
