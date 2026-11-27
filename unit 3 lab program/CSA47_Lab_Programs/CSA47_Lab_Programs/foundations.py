import numpy as np

def exp01(args):
    position = np.array([2, 3, 1])
    direction = np.array([1, -2, 3])
    displacement = 2 * direction
    new_position = position + displacement
    print('Displacement:', displacement, 'New position:', new_position)
    print('New minus original:', new_position - position)

def exp02(args):
    rotation = np.array([[0, -1], [1, 0]])
    scaling = np.diag([2, 1])
    points = np.array([[1, 2], [0, 1]])
    combined = rotation @ scaling
    print('Scale then rotate:\n', combined @ points)
    print('Rotate then scale:\n', scaling @ rotation @ points)
    print('Transpose:\n', combined.T)
    print('Transpose reverses multiplication order:',
          np.array_equal(combined.T, scaling.T @ rotation.T))

def exp03(args):
    matrix = np.array([[3, 3], [2, 5]])
    det = int(round(np.linalg.det(matrix)))
    rank = np.linalg.matrix_rank(matrix)
    print('Determinant:', det, 'Rank:', rank)
    if rank == len(matrix):
        print('Real inverse:\n', np.linalg.inv(matrix))
    from math import gcd
    print('Toy mod-26 Hill matrix invertible:', gcd(det, 26) == 1)
    print('Invertibility permits decryption in the toy cipher. Use modern authenticated encryption for real systems.')

def exp04(args):
    # Column j lists outbound links from page j.
    links = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    links[:, links.sum(0) == 0] = 1
    transition = .85 * links / links.sum(0) + .15 / len(links)
    values, vectors = np.linalg.eig(transition)
    column = np.argmin(np.abs(values - 1))
    stationary = vectors[:, column].real
    stationary /= stationary.sum()
    print('Transition:\n', transition, '\nEigenvalues:', values)
    print('Stationary vector:', stationary, 'Residual:', np.linalg.norm(transition @ stationary - stationary))
    print('Ranking:', sorted(zip('ABC', stationary), key=lambda pair: -pair[1]))

def exp05(args):
    customers = {'A': [3, 4, 0], 'B': [6, 8, 0], 'C': [0, 0, 5]}
    from itertools import combinations
    for (a, x), (b, y) in combinations(customers.items(), 2):
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        print(a, b, 'dot:', np.dot(x, y), 'cosine:', np.dot(x, y) / denom if denom else 'undefined')

def exp06(args):
    query = np.array([5, 5])
    options = np.array([[8, 8], [10, 5]])
    diff = options - query
    print('Euclidean:', np.linalg.norm(diff, axis=1), 'Manhattan:', np.abs(diff).sum(1))
    print('Euclidean selects the balanced deviation. Manhattan selects the smaller total absolute change.')
    print('Normalize spending features before comparing distances across different units.')

def exp07(args):
    marks = np.array([65, 70, 75, 80, 85])
    print('Mean:', marks.mean(), 'Population variance:', marks.var(), 'Population SD:', marks.std())
    print('Marks are centered at 75. A typical spread is about 7.07 marks.')

def exp08(args):
    share, defect = np.array([.6, .4]), np.array([.02, .05])
    joint = share * defect
    print('P(defective):', joint.sum(), 'P(A,B | defective):', joint / joint.sum())

def exp09(args):
    prevalence, sensitivity, specificity = .01, .95, .90
    tp = prevalence * sensitivity
    fp = (1 - prevalence) * (1 - specificity)
    print('Hypothetical positive predictive value:', f'{tp/(tp+fp):.2%}')

def exp10(args):
    import matplotlib.pyplot as plt
    from scipy.stats import norm, kstest
    samples = np.random.default_rng(42).normal(25, 4, 2000)
    print('Sample mean and SD:', samples.mean(), samples.std(ddof=1))
    print('KS against the prespecified N(25, 4²):', kstest(samples, 'norm', args=(25, 4)))
    grid = np.linspace(10, 40, 200)
    plt.hist(samples, bins=24, density=True, alpha=.6)
    plt.plot(grid, norm.pdf(grid, 25, 4), label='Expected density')
    plt.xlabel('Temperature'); plt.legend()
    plt.savefig(args.output / 'exp10_temperature.png')
    plt.close()

def exp11(args):
    counts = np.array([7, 3])
    probs = counts[counts > 0] / counts.sum()
    entropy = -np.sum(probs * np.log2(probs))
    print(f'Entropy: {entropy:.4f} bits. Binary maximum is 1 bit at equal class probabilities.')
