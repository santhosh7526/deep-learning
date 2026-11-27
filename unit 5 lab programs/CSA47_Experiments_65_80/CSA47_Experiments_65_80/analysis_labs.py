import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.decomposition import PCA, FastICA, FactorAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def scatter(x,y,path):
    plt.scatter(*x.T,c=y,cmap='viridis',s=15)
    plt.xlabel('PC 1'); plt.ylabel('PC 2'); plt.colorbar(label='Class')
    plt.tight_layout(); plt.savefig(path); plt.close()

def exp67(a):
    d=load_breast_cancer()
    x=StandardScaler().fit_transform(d.data)
    p=PCA(2).fit(x)
    print('Original / reduced:',x.shape,p.transform(x).shape)
    print('Explained ratios:',p.explained_variance_ratio_)
    for i,row in enumerate(p.components_,1):
        print('PC',i,'top signed loadings:',
              [(str(d.feature_names[j]),round(row[j],3)) for j in np.argsort(abs(row))[-5:][::-1]])
    scatter(p.transform(x),d.target,a.output/'exp67_medical_pca.png')

def compare(x,y,components):
    tr,te,yt,ye=train_test_split(x,y,test_size=.3,random_state=42,stratify=y)
    for name,steps in [('All features',[]),('PCA',[PCA(components)])]:
        model=make_pipeline(StandardScaler(),*steps,LogisticRegression(max_iter=1000))
        pred=model.fit(tr,yt).predict(te)
        print(name,'accuracy:',accuracy_score(ye,pred),'macro F1:',f1_score(ye,pred,average='macro'))
        if steps:
            print('Components:',steps[0].n_components_,'variance kept:',steps[0].explained_variance_ratio_.sum())

def exp68(a):
    d=load_iris()
    compare(d.data,d.target,2)

def exp69(a):
    d=load_wine()
    p=PCA(2)
    x=p.fit_transform(StandardScaler().fit_transform(d.data))
    print('Wine: explained ratios:',p.explained_variance_ratio_)
    print('Label-based silhouette in projection:',silhouette_score(x,d.target))
    print('Labels are shown for interpretation and were not used in PCA.')
    scatter(x,d.target,a.output/'exp69_wine_projection.png')

def exp70(a):
    x,y=make_classification(n_samples=1200,n_features=40,n_informative=8,
                            n_redundant=16,random_state=42)
    print('Simulated customer features. Compare held-out scores under the same split.')
    compare(x,y,.95)

def exp71(a):
    x=StandardScaler().fit_transform(load_wine().data)
    p=PCA().fit(x)
    cumulative=np.cumsum(p.explained_variance_ratio_)
    k=int(np.searchsorted(cumulative,.95))+1
    print('Individual explained ratios:',np.round(p.explained_variance_ratio_,4))
    print('Cumulative explained ratios:',np.round(cumulative,4))
    print('Minimum components:',k,'of',x.shape[1],'variance retained:',cumulative[k-1])
    print('The percentage describes variance on the standardized features.')

def recover(mix):
    if mix.shape[1]!=2 or len(mix)<10 or not np.isfinite(mix).all() or np.linalg.matrix_rank(mix-mix.mean(0))<2:
        raise ValueError('Provide two finite, non-collinear microphone channels.')
    return FastICA(n_components=2,whiten='unit-variance',random_state=42,max_iter=2000).fit_transform(mix)

def quality(ref,estimate):
    ref=ref-ref.mean(0)
    estimate=estimate-estimate.mean(0)
    corr=np.corrcoef(ref.T,estimate.T)[:2,2:]
    rows,cols=linear_sum_assignment(-abs(corr))
    for i,j in zip(rows,cols):
        target=ref[:,i]
        y=estimate[:,j]
        projected=(target@y)/(target@target)*target
        ratio=(projected@projected)/max(np.sum((y-projected)**2),1e-12)
        print(f'Source {i+1} → channel {j+1}: |r|={abs(corr[i,j]):.4f}, SI-SDR={10*np.log10(max(ratio,1e-12)):.2f} dB')

def exp72(a):
    rng=np.random.default_rng(42)
    ref=np.column_stack((rng.laplace(size=4000),rng.uniform(-2,2,4000)))
    mix=ref@np.array([[1.,.4],[.5,1.]])
    y=recover(mix)
    quality(ref,y)
    np.savez_compressed(a.output/'exp72_signals.npz',original=ref,mixed=mix,separated=y)

def exp73(a):
    if a.wav:
        rate,mix=wavfile.read(a.wav)
        if mix.ndim!=2 or mix.shape[1]!=2:
            raise ValueError('Use a stereo WAV containing two microphone channels.')
        mix=mix.astype(float)
        ref=None
        if a.reference:
            reference_rate,ref=wavfile.read(a.reference)
            if reference_rate!=rate or ref.shape!=mix.shape or np.any(np.std(ref,axis=0)==0):
                raise ValueError('Reference WAV must be aligned, nonconstant and match the mix shape and rate.')
            ref=ref.astype(float)
    else:
        rate=8000
        t=np.arange(rate*3)/rate
        def voice(base, rate_of_syllables, phase):
            f=base+11*np.sin(2*np.pi*2.1*t+phase)
            phase_signal=2*np.pi*np.cumsum(f)/rate
            envelope=np.maximum(0,np.sin(2*np.pi*rate_of_syllables*t+phase))**1.5
            return envelope*sum(np.sin(k*phase_signal)/k for k in range(1,9))
        ref=np.column_stack((voice(115,2.2,0),voice(182,3.1,1)))
        mix=ref@np.array([[1.,.55],[.45,1.]])
        print('Synthetic voice-like audio')
    y=recover(mix)
    for j in range(2):
        s=y[:,j]/max(np.max(abs(y[:,j])),1e-12)
        wavfile.write(a.output/f'exp73_separated_{j+1}.wav',rate,(s*30000).astype(np.int16))
    if ref is not None:
        print('Microphone channels versus reference:'); quality(ref,mix)
        print('Recovered channels versus reference:'); quality(ref,y)
    else:
        print('Separated audio saved. Supply --reference for source-level SI-SDR and correlation.')

def exp74(a):
    rng=np.random.default_rng(42)
    ref=np.column_stack((rng.laplace(size=5000),rng.uniform(-2,2,5000)))
    x=ref@np.array([[1.,.7],[.3,1.]])
    for name,model in [('PCA',PCA(2)),('ICA',FastICA(n_components=2,whiten='unit-variance',random_state=42))]:
        y=model.fit_transform(x)
        print(name,'component covariance:',np.round(np.cov(y.T),4))
        print('Excess kurtosis:',np.round(stats.kurtosis(y),3))
        quality(ref,y)
    print('PCA decorrelates and orders directions by variance. ICA seeks independent sources using non-Gaussianity.')

def factor_demo(retail):
    rng=np.random.default_rng(42)
    latent=rng.normal(size=(600,2))
    pattern=np.array([[.92,.12],[.8,.16],[.75,.22],[.15,.89],[.12,.8],[.2,.81]])
    x=latent@pattern.T+rng.normal(0,.35,(600,6))
    names=('visits','views','cart additions','spend','basket size','premium share') if retail else ('marks','quiz scores','assignments','attendance','participation','punctuality')
    fa=FactorAnalysis(2,rotation='varimax',random_state=42).fit(StandardScaler().fit_transform(x))
    print('Simulated standardized indicators. Factor signs and order can vary.')
    for name,row,noise in zip(names,fa.components_.T,fa.noise_variance_):
        print(name,'loadings:',np.round(row,3),'unique variance:',round(noise,3))
    for i,row in enumerate(fa.components_,1):
        print('Factor',i,'strongest indicators:',[names[k] for k in np.argsort(abs(row))[-3:][::-1]])

def exp75(a): factor_demo(False)
def exp76(a): factor_demo(True)

def exp77(a):
    tr,te=train_test_split(load_wine().data,test_size=.3,random_state=42)
    scaler=StandardScaler().fit(tr)
    tr,te=scaler.transform(tr),scaler.transform(te)
    results={}
    for name,model in [('PCA',PCA(3)),('Factor analysis',FactorAnalysis(3,random_state=42))]:
        z=model.fit(tr).transform(te)
        reconstruction=model.inverse_transform(z) if name=='PCA' else z@model.components_+model.mean_
        results[name]=np.mean((te-reconstruction)**2)
        print(name,'test shape:',z.shape,'reconstruction MSE:',results[name])
    print('Lower MSE in this split:',min(results,key=results.get))
    print('FA models latent structure plus unique feature noise. Its objective differs from reconstruction MSE.')

def exp78(a):
    rng=np.random.default_rng(42)
    mu=[20,60,100]
    cov=[[4,2,1],[2,9,3],[1,3,16]]
    x=rng.multivariate_normal(mu,cov,4000)
    print('Estimated mean:',x.mean(0),'\nEstimated covariance:\n',np.cov(x.T))
    delta=x-mu
    distances=np.einsum('ni,ij,nj->n',delta,np.linalg.inv(cov),delta)
    print('Chi-square(3) KS test against generating parameters:',stats.kstest(distances,'chi2',args=(3,)))

def exp79(a):
    rng=np.random.default_rng(42)
    x=np.vstack([rng.multivariate_normal(m,[[30,5],[5,14]],180) for m in ([24,8],[48,20],[65,40])])
    z=StandardScaler().fit_transform(x)
    models=[GaussianMixture(k,n_init=5,random_state=42).fit(z) for k in range(1,6)]
    print('BIC by component count:',[round(m.bic(z),2) for m in models])
    g=min(models,key=lambda m:m.bic(z))
    print('Selected components:',g.n_components,'counts:',np.bincount(g.predict(z)))
    print('First five membership-probability rows:\n',np.round(g.predict_proba(z[:5]),4))
    np.savez_compressed(a.output/'exp79_segments.npz',customers=x,membership=g.predict_proba(z))
