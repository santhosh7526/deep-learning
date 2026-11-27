from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from common import reset, split, fit, mlp, cnn, compare_plot

def mnist(args):
    from torchvision.datasets import MNIST
    training = MNIST(args.data, train=True, download=True)
    testing = MNIST(args.data, train=False, download=True)
    rand = np.random.default_rng(42)
    def arrays(d, limit):
        ids = rand.permutation(len(d))[:limit]
        return d.data[ids].numpy()[:,None].astype(np.float32)/255, d.targets[ids].numpy()
    train,test = arrays(training,args.limit),arrays(testing,args.test_limit)
    print('MNIST official train/test partitions:',len(train[1]),len(test[1]))
    return train,test

def exp34(args):
    reset()
    train,test = mnist(args)
    flatten=lambda a:(a[0].reshape(len(a[1]),784),a[1])
    pred,_=fit(mlp(784,[128,64,32],10),flatten(train),flatten(test),args)
    print('Test confusion matrix:\n',confusion_matrix(test[1],pred,labels=range(10)))

def exp38(args):
    reset()
    train,test = mnist(args)
    pred,_=fit(nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
               nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
               nn.Flatten(),nn.Linear(32*7*7,10)),train,test,args)
    print('Per-digit metrics:\n',classification_report(test[1],pred,labels=list(range(10)),zero_division=0))

def exp39(args):
    image = torch.zeros(1,1,8,8)
    image[:,:,:,4:] = 1
    kernel=torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]])[None,None]
    edges=F.conv2d(image,kernel)
    result=F.max_pool2d(edges,2)
    print('Input:\n',image[0,0],'\n6 × 6 vertical-edge response:\n',edges[0,0],
          '\n3 × 3 pooled response:\n',result[0,0])
    print('Sobel response is strongest at the vertical intensity transition.')

def exp40(args):
    image=torch.tensor([[1.,1,2,2],[1,9,2,2],[0,0,4,4],[0,0,4,8]])[None,None]
    print('Max pooling:\n',F.max_pool2d(image,2)[0,0])
    print('Average pooling:\n',F.avg_pool2d(image,2)[0,0])
    print('Max pooling preserves isolated peaks. Average pooling measures typical local activation.')

def image_directory(args, transfer=False):
    from torchvision.datasets import ImageFolder
    from torchvision import transforms
    from torch.utils.data import DataLoader, Subset
    from sklearn.model_selection import train_test_split
    from torchvision.models import resnet18, ResNet18_Weights
    if args.images is None or not args.images.is_dir():
        raise SystemExit('Supply --images PATH containing one subfolder per class.')
    if transfer:
        resize=ResNet18_Weights.DEFAULT.transforms()
    else:
        resize=transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor()])
    data=ImageFolder(args.images, transform=resize)
    if len(data.classes)<2 or (not transfer and set(x.lower() for x in data.classes) not in
                              ({'cat','dog'},{'cats','dogs'})):
        raise SystemExit('Use class folders cat/dog for experiment 41 or two or more plant classes for 46.')
    tr,te=train_test_split(np.arange(len(data)),test_size=.25,random_state=42,stratify=data.targets)
    print('Classes:',data.class_to_idx,'Split:',len(tr),len(te))
    reset()
    if transfer:
        model=resnet18(weights=ResNet18_Weights.DEFAULT)
        model.requires_grad_(False)
        model.fc=nn.Linear(model.fc.in_features,len(data.classes))
    else:
        model=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                nn.Flatten(),nn.Linear(32*16*16,len(data.classes)))
    train=DataLoader(Subset(data,tr),batch_size=16,shuffle=True,
                     generator=torch.Generator().manual_seed(42))
    test=DataLoader(Subset(data,te),batch_size=16)
    optimizer=torch.optim.Adam(filter(lambda p:p.requires_grad,model.parameters()),lr=.001)
    for i in range(args.epochs):
        # Keep pretrained batch normalization statistics fixed when training the head.
        model.eval() if transfer else model.train()
        loss_sum=0
        for x,y in train:
            optimizer.zero_grad()
            loss=F.cross_entropy(model(x),y)
            loss.backward()
            optimizer.step()
            loss_sum+=loss.item()*len(y)
        print(f'epoch {i+1:02d}: train loss={loss_sum/len(tr):.4f}')
    model.eval()
    with torch.inference_mode():
        pairs=[(y,model(x).argmax(1)) for x,y in test]
    true,pred=(torch.cat(group).numpy() for group in zip(*pairs))
    print('Test accuracy:',accuracy_score(true,pred))
    print(classification_report(true,pred,labels=list(range(len(data.classes))),
                                target_names=data.classes,zero_division=0))
    number=46 if transfer else 41
    torch.save({'weights':model.state_dict(),'classes':data.classes},
               args.output/f'exp{number}_model.pt')
    if args.predict:
        from PIL import Image
        with Image.open(args.predict) as image:
            tensor=resize(image.convert('RGB')).unsqueeze(0)
        with torch.inference_mode():
            confidence=model(tensor).softmax(1)[0]
        index=int(confidence.argmax())
        print('Image prediction:',data.classes[index],f'{float(confidence[index]):.1%}')

def exp41(args):
    image_directory(args)

def simulated_images(kind,n=500):
    rng=reset()
    axis=np.indices((24,24))
    x,y=axis
    labels=np.tile([0,1],n//2)
    images=[]
    for label in labels:
        cx,cy=rng.integers(7,18,size=2)
        radius=rng.uniform(3,5)
        r=np.sqrt((x-cx)**2+(y-cy)**2)
        background=rng.normal(.40,.105,(24,24))+rng.uniform(-.08,.08)
        if kind=='defect':
            mask=((np.abs(x-cx)<2) & (np.abs(y-cy)<5)) if label else r<radius
        elif kind=='medical':
            mask=r<radius
            if label:
                background+=.13*(np.abs(r-radius)<.9)
        else:
            raise ValueError(kind)
        images.append(np.clip(background+.28*mask,0,1))
    print('Synthetic image benchmark:',kind)
    return split(np.asarray(images)[:,None],labels)

def exp42(args):
    train,test=simulated_images('defect')
    histories={}
    for width in (8,16):
        for kernel in (3,5):
            reset()
            model=cnn(width=width,kernel=kernel)
            name=f'k={kernel}, filters={width}/{2*width}'
            print(name,'parameters:',sum(x.numel() for x in model.parameters()))
            _,histories[name]=fit(model,train,test,args)
    compare_plot(histories,args.output/'exp42_filters.png')

def exp43(args):
    train,test=simulated_images('medical')
    pred,_=fit(cnn(),train,test,args)
    print('Test accuracy:',accuracy_score(test[1],pred))
    print('Rows actual, columns predicted:\n',confusion_matrix(test[1],pred,labels=[0,1]))
    print(classification_report(test[1],pred,target_names=['simulated normal','simulated abnormal'],
                                labels=[0,1],zero_division=0))

def exp44(args):
    train,test=simulated_images('defect')
    histories={}
    for norm in (False,True):
        reset()
        print('Batch normalization:',norm)
        _,histories[str(norm)] = fit(cnn(batchnorm=norm),train,test,args,lr=.01)
    compare_plot(histories,args.output/'exp44_batch_norm.png')

def exp45(args):
    from torchvision.transforms import RandomAffine, RandomHorizontalFlip, Compose
    train,test=simulated_images('medical',280)
    # Keep the same deliberately limited labelled training subset in both runs.
    ids=np.random.default_rng(42).choice(len(train[1]),64,replace=False)
    train=(train[0][ids],train[1][ids])
    print('Limited train subset size:',len(train[1]))
    aug=Compose([RandomHorizontalFlip(.5),RandomAffine(15,scale=(.85,1.15))])
    histories={}
    for name,transform in [('baseline',None),('rotation_flip_zoom',lambda x:torch.stack([aug(z) for z in x]))]:
        reset()
        print(name)
        _,histories[name]=fit(cnn(),train,test,args,transform=transform)
    compare_plot(histories,args.output/'exp45_augmentation.png')

def exp46(args):
    image_directory(args,transfer=True)
