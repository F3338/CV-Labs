import torch
import torch.nn as nn
import argparse
import torchvision
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
import torch.optim as optim
import numpy as np
import os
import random
from torch.utils.data import random_split, DataLoader

class LinearClassifier(nn.Module):
    #线性分类器，将输入的3×32×32图像展平为3072维向量，直接通过线性层映射到10个类别
    # define a linear classifier
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # inchannels: dimenshion of input data. For example, a RGB image [3x32x32] is converted to vector [3 * 32 * 32], so dimenshion=3072
        # out_channels: number of categories. For CIFAR-10, it's 10
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(in_channels, out_channels)
    def forward(self, x: torch.Tensor):
        #前向传播过程
        x = self.flatten(x)
        return self.linear(x)

class FCNN(nn.Module):
    #全连接神经网络，具有多个全连接层和非线性激活函数，
    #通过BatchNorm和Dropout提升训练稳定性和防止过拟合
    # def a full-connected neural network classifier
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.3):
        super().__init__()
        # inchannels: dimenshion of input data. For example, a RGB image [3x32x32] is converted to vector [3 * 32 * 32], so dimenshion=3072
        # hidden_channels
        # out_channels: number of categories. For CIFAR-10, it's 10

        # full connected layer
        # activation function
        # full connected layer
        # ......
        h1 = hidden_channels
        h2 = max(1, hidden_channels // 2)
        h3 = max(1, hidden_channels // 4)
        self.network = nn.Sequential(
            nn.Flatten(),

            #第一层：输入层->隐藏层1
            nn.Linear(in_channels, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(p=dropout),

            #第二层：隐藏层1->隐藏层2
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            
            #第三层：隐藏层2->隐藏层3
            nn.Linear(h2, h3),
            nn.BatchNorm1d(h3),
            nn.ReLU(),
            nn.Dropout(p=dropout),

            #输出层：隐藏层3->输出层
            nn.Linear(h3, out_channels)
        )

    def forward(self, x: torch.Tensor): 
        return self.network(x)

def get_cifar10_data(batch_size: int = 128, model_name: str = 'fcnn', val_ratio: float = 0.2, seed: int = 42):
    #加载CIFAR-10数据集。对fcnn的train使用数据增强
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if model_name == 'linear':
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            #原始像素值范围：[0, 1]
            #变换公式：x_normalized = (x - mean) / std
            #(0 - 0.5)/0.5 = -1，(1 - 0.5)/0.5 = 1，最终范围：[-1, 1]
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    #为FCNN和CNN使用数据增强，提升模型泛化能力
    else:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4), #随机裁剪（带填充）
            transforms.RandomHorizontalFlip(), #随机水平翻转
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))        
        ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    #完整训练集，带增强，用于构建训练子集
    full_trainset_aug = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform
    )
    n_total = len(full_trainset_aug)  #50000
    n_val = int(n_total * val_ratio)  #20%做验证集
    n_train = n_total - n_val

    gen = torch.Generator().manual_seed(seed)
    indices = list(range(n_total))
    train_idx, val_idx = random_split(indices, [n_train, n_val], generator=gen)
    #训练子集：使用带增强的数据
    train_subset = torch.utils.data.Subset(full_trainset_aug, train_idx.indices if hasattr(train_idx, 'indices') else train_idx)

    #验证子集：使用不增强的数据
    full_trainset_eval = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=eval_transform
    )
    val_subset = torch.utils.data.Subset(full_trainset_eval, val_idx.indices if hasattr(val_idx, 'indices') else val_idx)

    trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
    valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2)
    #加载测试集
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=eval_transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    return trainloader, valloader, testloader

def evaluate_on_loader(model, loader, criterion=None):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss_sum += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    avg_loss = (loss_sum / total) if (criterion is not None and total > 0) else 0.0
    acc = 100.0 * correct / total if total > 0 else 0.0
    return avg_loss, acc

def train(model, criterion, optimizer, scheduler, trainloader, valloader, args):
    '''
    Model training function
    input: 
        model: linear classifier or full-connected neural network classifier
        loss_function: Cross-entropy loss
        optimizer: Adamw or SGD
        scheduler: step or cosine
        args: configuration
    '''
    # create dataset

    # create dataloader

    # for-loop 
        # train
            # get the inputs; data is a list of [inputs, labels]

            # zero the parameter gradients

            # forward

            # loss backward

            # optimize

        # adjust learning rate

        # test
            # forward
            # calculate accuracy

    # save checkpoint (Tutorial: https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    #创建TensorBoard记录器，用于可视化训练过程
    writer = SummaryWriter(f'runs/{args.model}_{args.optimizer}_{args.scheduler}_h{args.hidden_dim}_lr{args.learning_rate}_wd{args.weight_decay}')
    num_epochs = args.epochs
    #记录最佳准确率
    best_acc = 0.0
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_running_loss = 0.0
        epoch_samples = 0

        for inputs, labels in trainloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size = inputs.size(0)
            epoch_running_loss += loss.item() * batch_size
            epoch_samples += batch_size
        
        scheduler.step()
        epoch_train_loss = epoch_running_loss / epoch_samples

        #验证评估
        val_loss, val_acc = evaluate_on_loader(model, valloader, criterion)

        writer.add_scalar('Loss/train', epoch_train_loss, epoch + 1)
        writer.add_scalar('Loss/val', val_loss, epoch + 1)
        writer.add_scalar('Accuracy/val', val_acc, epoch + 1)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch + 1)

        print(f'Epoch [{epoch+1}/{num_epochs}], Val Accuracy: {val_acc:.2f}%, Val Loss: {val_loss:.4f}, Train Loss: {epoch_train_loss:.4f}')

        #按验证准确率保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'best_{args.model}_{args.optimizer}_{args.scheduler}_lr{args.learning_rate}_h{args.hidden_dim}_wd{args.weight_decay}.pth'
            )
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': val_acc,
                'args': vars(args)
            }
            torch.save(checkpoint, checkpoint_path)
            print(f'Saved best checkpoint to {checkpoint_path} (val_accuracy={val_acc:.2f}%)')
    writer.close()
    print(f'Training complete. Best Val Accuracy: {best_acc:.2f}%')

def test(model, testloader, args):
    '''
    input: 
        model: linear classifier or full-connected neural network classifier
        loss_function: Cross-entropy loss
    '''
    # load checkpoint (Tutorial: https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)
    # create testing dataset
    # create dataloader
    # test
        # forward
        # calculate accuracy
    checkpoint_path = f'checkpoints/best_{args.model}_{args.optimizer}_{args.scheduler}_lr{args.learning_rate}_h{args.hidden_dim}_wd{args.weight_decay}.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    #将保存的模型参数加载到当前模型架构中
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = evaluate_on_loader(model, testloader, criterion=nn.CrossEntropyLoss())
    print(f'Test Accuracy: {test_acc:.2f}%')
    
    classes = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')
    class_correct = [0 for _ in range(10)]
    class_total = [0 for _ in range(10)]
    model.eval()
    with torch.no_grad():
        for images, labels in testloader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            eq = (predicted == labels)
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += int(eq[i].item())
                class_total[label] += 1
    for i in range(10):
        print(f'Accuracy of {classes[i]}: {100.0 * class_correct[i] / class_total[i]:.2f}%')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='The configs')

    parser.add_argument('--run', type=str, default='train')
    parser.add_argument('--model', type=str, default='linear')
    parser.add_argument('--optimizer', type=str, default='adamw')
    parser.add_argument('--scheduler', type=str, default='step')
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    #加载CIFAR-10数据集
    print("Loading CIFAR-10 dataset...")
    trainloader, valloader, testloader = get_cifar10_data(
        batch_size=args.batch_size,
        model_name=args.model,
        val_ratio=0.2,
        seed=args.seed
    )
    print("Dataset loaded successfully!")
    
    input_dim = 3 * 32 * 32
    output_dim = 10    
    # create model
    if args.model == 'linear':
        model = LinearClassifier(input_dim, output_dim)
    elif args.model == 'fcnn':
        #FCNN需要指定hidden_dim和dropout
        model = FCNN(input_dim, args.hidden_dim, output_dim, dropout=0.3)
    else: 
        raise AssertionError

    # create optimizer
    if args.optimizer == 'adamw':
        # create Adamw optimizer
        optimizer = optim.AdamW(
            model.parameters(), 
            lr=args.learning_rate, 
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'sgd':
        # create SGD optimizer
        #SGD优化器：带动量的随机梯度下降
        optimizer = optim.SGD(
            model.parameters(), 
            lr=args.learning_rate, 
            momentum=0.9, #动量系数，加速收敛
            weight_decay=args.weight_decay
        )
    else:
        raise AssertionError
    
    # create scheduler
    if args.scheduler == 'step':
        #StepLR：每隔固定epoch将学习率乘以gamma
        #步长为总epoch数的1/3
        #每次衰减为原来的0.1倍
        # create torch.optim.lr_scheduler.StepLR scheduler
        scheduler = optim.lr_scheduler.StepLR(optimizer, 
                step_size=max(1, args.epochs // 3), gamma=0.1)
    elif args.scheduler == 'cosine':
        #CosineAnnealingLR：学习率按余弦曲线衰减
        # create torch.optim.lr_scheduler.CosineAnnealingLR scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                T_max=args.epochs)
    else:
        raise AssertionError
    
    #定义损失函数为交叉熵损失，适用于多分类问题
    criterion = nn.CrossEntropyLoss()

    if args.run == 'train':
        train(model, criterion, optimizer, scheduler, trainloader, valloader, args)
    elif args.run == 'test':
        test(model, testloader, args)
    else: 
        raise AssertionError
    
# You need to implement training and testing function that can choose model, optimizer, scheduler and so on by command, such as:
# python main.py --run=train --model=fcnn --optimizer=adamw --scheduler=step
