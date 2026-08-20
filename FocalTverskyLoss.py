import torch
import torch.nn as nn
from torch.nn import functional as F

ALPHA = 0.7 #Add emphasis on decreaseing FN to avoid overpredicting to the dominant class, generally the background class if the features of interest are not a large proportion of the landscape
BETA = 0.3 
GAMMA = .75 #Adds weight to hard-to-classify pixels

#https://www.kaggle.com/code/bigironsphere/loss-function-library-keras-pytorch/notebook
#https://arxiv.org/abs/1810.07842
#This loss metric is generated as a subclass of nn.Module from PyTorch
class FocalTverskyLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(FocalTverskyLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1, alpha=ALPHA, beta=BETA, gamma=GAMMA):

        num_classes = inputs.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        probs = torch.softmax(inputs, dim=1)
        
        #True Positives, False Positives & False Negatives
        TP = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
        FN = torch.sum(targets_one_hot * (1 - probs), dim=(0, 2, 3))
        FP = torch.sum((1 - targets_one_hot) * probs, dim=(0, 2, 3))

        Tversky = (TP + smooth) / (TP + alpha*FN + beta*FP + smooth)  
        FocalTversky = (1 - Tversky)**gamma
                       
        return FocalTversky.mean()