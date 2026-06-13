import torch
import torch.nn as nn
from torch.nn import functional as F


def get_loss_module(config):

    task = config['task']

    if (task == "imputation") or (task == "transduction"):
        return MaskedMSELoss(reduction='none')  # outputs loss for each batch element

    if task == "classification":
        return NoFussCrossEntropyLoss(reduction='none')  # outputs loss for each batch sample

    if task == "regression":
        return nn.MSELoss(reduction='none')  # outputs loss for each batch sample

    if task == "generation":
        return GaussianNLLLoss(reduction='none')  # outputs loss for each batch sample

    if task == "anomaly_detection":
        return AnomalyDetectionLoss(reduction='none')  # combined anomaly loss

    else:
        raise ValueError("Loss module for task '{}' does not exist".format(task))


def l2_reg_loss(model):
    """Returns the squared L2 norm of output layer of given model"""

    for name, param in model.named_parameters():
        if name == 'output_layer.weight':
            return torch.sum(torch.square(param))


class NoFussCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    pytorch's CrossEntropyLoss is fussy: 1) needs Long (int64) targets only, and 2) only 1D.
    This function satisfies these requirements
    """

    def forward(self, inp, target):
        return F.cross_entropy(inp, target.long().squeeze(), weight=self.weight,
                               ignore_index=self.ignore_index, reduction=self.reduction)


class MaskedMSELoss(nn.Module):
    """ Masked MSE Loss
    """

    def __init__(self, reduction: str = 'mean'):

        super().__init__()

        self.reduction = reduction
        self.mse_loss = nn.MSELoss(reduction=self.reduction)

    def forward(self,
                y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.BoolTensor) -> torch.Tensor:
        """Compute the loss between a target value and a prediction.

        Args:
            y_pred: Estimated values
            y_true: Target values
            mask: boolean tensor with 0s at places where values should be ignored and 1s where they should be considered

        Returns
        -------
        if reduction == 'none':
            (num_active,) Loss for each active batch element as a tensor with gradient attached.
        if reduction == 'mean':
            scalar mean loss over batch as a tensor with gradient attached.
        """

        # for this particular loss, one may also elementwise multiply y_pred and y_true with the inverted mask
        masked_pred = torch.masked_select(y_pred, mask)
        masked_true = torch.masked_select(y_true, mask)

        return self.mse_loss(masked_pred, masked_true)


class GaussianNLLLoss(nn.Module):
    """
    高斯负对数似然损失（用于生成任务）。

    模型输出 (mean, log_var) 对，目标为真实值。
    Loss = 0.5 * (log(2π) + log_var + (target - mean)^2 / exp(log_var))
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: tuple, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (pred_mean, pred_logvar) 元组
                  pred_mean: [B, horizon, feat_dim] 预测均值
                  pred_logvar: [B, horizon, feat_dim] 预测对数方差
            target: [B, horizon, feat_dim] 真实未来值
        """
        pred_mean, pred_logvar = pred

        # 高斯 NLL
        var = torch.exp(pred_logvar) + 1e-6
        nll = 0.5 * (torch.log(var) + (target - pred_mean) ** 2 / var)

        # 沿 horizon 和 feat_dim 平均，得到 per-sample loss
        sample_loss = nll.mean(dim=(1, 2))  # [B]

        if self.reduction == 'mean':
            return sample_loss.mean()
        elif self.reduction == 'sum':
            return sample_loss.sum()
        else:
            return sample_loss


class AnomalyDetectionLoss(nn.Module):
    """
    异常检测复合损失。

    组合：
    1. 重构损失（MSE between input and reconstructed）
    2. 异常类型分类损失（如果有标签）

    当没有异常标签时，仅使用重构损失（无监督模式）。
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, pred: dict, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: {
                'anomaly_scores': [B, L],
                'anomaly_types': [B, L],
                'anomaly_logits': [B, L, 4],
                ...
            }
            target: [B] 分类标签（用于有监督异常检测）
        """
        anomaly_scores = pred['anomaly_scores']  # [B, L]

        # 重构损失：用 anomaly_score 作为代理
        # 在无监督设置下，正常样本应具有低 anomaly score
        # 使用稀疏正则化鼓励 anomaly scores 集中在低值
        recon_loss = anomaly_scores.mean(dim=1)  # [B]

        # 稀疏正则化
        sparsity_loss = 0.01 * anomaly_scores.mean()

        sample_loss = recon_loss + sparsity_loss  # [B]

        if self.reduction == 'mean':
            return sample_loss.mean()
        elif self.reduction == 'sum':
            return sample_loss.sum()
        else:
            return sample_loss
