
import torch
import torch.nn as nn
import torch.nn.functional as F
from gcl import GCL


class MOSAIC(nn.Module):
    def __init__(self, in_channels, num_classes, config, args):
        super(MOSAIC, self).__init__()
        self.config = config
        self.num_classes = num_classes
        self.encoder = GCL(in_channels, config)
        indim = config['cl_hdim']
        self.T = 1
        self.dist_net = SimNet(indim, shared_proj=self.encoder.disc.proj)
        self.classifier = nn.Linear(indim, num_classes)

        self.c = None
        self.class_centroids = None

        self.mask_rate = config.get('mask_rate', 0.2)
        self.num_masks_detect = config.get('num_masks_detect', 5)

        self.log_sigma_cl = nn.Parameter(torch.zeros(1))
        self.log_sigma_cls = nn.Parameter(torch.zeros(1))
        self.log_sigma_micro = nn.Parameter(torch.zeros(1))
        self.log_sigma_meso = nn.Parameter(torch.zeros(1))

        self.register_buffer('macro_mean', torch.tensor(0.0))
        self.register_buffer('macro_std', torch.tensor(1.0))
        self.register_buffer('meso_mean', torch.tensor(0.0))
        self.register_buffer('meso_std', torch.tensor(1.0))
        self.register_buffer('micro_mean', torch.tensor(0.0))
        self.register_buffer('micro_std', torch.tensor(1.0))

        self.reset_parameters()

    def get_train_weight(self, log_sigma):
        precision = 0.5 * torch.exp(-2 * log_sigma)
        reg = log_sigma
        return precision, reg

    @torch.no_grad()
    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.dist_net.reset_parameters()
        self.classifier.reset_parameters()

    def mask_features(self, x, mask_rate=None):
        if mask_rate is None:
            mask_rate = self.mask_rate
        mask = (torch.rand(x.shape, device=x.device) > mask_rate).float()
        return x * mask / (1.0 - mask_rate)

    def encode_masked(self, dataset, mask_rate=None):
        x_original = dataset.x
        dataset.x = self.mask_features(x_original, mask_rate)
        z_masked = self.encoder.embed(dataset)
        dataset.x = x_original
        return z_masked

    def sample_centroid(self, h, tau):
        initial_center = h.mean(dim=0)
        distances = torch.sum((h - initial_center.unsqueeze(0)) ** 2, dim=1)
        weights = torch.softmax(-distances / tau, dim=0)
        return (h * weights.view(-1, 1)).sum(dim=0)

    def compute_class_centroids(self, embed, y, train_idx):
        class_centroids = []
        for c in range(self.num_classes):
            mask = (y[train_idx] == c)
            if mask.sum() > 0:
                centroid = embed[train_idx][mask].mean(dim=0)
            else:
                centroid = embed[train_idx].mean(dim=0)
            class_centroids.append(centroid)
        return torch.stack(class_centroids)

    def forward(self, dataset):
        return self.encoder(dataset)

    def classify(self, dataset, node_idx):
        z = self.encoder.embed(dataset)
        return self.classifier(z[node_idx].detach())

    @torch.no_grad()
    def calibrate(self, dataset_ind):
        train_idx = dataset_ind.splits['train']
        y = dataset_ind.y
        z = self.encoder.embed(dataset_ind)

        self.c = self.sample_centroid(z[train_idx], self.T)
        self.class_centroids = self.compute_class_centroids(z, y, train_idx)

        z_train = z[train_idx]

        macro_scores = -self.dist_net(z_train, self.c).squeeze()

        dists_to_classes = torch.cdist(
            z_train.unsqueeze(0), self.class_centroids.unsqueeze(0)
        ).squeeze(0)
        meso_scores = -dists_to_classes.min(dim=1)[0]

        micro_dists_all = []
        for _ in range(self.num_masks_detect):
            z_masked = self.encode_masked(dataset_ind, self.mask_rate)
            dist = ((z_train - z_masked[train_idx]) ** 2).mean(dim=1)
            micro_dists_all.append(dist)
        micro_scores = -torch.stack(micro_dists_all).mean(dim=0)

        self.macro_mean = macro_scores.mean()
        self.macro_std = macro_scores.std().clamp(min=1e-8)
        self.meso_mean = meso_scores.mean()
        self.meso_std = meso_scores.std().clamp(min=1e-8)
        self.micro_mean = micro_scores.mean()
        self.micro_std = micro_scores.std().clamp(min=1e-8)

    @torch.no_grad()
    def detect(self, dataset, node_idx):
        z = self.encoder.embed(dataset)
        z_nodes = z[node_idx]

        macro_score = -self.dist_net(z_nodes, self.c).squeeze()
        macro_score = (macro_score - self.macro_mean) / self.macro_std

        if self.class_centroids is not None:
            dists_to_classes = torch.cdist(
                z_nodes.unsqueeze(0), self.class_centroids.unsqueeze(0)
            ).squeeze(0)
            meso_score = -dists_to_classes.min(dim=1)[0]
        else:
            meso_score = torch.zeros(z_nodes.size(0), device=z_nodes.device)
        meso_score = (meso_score - self.meso_mean) / self.meso_std

        micro_dists_all = []
        for _ in range(self.num_masks_detect):
            z_masked = self.encode_masked(dataset, self.mask_rate)
            dist = ((z_nodes - z_masked[node_idx]) ** 2).mean(dim=1)
            micro_dists_all.append(dist)
        micro_score = -torch.stack(micro_dists_all).mean(dim=0)
        micro_score = (micro_score - self.micro_mean) / self.micro_std

        return micro_score + meso_score + macro_score

    def loss_compute(self, dataset_ind, dataset_ood=None, reduction='mean'):
        train_idx = dataset_ind.splits['train']
        y = dataset_ind.y

        embed_pos, embed_neg = self.forward(dataset_ind)

        centroid = self.sample_centroid(embed_pos, self.T)
        self.c = centroid.detach()

        classify_loss = F.cross_entropy(self.classifier(embed_pos[train_idx]), y[train_idx])
        cl_loss = self.encoder.loss_compute(embed_pos, embed_neg, self.c)

        self.class_centroids = self.compute_class_centroids(embed_pos.detach(), y, train_idx)

        meso_loss = 0.0
        for c in range(self.num_classes):
            mask = (y[train_idx] == c)
            if mask.sum() > 0:
                class_embed = embed_pos[train_idx][mask]
                class_centroid = self.class_centroids[c].unsqueeze(0)
                meso_loss += F.mse_loss(class_embed, class_centroid.expand_as(class_embed))
        meso_loss = meso_loss / self.num_classes

        z_masked = self.encode_masked(dataset_ind, self.mask_rate)
        micro_loss = F.mse_loss(z_masked[train_idx], embed_pos[train_idx].detach())

        w_cl, reg_cl = self.get_train_weight(self.log_sigma_cl)
        w_cls, reg_cls = self.get_train_weight(self.log_sigma_cls)
        w_micro, reg_micro = self.get_train_weight(self.log_sigma_micro)
        w_meso, reg_meso = self.get_train_weight(self.log_sigma_meso)

        total_loss = (w_cl * cl_loss + reg_cl +
                      w_cls * classify_loss + reg_cls +
                      w_micro * micro_loss + reg_micro +
                      w_meso * meso_loss + reg_meso)

        return total_loss


class SimNet(nn.Module):
    def __init__(self, hidden_channels, shared_proj=None):
        super(SimNet, self).__init__()
        self.hid_proj = shared_proj

    def reset_parameters(self):
        pass

    def forward(self, x, c):
        x_proj = self.hid_proj(x)
        cos_sim = F.cosine_similarity(x_proj, c, dim=-1, eps=1e-8)
        return (1 - cos_sim.unsqueeze(-1)).squeeze()

