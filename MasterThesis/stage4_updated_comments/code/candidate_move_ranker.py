"""Shared candidate scorer with a heuristic prior and board-size-independent head."""
import torch
from torch import nn


class CandidateMoveRanker(nn.Module):
    def __init__(self,space,n_components,extractor):
        super().__init__()
        self.encoder=extractor(space,n_components,latent_dim=16)
        # Current/global embeddings, candidate and relative candidate features,
        # current node features, current and connected-neighbour positions, progress.
        self.head=nn.Sequential(nn.Linear(62,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,obs):
        features=self.encoder(obs)[:,:32]
        batch,nodes,_=obs['node_feats'].shape
        index=obs['current_idx'].long().flatten().clamp(0,nodes-1)
        rows=torch.arange(batch,device=index.device)
        current=obs['node_feats'][rows,index]
        position=obs['positions'][rows,index]
        weights=obs['adj_norm'][rows,index]
        neighbours=(weights[:,:,None]*obs['positions']).sum(dim=1)/weights.sum(dim=1,keepdim=True).clamp_min(1e-6)
        context=torch.cat([features,current,position,neighbours-position,obs['progress']],dim=1)
        candidates=obs['candidates'][:,:28]
        relative=candidates-candidates[:,:1]
        inputs=torch.cat([context[:,None].expand(-1,28,-1),candidates,relative],dim=-1)
        # Shared correction starts at zero; initial choices equal the heuristic.
        return 4*candidates[:,:,4]+self.head(inputs).squeeze(-1)
