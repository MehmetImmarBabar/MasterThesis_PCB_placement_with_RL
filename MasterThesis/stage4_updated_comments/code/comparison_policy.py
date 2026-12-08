"""Parameter-matched ablation: retain node encoder, remove message passing."""
import torch
from gnn_policy import PCBGNNExtractor,DynamicPCBGNNExtractor,DynamicPCBGNNExtractor1L,STATIC_ENCODER_VERSION,DYNAMIC_ENCODER_VERSION


class PCBNoMessageExtractor(PCBGNNExtractor):
    def forward(self, observations):
        # Identity adjacency turns the same three GCN layers into a shared
        # per-node MLP. Same features, pooling, initialization and parameter count.
        obs = dict(observations)
        adjacency = obs["adj_norm"]
        identity = torch.eye(adjacency.shape[-1], device=adjacency.device,
                             dtype=adjacency.dtype)
        obs["adj_norm"] = identity.expand_as(adjacency)
        return super().forward(obs)


class DynamicPCBNoMessageExtractor(DynamicPCBGNNExtractor):
    """Same dynamic features and parameters; identity adjacency removes messages."""
    def forward(self,observations):
        obs=dict(observations)
        adjacency=obs['adj_norm']
        obs['adj_norm']=torch.eye(adjacency.shape[-1],device=adjacency.device,
                                 dtype=adjacency.dtype).expand_as(adjacency)
        return super().forward(obs)


def extractor_for(encoder,version=STATIC_ENCODER_VERSION):
    if version==DYNAMIC_ENCODER_VERSION:
        if encoder=='gnn':
            return DynamicPCBGNNExtractor
        if encoder=='gnn_1layer':
            return DynamicPCBGNNExtractor1L
        return DynamicPCBNoMessageExtractor
    if version==STATIC_ENCODER_VERSION:
        return PCBGNNExtractor if encoder=='gnn' else PCBNoMessageExtractor
    raise ValueError(f'Unsupported encoder version {version!r}')
