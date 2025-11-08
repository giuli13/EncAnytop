import torch
torch.cuda.empty_cache()
import torch.nn as nn
from model.motion_transformer_enc import GraphMotionDecoderLayer, GraphMotionDecoder
from pytorch_lightning import LightningModule
import numpy as np
from einops import rearrange


def create_sin_embedding(positions: torch.Tensor, dim: int, max_period: float = 10000,
                         dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create sinusoidal positional embedding, with shape `[B, T, C]`.

    Args:
        positions (torch.Tensor): LongTensor of positions.
        dim (int): Dimension of the embedding.
        max_period (float): Maximum period of the cosine/sine functions.
        dtype (torch.dtype or str): dtype to use to generate the embedding.
    Returns:
        torch.Tensor: Sinusoidal positional embedding.
    """
    # We aim for BTC format
    assert dim % 2 == 0
    half_dim = dim // 2
    positions = positions.to(dtype)
    adim = torch.arange(half_dim, device=positions.device, dtype=dtype).view(1, 1, -1)
    max_period_tensor = torch.full([], max_period, device=positions.device, dtype=dtype)  # avoid sync point
    phase = positions / (max_period_tensor ** (adim / (half_dim - 1)))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)

class EncodeAnyTop(LightningModule):
    def __init__(self, max_joints, feature_len,
                 latent_dim=256, ff_size=1024, num_layers=8, num_heads=4, dropout=0.1,
                 activation="gelu", t5_out_dim = 512, root_input_feats=13,
                 **kargs):
        super().__init__()

        self.max_joints = max_joints
        self.feature_len = feature_len
        self.latent_dim = latent_dim
        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.activation = activation
        self.input_feats = self.feature_len
        self.root_input_feats = root_input_feats
        self.cond_mode = kargs.get('cond_mode', 'no_cond')
        self.cond_mask_prob = kargs.get('cond_mask_prob', 0.)
        self.value_emb=kargs.get('value_emb', False)
        self.lr = kargs.get('lr')

        self.input_process = InputProcess(self.input_feats, self.root_input_feats, self.latent_dim)

        print("Graph transformer init")
        self.seqTransDecoderLayer = GraphMotionDecoderLayer(d_model=self.latent_dim,
                                                            nhead=self.num_heads,
                                                            dim_feedforward=self.ff_size,
                                                            dropout=self.dropout,
                                                            activation=self.activation)
        self.seqTransDecoder = GraphMotionDecoder(self.seqTransDecoderLayer,
                                                        num_layers=self.num_layers, value_emb=self.value_emb)
            
        
        self.output_process = OutputProcess(self.feature_len, self.root_input_feats, self.max_joints, self.latent_dim)

        self.mse_loss = nn.MSELoss()


    def forward(self, x, y, get_layer_activation=-1):

        bs, njoints, nfeats, nframes = x.shape
        x = self.input_process(x, y) # applies linear layer on each frame to convert it to latent dim
        joints_mask = y['joints_mask'].to(x.device)
        temp_mask = y['mask'].to(x.device)
        
        spatial_mask = 1.0 - joints_mask[:, 0, 0, 1:, 1:]
        spatial_mask = spatial_mask.unsqueeze(1).unsqueeze(1).repeat(1, nframes , self.num_heads, 1, 1).reshape(-1,self.num_heads, njoints, njoints)
        temporal_mask = 1.0 - temp_mask[:,:,:,1:,1:].repeat(1, njoints, self.num_heads, 1, 1).reshape(-1, nframes, nframes).float()
        spatial_mask[spatial_mask == 1.0] = -1e9
        temporal_mask[temporal_mask == 1.0] = -1e9
        
        
        output = self.seqTransDecoder(tgt=x, memory=None, spatial_mask=spatial_mask, temporal_mask = temporal_mask, y=y, get_layer_activation=get_layer_activation)
        if get_layer_activation > -1 and get_layer_activation < self.num_layers:
            activations = output[1]
            output=output[0]
        output = self.output_process(output) # Applies linear layer on each frame to convert it back to feature len dim  [b,J,d,F] d=13
        if get_layer_activation > -1 and get_layer_activation < self.num_layers:
            return output, activations
        
        return output
    
    @torch.no_grad()
    def embed(self, x, y, get_layer_activation: int = -1, out_format: str = "BJCF"):
        """
        Returns the latent embedding right BEFORE OutputProcess.
        - x: [B, J, d, F]
        - y: dict with masks as in forward
        - get_layer_activation: same as in forward; if 0..num_layers-1, also returns that layer’s acts
        - out_format: "FBJC" to keep decoder native shape, or "BJCF" (default) for convenience
        Returns:
          latent if get_layer_activation < 0
          (latent, activations) otherwise
        """
        self.eval()
        B, J, d, F = x.shape

        # ---- same mask prep as in forward ----
        x_in = self.input_process(x, y)  # [F, B, J, C]
        joints_mask = y['joints_mask'].to(x.device)
        temp_mask = y['mask'].to(x.device)

        spatial_mask = 1.0 - joints_mask[:, 0, 0, 1:, 1:]
        spatial_mask = spatial_mask.unsqueeze(1).unsqueeze(1).repeat(1, F, self.num_heads, 1, 1) \
                                       .reshape(-1, self.num_heads, J, J)
        temporal_mask = 1.0 - temp_mask[:, :, :, 1:, 1:].repeat(1, J, self.num_heads, 1, 1) \
                                       .reshape(-1, F, F).float()
        spatial_mask[spatial_mask == 1.0] = -1e9
        temporal_mask[temporal_mask == 1.0] = -1e9

        out = self.seqTransDecoder(
            tgt=x_in, memory=None,
            spatial_mask=spatial_mask, temporal_mask=temporal_mask,
            y=y, get_layer_activation=get_layer_activation
        )

        activations = None
        if isinstance(out, tuple):
            latent, activations = out   # latent: [F, B, J, C]
        else:
            latent = out                # [F, B, J, C]

        if out_format.upper() == "BJCF":
            latent = latent.permute(1, 2, 3, 0).contiguous()  # -> [B, J, C, F]

        return (latent, activations) if activations is not None else latent


    def training_step(self, batch, batch_idx):
        x = batch[0].cuda() ### motion [b,J,d,F] d = 13 features
        y = batch[-1]['y']

        rand_index = torch.tensor(np.sort(np.random.choice(list(range(143)), 100, replace=False)))
        x[:,rand_index,:,:] = torch.zeros(x[:,rand_index,:,:].size(), device="cuda")
        keep_index = [item for item in np.array(range(x.shape[1])) if item not in rand_index]

        output = self(x,y) #[b,J,d,F] d=13

        output = rearrange(output, 'b j d f -> b f j d')
        x = rearrange(x, 'b j d f -> b f j d')

        total_generated = torch.zeros(output.shape).bfloat16().cuda()
        total_generated = total_generated.clone()
        total_generated[:,:,rand_index,:] = output[:,:,rand_index,:]
        total_generated[:,:,keep_index,:] = x[:,:,keep_index,:].bfloat16()

        prediction = rearrange(total_generated, 'b f j d -> b (d f j)')
        gt = rearrange(x, 'b f j d -> b (d f j)')

        loss = self.mse_loss(prediction,gt)
        self.log("Training/loss", loss, prog_bar=True)

        return loss
    
    def validation_step(self, batch, batch_idx):
        x = batch[0].cuda() ### motion [b,J,d,F] d = 13 features
        y = batch[-1]['y']

        rand_index = torch.tensor(np.sort(np.random.choice(list(range(143)), 100, replace=False)))
        x[:,rand_index,:,:] = torch.zeros(x[:,rand_index,:,:].size(), device="cuda")
        keep_index = [item for item in np.array(range(x.shape[1])) if item not in rand_index]

        output = self(x,y) #[b,J,d,F] d=13

        output = rearrange(output, 'b j d f -> b f j d')
        x = rearrange(x, 'b j d f -> b f j d')

        total_generated = torch.zeros(output.shape).bfloat16().cuda()
        total_generated = total_generated.clone()
        total_generated[:,:,rand_index,:] = output[:,:,rand_index,:]
        total_generated[:,:,keep_index,:] = x[:,:,keep_index,:].bfloat16()

        prediction = rearrange(total_generated, 'b f j d -> b (d f j)')
        gt = rearrange(x, 'b f j d -> b (d f j)')

        loss = self.mse_loss(prediction,gt)
        self.log("Validation/loss", loss, prog_bar=True)

        return loss


        

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=opt, gamma=0.95)

        return [opt], [scheduler]

# in the case of GMDM, the input process is as follows: 
# embed each joint of each frame of each motion in batch by the same MLP, separately ! 
class InputProcess(nn.Module):
    def __init__(self, input_feats, root_input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.root_input_feats = root_input_feats
        self.root_embedding = nn.Linear(self.root_input_feats, self.latent_dim)
        self.tpos_root_embedding = nn.Linear(self.root_input_feats, self.latent_dim)
        self.joint_embedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x, y):
        # x.shape = [batch_size, joints, 13, frames]
        crop_start_ind = y['crop_start_ind'].to(x.device)
        lengths = y['lengths'].long().to(x.device)
        
        x = x.permute(3, 0, 1, 2) # [frames, batch_size, n_joints, features_len]
        
        all_joints_except_root = self.joint_embedding(x[:, :, 1:])
        root_data = self.root_embedding(x[:, :, 0:1])
        
        x_embedded = torch.cat([root_data, all_joints_except_root], dim=2) 
        
        x = x_embedded
        
        positions = torch.arange(x.shape[0], device=x.device).view(1, -1, 1).repeat(x.shape[1], 1, 1)
        positions = positions + crop_start_ind.to(x.device).view(-1, 1, 1)
        pos_emb = create_sin_embedding(positions, self.latent_dim)[0]

        return x + pos_emb.unsqueeze(1).unsqueeze(1)

class OutputProcess(nn.Module):
    def __init__(self, feature_len, root_feature_len, max_joints, latent_dim):
        super().__init__()
        self.feature_len = feature_len
        self.max_joints = max_joints
        self.latent_dim = latent_dim
        self.root_feature_len = root_feature_len
        self.root_dembedding = nn.Linear(self.latent_dim, self.root_feature_len)
        self.joint_dembedding = nn.Linear(self.latent_dim, self.feature_len)

    def forward(self, output):
        # output shape [frames, batch_size, joints, latent_dim]
        root_data = self.root_dembedding(output[:, :, 0])
        all_joints = self.joint_dembedding(output[:, :, 1:])
        output = torch.cat([root_data.unsqueeze(2), all_joints], dim=-2)
        output = output.permute(1, 2, 3, 0)  # [bs, njoints, nfeats, nframes]
        return output
