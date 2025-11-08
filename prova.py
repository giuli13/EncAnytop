import torch
from model.encode_all import EncodeAnyTop

def get_args_autoencoder():
    njoints = 23
    nfeats = 1
    max_joints=143 #irrelevant
    feature_len=13 #irrelevant
    cond_mode = 'object_type'
    feature_len=13


    return {'njoints': njoints, 'nfeats': nfeats, 'lr': 1e-4,
            'latent_dim': 128, 'ff_size': 1024, 'num_layers': 0, 'num_heads': 4,
            'dropout': 0.1, 'activation': "gelu", 'cond_mode': cond_mode,
            'cond_mask_prob': .1, 'max_joints': max_joints, 
            'feature_len':feature_len,  'skip_t5': True, 'value_emb': False, 'root_input_feats': 13}


motion_encoder_ckp = "/home/giulia.martinelli-2/Code/pretrain_network/lightning_logs/epoch=0-step=55.ckpt" 
ckpt = torch.load(motion_encoder_ckp, map_location="cpu")
sd = ckpt.get("state_dict", ckpt)

model = EncodeAnyTop(**get_args_autoencoder()).cuda()
msd = model.state_dict()

# keep overlapping keys with same shape
keep = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
missing = [k for k in msd if k not in keep]
unexpected = [k for k in sd if k not in msd]

print(f"Will load {len(keep)} tensors; missing={len(missing)}; unexpected={len(unexpected)}")

msd.update(keep)
model.load_state_dict(msd, strict=False)   # loads what matched, leaves the rest as init
motion_encoder = model

motion_encoder = EncodeAnyTop.load_from_checkpoint(
    motion_encoder_ckp,
    strict=False,    # <- avoid hard error
    **get_args_autoencoder()
).cuda()

msd = EncodeAnyTop(**get_args_autoencoder()).state_dict()
only_in_ckpt = [k for k in sd if k not in msd]
only_in_model = [k for k in msd if k not in sd]
mismatch_shape = [k for k in sd if k in msd and sd[k].shape != msd[k].shape]

print("only_in_ckpt:", len(only_in_ckpt))
print("only_in_model:", len(only_in_model))
print("mismatch_shape:", len(mismatch_shape))

