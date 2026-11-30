weight = None
resume = False
evaluate = True
test_only = False
seed = 31
save_path = 'exp/helios/A3-BIM'
num_worker = 8
batch_size = 6
gradient_accumulation_steps = 1
batch_size_val = None
batch_size_test = None
epoch = 800
eval_epoch = 100
clip_grad = None
sync_bn = False
enable_amp = True
amp_dtype = 'float16'
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = False
enable_wandb = False
wandb_project = 'pointcept'
wandb_key = None
mix_prob = 0.8
param_dicts = [dict(keyword='block', lr=0.0004)]
hooks = [
    dict(type='CheckpointLoader'),
    dict(type='ModelHook'),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='SemSegEvaluator'),
    dict(type='CheckpointSaver', save_freq=None)
]
train = dict(type='DefaultTrainer')
test = dict(type='SemSegTester', verbose=True)
model = dict(
    type='NSAISegmentorV2',
    num_classes=13,
    backbone_out_channels=64,
    backbone=dict(
        type='PT-v3m1',
        in_channels=3,
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        enc_mode=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=False,
        pdnorm_adaptive=False,
        pdnorm_affine=True),
    criteria=[
        dict(
            type='CrossEntropyLoss',
            loss_weight=1.0,
            ignore_index=-1,
            weight=[
                0.1593, 0.4655, 0.4256, 0.4701, 0.5113, 0.378, 1.0, 0.377,
                0.1072, 0.8096, 0.9193, 0.0623, 0.9611
            ]),
        dict(
            type='LovaszLoss',
            mode='multiclass',
            loss_weight=1.0,
            ignore_index=-1)
    ],
    gpl_loss_weight=0.1,
    cge=dict(
        sigma=0.05, sinkhorn_iters=3, momentum=0.9999, stable_sinkhorn=True),
    bim_points_path='data/helios/bim_points.pt',
    warmstart_step=100,
    ltn_loss_weight=0.1,
    ltn=dict(
        phase=4,
        k=20,
        p=2.0,
        kappa=10.0,
        tau_high=0.7,
        tau_low=0.3,
        tau_small=50,
        radius_for_density=0.1,
        max_pairs=4096,
        pair_radius=0.5,
        lin_threshold=0.3,
        tau_large_cs=0.15,
        tau_small_cs=0.04,
        pair_rule_mode='single_direction'))
optimizer = dict(type='AdamW', lr=0.004, weight_decay=0.05)
scheduler = dict(
    type='OneCycleLR',
    max_lr=[0.004, 0.0004],
    pct_start=0.05,
    anneal_strategy='cos',
    div_factor=10.0,
    final_div_factor=1000.0)
dataset_type = 'DefaultDataset'
data_root = 'data/helios'
data = dict(
    num_classes=13,
    ignore_index=-1,
    names=('Beam', 'Cable_Tray', 'Ceiling', 'Clutter', 'Column', 'Door',
           'Drainage_pipe', 'Duct', 'Floor', 'Pipe', 'Sprinkler', 'Wall',
           'Window'),
    train=dict(
        type='DefaultDataset',
        split='train',
        data_root='data/helios',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='RandomDropout',
                dropout_ratio=0.3,
                dropout_application_ratio=0.2),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.5),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.002, clip=0.02),
            dict(
                type='ElasticDistortion',
                distortion_params=[[0.2, 0.2], [0.8, 0.8]]),
            dict(
                type='GridSample',
                grid_size=0.025,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='SphereCrop', point_max=120000, mode='random'),
            dict(type='CenterShift', apply_z=False),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment'),
                feat_keys=('coord', ))
        ],
        test_mode=False,
        loop=8),
    val=dict(
        type='DefaultDataset',
        split='val',
        data_root='data/helios',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='Copy', keys_dict=dict(segment='origin_segment')),
            dict(
                type='GridSample',
                grid_size=0.025,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True,
                return_inverse=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'origin_segment',
                      'inverse'),
                feat_keys=('coord', ))
        ],
        test_mode=False),
    test=dict(
        type='DefaultDataset',
        split='test',
        data_root='data/helios',
        transform=[dict(type='CenterShift', apply_z=True)],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type='GridSample',
                grid_size=0.025,
                hash_type='fnv',
                mode='test',
                return_grid_coord=True),
            crop=None,
            save_path='exp/inference/default',
            post_transform=[
                dict(type='CenterShift', apply_z=False),
                dict(type='ToTensor'),
                dict(
                    type='Collect',
                    keys=('coord', 'grid_coord', 'index'),
                    feat_keys=('coord', ))
            ],
            aug_transform=[[{
                'type': 'RandomScale',
                'scale': [1.0, 1.0]
            }]])))
