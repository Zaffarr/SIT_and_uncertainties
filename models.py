"""Eight architectures with monotone quantile head"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers import (Conv2D, Conv2DTranspose, BatchNormalization,
                                     MaxPooling2D, Concatenate, Input, Activation)

from SIT_and_uncertainties.config import IMG_FULL, N_CHANNELS, N_QUANTILES, HEAD_BIAS_INIT, MASK_SCALE, MASK_UPPER_LIMIT


@tf.keras.utils.register_keras_serializable(package="SeaIce")
class MonotoneQuantileHead(tf.keras.layers.Layer):
    """q10 = softplus(raw0); q_i = q_i-1 + softplus(raw_i) (no crossing)"""
    def __init__(self, n_quantiles=N_QUANTILES, bias_init=HEAD_BIAS_INIT, **kwargs):
        super().__init__(**kwargs)
        self.n_quantiles = n_quantiles
        self.bias_init = bias_init
        self._convs = [Conv2D(1, 1, activation=None, bias_initializer=tf.keras.initializers.Constant(bias_init),
                              name=f"q_raw_{i}") for i in range(n_quantiles)]

    def call(self, inputs):
        raws = [conv(inputs) for conv in self._convs]
        qs = [tf.math.softplus(raws[0])]
        for i in range(1, self.n_quantiles):
            qs.append(qs[-1] + tf.math.softplus(raws[i]))
        return tf.concat(qs, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_quantiles": self.n_quantiles, "bias_init": self.bias_init})
        return cfg


@tf.keras.utils.register_keras_serializable(package="SeaIce")
class ChannelSlice(tf.keras.layers.Layer):
    def __init__(self, start, end, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end

    def call(self, inputs):
        return inputs[..., self.start:self.end]

    def compute_output_shape(self, input_shape):
        shape = list(input_shape)
        shape[-1] = self.end - self.start
        return tuple(shape)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"start": self.start, "end": self.end})
        return cfg


@tf.keras.utils.register_keras_serializable(package="SeaIce")
class OneMinus(tf.keras.layers.Layer):
    def call(self, inputs): return 1.0 - inputs


def attach_output_heads(feat, base_filters):
    return MonotoneQuantileHead(n_quantiles=N_QUANTILES, name="quantiles")(feat)


#architecture building blocks
def conv_block(x, filters, dropout_rate=0.0):
    x = Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    if dropout_rate > 0.0:
        x = layers.SpatialDropout2D(dropout_rate)(x)
    return x


def scaled_attention_bottleneck(x):
    C = x.shape[-1]
    dk = max(C // 8, 8)
    q = Conv2D(dk, 1, padding="same")(x)
    k = Conv2D(dk, 1, padding="same")(x)
    v = Conv2D(C,  1, padding="same")(x)
    q_f = layers.Reshape((-1, dk))(q)
    k_f = layers.Reshape((-1, dk))(k)
    v_f = layers.Reshape((-1, C))(v)
    scale = float(dk) ** -0.5
    attn = layers.Dot(axes=-1)([q_f, k_f])
    attn = layers.Rescaling(scale)(attn)
    attn = Activation("softmax")(attn)
    out = layers.Dot(axes=1)([attn, v_f])
    out = layers.Reshape(x.shape[1:])(out)
    return layers.Add()([x, out])


@tf.keras.utils.register_keras_serializable(package="SeaIce")
class LearnedPositionalEmbedding(tf.keras.layers.Layer):
    """Adds a learned positional embedding to a (B, N, D) token sequence"""
    def __init__(self, n_tokens, d_model, **kwargs):
        super().__init__(**kwargs)
        self.n_tokens, self.d_model = n_tokens, d_model

    def build(self, input_shape):
        self.pos = self.add_weight(name="pos", shape=(1, self.n_tokens, self.d_model),
                                   initializer=tf.keras.initializers.RandomNormal(stddev=0.02), trainable=True)
        super().build(input_shape)

    def call(self, x):
        return x + self.pos

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_tokens": self.n_tokens, "d_model": self.d_model})
        return cfg


def spatial_transformer_block(x, d_model, n_heads=4, n_layers=1, name="spatial_tr"):
    C = x.shape[-1]
    H = x.shape[1]
    W = x.shape[2]
    n = H * W
    if C != d_model:
        x = Conv2D(d_model, 1, padding="same", name=f"{name}_in_proj")(x)
    xf = layers.Reshape((n, d_model), name=f"{name}_flatten")(x)
    xf = LearnedPositionalEmbedding(n, d_model, name=f"{name}_pos_emb")(xf)
    for i in range(n_layers):
        attn_out = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model // n_heads,
                                             name=f"{name}_mha_{i}")(xf, xf)
        xf = layers.LayerNormalization(name=f"{name}_ln1_{i}")(layers.Add()([xf, attn_out]))
        ff = layers.Dense(d_model * 4, activation="relu", name=f"{name}_ff1_{i}")(xf)
        ff = layers.Dense(d_model, name=f"{name}_ff2_{i}")(ff)
        xf = layers.LayerNormalization(name=f"{name}_ln2_{i}")(layers.Add()([xf, ff]))
    out = layers.Reshape((H, W, d_model), name=f"{name}_reshape")(xf)
    if C != d_model:
        out = Conv2D(C, 1, padding="same", name=f"{name}_out_proj")(out)
    return out


def attention_gate(skip, gate, inter_channels):
    """Additive attention gate on a skip connection, `gate` is the up-sampled decoder feature at
    the skip resolution; the gate produces a per-pixel coefficient in (0,1) that rescales the skip features"""
    theta = Conv2D(inter_channels, 1, padding="same", use_bias=False)(skip)
    phi = Conv2D(inter_channels, 1, padding="same")(gate)
    f = Activation("relu")(layers.Add()([theta, phi]))
    psi = Conv2D(1, 1, padding="same", activation="sigmoid")(f)  #(B,H,W,1)
    return layers.Multiply()([skip, psi])


def res_block(x, filters):
    """HRNet BasicBlock: two 3x3 conv + BN with an identity (or 1x1-projected) shortcut"""
    sc = x if x.shape[-1] == filters else BatchNormalization()(Conv2D(filters, 1, use_bias=False)(x))
    y = Activation("relu")(BatchNormalization()(Conv2D(filters, 3, padding="same", use_bias=False)(x)))
    y = BatchNormalization()(Conv2D(filters, 3, padding="same", use_bias=False)(y))
    return Activation("relu")(layers.Add()([sc, y]))


def _hr_resample(x, target_h, target_c):
    """Bring branch `x` to spatial size target_h and target_c channels (HRNet exchange unit)"""
    h = x.shape[1]
    if h > target_h:  #downsample: repeated stride-2 3x3 convs
        n = int(round(np.log2(h // target_h)))
        for i in range(n):
            c = target_c if i == n - 1 else x.shape[-1]
            x = Conv2D(c, 3, strides=2, padding="same", use_bias=False)(x)
            x = BatchNormalization()(x)
            if i < n - 1:
                x = Activation("relu")(x)
    else:  #same size or upsample: 1x1 conv (+ bilinear up)
        x = Conv2D(target_c, 1, padding="same", use_bias=False)(x)
        x = BatchNormalization()(x)
        if h < target_h:
            x = layers.UpSampling2D(size=target_h // h, interpolation="bilinear")(x)
    return x


def hrnet_fusion(branches):
    """Every branch receives sum of itself and all other branches resampled to its resolution and width"""
    fused = []
    for i, bi in enumerate(branches):
        terms = [bi] + [_hr_resample(bj, bi.shape[1], bi.shape[-1]) for j, bj in enumerate(branches) if j != i]
        fused.append(Activation("relu")(layers.Add()(terms)))
    return fused


def hrnet_transition(branches, new_channels):
    """Add a new lower resolution branch from the current lowest resolution branch"""
    new = Conv2D(new_channels, 3, strides=2, padding="same", use_bias=False)(branches[-1])
    new = Activation("relu")(BatchNormalization()(new))
    return branches + [new]


def hrnet_module(branches, n_blocks=2):
    """n_blocks residual BasicBlocks inside every branch, followed by one multi-resolution fusion"""
    out = []
    for bb in branches:
        for _ in range(n_blocks):
            bb = res_block(bb, bb.shape[-1])
        out.append(bb)
    return hrnet_fusion(out)


def convnext_block(x, filters):
    shortcut = x
    x = layers.DepthwiseConv2D(7, padding='same')(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = Conv2D(filters * 4, 1, padding='same')(x)
    x = Activation('gelu')(x)
    x = Conv2D(filters, 1, padding='same')(x)
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding='same')(shortcut)
    return layers.Add()([shortcut, x])


def convnext_stage(x, filters, n_blocks=2):
    for _ in range(n_blocks): x = convnext_block(x, filters)
    return x


def modality_encoder(x, base_filters):
    b = base_filters
    c1 = conv_block(x, b)
    p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = conv_block(p2, b*4)
    p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = conv_block(p4, b*16)
    return [c1, c2, c3, c4, c5]


def fuse_skip_level(feats_list, filters):
    return Conv2D(filters, 1, padding='same', activation='relu')(Concatenate()(feats_list))


def cross_modal_attention(feats_list, common_dim=None):
    C = feats_list[0].shape[-1]
    common_dim = common_dim or max(C // 4, 8)
    H, W = feats_list[0].shape[1], feats_list[0].shape[2]
    kv_tokens = [layers.Reshape((-1, common_dim))(Conv2D(common_dim, 1, padding='same')(f)) for f in feats_list]
    kv_pool = Concatenate(axis=1)(kv_tokens)
    scale = float(common_dim) ** -0.5
    attended = []
    for feat in feats_list:
        q = layers.Reshape((-1, common_dim))(Conv2D(common_dim, 1, padding='same')(feat))
        attn = Activation('softmax')(layers.Rescaling(scale)(layers.Dot(axes=-1)([q, kv_pool])))
        out = layers.Dot(axes=(2, 1))([attn, kv_pool])
        out = layers.Reshape((H, W, common_dim))(out)
        out = Conv2D(C, 1, padding='same')(out)
        attended.append(layers.Add()([feat, out]))
    return Concatenate()(attended)


def confidence_gate(obs_feat, phys_feat, target_channels):
    obs_proj = Conv2D(target_channels, 1, padding='same')(obs_feat)
    phys_proj = Conv2D(target_channels, 1, padding='same')(phys_feat)
    g = Conv2D(target_channels, 3, padding='same', activation='sigmoid')(Concatenate()([obs_proj, phys_proj]))
    inv_g = OneMinus()(g)
    return layers.Add()([layers.Multiply()([g, obs_proj]), layers.Multiply()([inv_g, phys_proj])])


def _unet_decoder(c1, c2, c3, c4, c5, b, block=conv_block, gate=False):
    """Single Unet decoder; optional attention gates on the skip connections for Attention Unet"""
    u6 = Conv2DTranspose(b*8, 3, strides=2, padding="same", activation="relu")(c5)
    s4 = attention_gate(c4, u6, b*4) if gate else c4
    c6 = block(Concatenate()([u6, s4]), b*8)
    u7 = Conv2DTranspose(b*4, 3, strides=2, padding="same", activation="relu")(c6)
    s3 = attention_gate(c3, u7, b*2) if gate else c3
    c7 = block(Concatenate()([u7, s3]), b*4)
    u8 = Conv2DTranspose(b*2, 3, strides=2, padding="same", activation="relu")(c7)
    s2 = attention_gate(c2, u8, b) if gate else c2
    c8 = block(Concatenate()([u8, s2]), b*2)
    u9 = Conv2DTranspose(b, 3, strides=2, padding="same", activation="relu")(c8)
    s1 = attention_gate(c1, u9, max(b // 2, 8)) if gate else c1
    c9 = block(Concatenate()([u9, s1]), b)
    return Conv2D(b, 1, padding="same", activation="relu")(c9)


#Architectures (all: single encoder, single decoder, with monotone quantile head)
def _unet(input_shape, base_filters=32):
    """Reference Unet"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    c1 = conv_block(inputs, b)
    p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = conv_block(p2, b*4)
    p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = conv_block(p4, b*16)
    return models.Model(inputs, attach_output_heads(_unet_decoder(c1, c2, c3, c4, c5, b), b), name="unet")


def _unet_attn_bottleneck(input_shape, base_filters=32):
    """Unet with residual scaled dot-product self-attention at the bottleneck"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    c1 = conv_block(inputs, b)
    p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = conv_block(p2, b*4)
    p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = scaled_attention_bottleneck(conv_block(p4, b*16))
    return models.Model(inputs, attach_output_heads(_unet_decoder(c1, c2, c3, c4, c5, b), b),
                        name="unet_attn_bottleneck")


def _unet_attn_c3(input_shape, base_filters=32):
    """Unet with one residual scaled dot-product self-attention at c3 level"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    c1 = conv_block(inputs, b)
    p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = scaled_attention_bottleneck(conv_block(p2, b * 4))
    p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = conv_block(p4, b*16)
    return models.Model(inputs, attach_output_heads(_unet_decoder(c1, c2, c3, c4, c5, b), b), name="unet_attn_c3")


def _attention_unet(input_shape, base_filters=32):
    """Attention Unet: additive attention gates on every skip connection"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    c1 = conv_block(inputs, b)
    p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = conv_block(p2, b*4)
    p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = conv_block(p4, b*16)
    return models.Model(inputs, attach_output_heads(_unet_decoder(c1, c2, c3, c4, c5, b, gate=True), b),
                        name="attention_unet")


def _convnext_unet(input_shape, base_filters=32):
    """Unet with ConvNeXt-style blocks, 2 blocks per encoder stage, 1 per decoder stage"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    c1 = convnext_stage(inputs, b)
    p1 = MaxPooling2D()(c1)
    c2 = convnext_stage(p1, b*2)
    p2 = MaxPooling2D()(c2)
    c3 = convnext_stage(p2, b*4)
    p3 = MaxPooling2D()(c3)
    c4 = convnext_stage(p3, b*8)
    p4 = MaxPooling2D()(c4)
    c5 = convnext_stage(p4, b*16)
    dec = _unet_decoder(c1, c2, c3, c4, c5, b, block=lambda x, f: convnext_stage(x, f, 1))
    return models.Model(inputs, attach_output_heads(dec, b), name="convnext_unet")


def _hrnet(input_shape, base_filters=32, n_blocks=2, modules=(1, 1, 2)):
    """HRNet-style network adapted to full-resolution regression:
    full-res stem -> 4 parallel branches (1/2, 1/4, 1/8, 1/16; channels b, 2b, 4b, 8b) with repeated cross-resolution
    fusion -> HRNetV2 head (concat of all branches) -> full-res merge with the stem -> quantile head"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")

    stem = conv_block(inputs, b)  #256x256, kept for the final merge
    x = Conv2D(b, 3, strides=2, padding="same", use_bias=False)(stem)
    x = Activation("relu")(BatchNormalization()(x))  # 128x128
    branches = [res_block(res_block(x, b), b)]  #one branch at 1/2

    for n_mod in modules: 
        branches = hrnet_transition(branches, b * 2 ** len(branches))  #adds 2b at 1/4, 4b at 1/8, 8b at 1/16
        for _ in range(n_mod):
            branches = hrnet_module(branches, n_blocks)

    h_top = branches[0].shape[1]
    up = [branches[0]] + [layers.UpSampling2D(size=h_top // bb.shape[1], interpolation="bilinear")(bb)
                          for bb in branches[1:]]
    feat = Conv2D(b * 2, 1, padding="same", use_bias=False)(Concatenate()(up))
    feat = Activation("relu")(BatchNormalization()(feat))
    feat = layers.UpSampling2D(size=2, interpolation="bilinear")(feat)
    feat = conv_block(Concatenate()([feat, stem]), b)
    feat = Conv2D(b, 1, padding="same", activation="relu")(feat)
    return models.Model(inputs, attach_output_heads(feat, b), name="hrnet")


def _cross_attn_hybrid(input_shape, base_filters=32):
    """Separate encoders for SAR, AMSR2 and HIGHTSI; skip features fused by 1x1 conv; cross-modal attention at the
    bottleneck"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    sar_f = modality_encoder(ChannelSlice(0, 3,  name="sar_channels")(inputs), b)
    amsr2_f = modality_encoder(ChannelSlice(3, 9,  name="amsr2_channels")(inputs), b)
    hightsi_f = modality_encoder(ChannelSlice(9, 10, name="hightsi_channels")(inputs), b)
    c1 = fuse_skip_level([sar_f[0], amsr2_f[0], hightsi_f[0]], b)
    c2 = fuse_skip_level([sar_f[1], amsr2_f[1], hightsi_f[1]], b*2)
    c3 = fuse_skip_level([sar_f[2], amsr2_f[2], hightsi_f[2]], b*4)
    c4 = fuse_skip_level([sar_f[3], amsr2_f[3], hightsi_f[3]], b*8)
    c5 = Conv2D(b*16, 1, padding='same', activation='relu')(cross_modal_attention([sar_f[4], amsr2_f[4], hightsi_f[4]]))
    return models.Model(inputs, attach_output_heads(_unet_decoder(c1, c2, c3, c4, c5, b), b),
                        name="cross_attn_hybrid")


def _physics_gated(input_shape, base_filters=32):
    """Observation encoder (SAR + AMSR2) and physics encoder (HIGHTSI), fused at the bottleneck by a learned sigmoid
    gate followed by self-attention; skip connections from the observation encoder"""
    b = base_filters
    inputs = Input(shape=input_shape, name="input")
    obs_in = ChannelSlice(0, 9,  name="obs_channels")(inputs)
    phys_in = ChannelSlice(9, 10, name="phys_channels")(inputs)
    oc1 = conv_block(obs_in, b)
    op1 = MaxPooling2D()(oc1)
    oc2 = conv_block(op1, b*2)
    op2 = MaxPooling2D()(oc2)
    oc3 = conv_block(op2, b*4)
    op3 = MaxPooling2D()(oc3)
    oc4 = conv_block(op3, b*8)
    op4 = MaxPooling2D()(oc4)
    oc5 = conv_block(op4, b*16)
    pc1 = conv_block(phys_in, b//2)
    pp1 = MaxPooling2D()(pc1)
    pc2 = conv_block(pp1, b)
    pp2 = MaxPooling2D()(pc2)
    pc3 = conv_block(pp2, b*2)
    pp3 = MaxPooling2D()(pc3)
    pc4 = conv_block(pp3, b*4)
    pp4 = MaxPooling2D()(pc4)
    pc5 = conv_block(pp4, b*8)
    c5 = scaled_attention_bottleneck(confidence_gate(oc5, pc5, b*16))
    return models.Model(inputs, attach_output_heads(_unet_decoder(oc1, oc2, oc3, oc4, c5, b), b), name="physics_gated")


ARCHITECTURE_REGISTRY = {
    "unet": _unet,
    "unet_attn_bottleneck": _unet_attn_bottleneck,
    "unet_attn_c3": _unet_attn_c3,
    "attention_unet": _attention_unet,
    "convnext_unet": _convnext_unet,
    "hrnet": _hrnet,
    "cross_attn_hybrid": _cross_attn_hybrid,
    "physics_gated": _physics_gated,
    "cnn_unet_single": _unet,  #same network as unet
}


def build_model(arch_name, input_shape=(IMG_FULL[0], IMG_FULL[1], N_CHANNELS), base_filters=32):
    if arch_name not in ARCHITECTURE_REGISTRY:
        raise ValueError(f"Unknown arch '{arch_name}'. Options: {list(ARCHITECTURE_REGISTRY)}")
    return ARCHITECTURE_REGISTRY[arch_name](input_shape, base_filters)


#inference
def predict_dataset(model, images_np, inference_batch_size=16):
    """(N,H,W,Q) normalised quantiles, clipped to [0, MASK_UPPER_LIMIT/MASK_SCALE]"""
    clip_max = MASK_UPPER_LIMIT / MASK_SCALE
    N = len(images_np)
    out = np.zeros((N, *IMG_FULL, N_QUANTILES), dtype=np.float32)
    for start in range(0, N, inference_batch_size):
        end = min(start + inference_batch_size, N)
        preds = model(np.asarray(images_np[start:end], dtype=np.float32), training=False).numpy()
        out[start:end] = np.clip(preds, 0.0, clip_max)
    return out
