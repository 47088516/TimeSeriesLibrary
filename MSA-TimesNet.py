import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from layers.Embed import DataEmbedding
from layers.Conv_Blocks import Inception_Block_V1


def FFT_for_Period(x, k=2):
    """
    [这段代码实现了对给定时间序列数据片段进行傅立叶变换，
    提取频率振幅信息，并根据振幅找到最大的 k 个频率及其对应的周期。
    最后返回这些周期和振幅。]
    """
    # [B, T, C]
    # [xf 形状 [B, T, C]，表示给定 B, N 数据片段的频率(T)的振幅]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    # [通过振幅找到周期：在这里，我们假设周期性特征在不同批次和通道中基本上是常数，
    # 因此我们对这两个维度进行平均，得到一个形状为 [T] 的频率列表 frequency_list
    # frequency_list 中每个位置 t 的元素表示频率 (t) 的总振幅]
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0

    # [使用 torch.topk()，我们可以得到 frequency_list 中最大的 k 个元素及其位置]
    _, top_list = torch.topk(frequency_list, k)

    # [从当前图中分离得到一个新的 Tensor 'top_list'
    # 结果将不会需要梯度。将其转换为一个 numpy 实例]
    top_list = top_list.detach().cpu().numpy()

    # [period: 一个形状为 [top_k] 的列表，分别记录各个均值频率的周期]
    period = x.shape[1] // top_list

    # [在这里，返回的第二项具有形状 [B, top_k]，
    # 表示每个数据片段的最大 top_k 振幅，
    # 并对 N 个特征进行了平均。]
    return period, abs(xf).mean(-1)[:, top_list]



class Attention(nn.Module):
    def __init__(self,
                 dim,  # 输入token的dim
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop_ratio=0.,
                 proj_drop_ratio=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)

    def forward(self, x):
        # [batch_size, num_patches + 1, total_embed_dim]
        B, N, C = x.shape

        # qkv(): -> [batch_size, num_patches + 1, 3 * total_embed_dim]
        # reshape: -> [batch_size, num_patches + 1, 3, num_heads, embed_dim_per_head]
        # permute: -> [3, batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # transpose: -> [batch_size, num_heads, embed_dim_per_head, num_patches + 1]
        # @: multiply -> [batch_size, num_heads, num_patches + 1, num_patches + 1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # @: multiply -> [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        # transpose: -> [batch_size, num_patches + 1, num_heads, embed_dim_per_head]
        # reshape: -> [batch_size, num_patches + 1, total_embed_dim]
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """
    MLP as used in Vision Transformer, MLP-Mixer and related networks
    """

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_ratio=0.,
                 attn_drop_ratio=0.,
                 drop_path_ratio=0.1,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super(Block, self).__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop_ratio=attn_drop_ratio, proj_drop_ratio=drop_ratio)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        #self.drop_path = DropPath(drop_path_ratio) if drop_path_ratio > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop_ratio)

    def forward(self, x):
        B,N,H,W=x.shape
        x=x.reshape(B,N,-1).permute(0,2,1).contiguous()
        x = x + self.attn(self.norm1(x))#self.drop_path(self.attn(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))#self.mlp(self.norm2(x))#self.drop_path(self.mlp(self.norm2(x)))
        x=x.permute(0,2,1).reshape(B,N,H,W).contiguous()
        return x


class TimesBlock(nn.Module):
    def __init__(self, configs):  # [configs 是为 TimesBlock 定义的配置]
        super(TimesBlock, self).__init__()
        self.seq_len = configs.seq_len  # [sequence length 序列长度]
        self.pred_len = configs.pred_len  # [prediction length 预测长度]
        self.k = configs.top_k  # [k 表示考虑的前 k 个最高频率]
        # [被考虑的频率个数]
        # parameter-efficient design
        # [参数高效设计]
        self.conv = nn.Sequential(
            Inception_Block_V1(configs.d_model, configs.d_ff,
                               num_kernels=configs.num_kernels),
            nn.GELU(),
            Inception_Block_V1(configs.d_ff, configs.d_model,
                               num_kernels=configs.num_kernels),
            Block(configs.d_model, num_heads=1)
        )

    def forward(self, x):
        # [B: 批次大小  T: 时间序列长度  N: 特征数量]
        B, T, N = x.size()
        # [ FFT_for_Period() 函数将在后面展示。
        # 在这里，period_list([top_k]) 表示前 k 个显著周期，
        # period_weight([B, top_k]) 表示它们的权重（振幅）]
        period_list, period_weight = FFT_for_Period(x, self.k)

        res = []
        for i in range(self.k):
            period = period_list[i]
            # padding
            # [填充：为了形成一个2D图，需要确保序列总长度加上
            # 待预测的部分能被周期整除，因此需要填充]
            if (self.seq_len + self.pred_len) % period != 0:
                length = (
                                 ((self.seq_len + self.pred_len) // period) + 1) * period
                padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = (self.seq_len + self.pred_len)
                out = x
            # [重塑：需要将每个数据片段的每个通道作为一个2D变量，
            # 为了后续实现2D卷积，需要调整要卷积的2个维度
            # 调用 permute() 函数。然后，为了使张量在内存中是
            # 连续的，调用 contiguous()]
            # reshape
            # print(out.shape)
            out = out.reshape(B, length // period, period,
                              N).permute(0, 3, 1, 2).contiguous()
            # 2D conv: from 1d Variation to 2d Variation
            # [2D卷积以获取周期内和周期间的信息]
            out = self.conv(out)
            # reshape back
            # [反向重塑，类似于 reshape]
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            # [截断输出的填充部分并将其放入结果]
            res.append(out[:, :(self.seq_len + self.pred_len), :])
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        # [自适应聚合
        # 首先，使用 softmax 从振幅中获取归一化权重
        # --> 2D [B, top_k]]
        period_weight = F.softmax(period_weight, dim=1)
        # [通过两次 unsqueeze(1)，形状 -> [B,1,1,top_k]，
        # 然后重复权重以适应 res 的形状]
        period_weight = period_weight.unsqueeze(
            1).unsqueeze(1).repeat(1, T, N, 1)
        # [加权求和得到这个 TimesBlock 的结果]
        res = torch.sum(res * period_weight, -1)
        # residual connection
        # 残差连接
        res = res + x
        return res


class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=ju_Uqw384Oq
    [TimesNet 能够在多个任务中表现出色，
    包括短期和长期预测、插补、分类和异常检测。]
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        # [参数初始化]
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len

        # [堆叠 TimesBlock，形成 TimesNet 的主体，命名为 model]
        self.model = nn.ModuleList([TimesBlock(configs)
                                    for _ in range(configs.e_layers)])

        # [embedding & normalization
        # enc_in 是编码器输入的大小，即数据片段的特征数量
        # d_model 是embedding的维度]
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                           configs.dropout)
        # [编码器层数]
        self.layer = configs.e_layers
        self.layer_norm = nn.LayerNorm(configs.d_model)

        # [为不同任务定义一些层]
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.predict_linear = nn.Linear(
                self.seq_len, self.pred_len + self.seq_len)
            self.projection = nn.Linear(
                configs.d_model, configs.c_out, bias=True)
        # [插补、异常检测]
        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(
                configs.d_model, configs.c_out, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """
        [这个方法对输入的时间序列进行了一系列操作，
        包括非定常 Transformer 的归一化和反归一化，嵌入操作，
        通过多个 TimesBlock 层的处理，
        最终通过投影层得到最终的预测结果。]
        """
        # Normalization from Non-stationary Transformer
        # [非定常 Transformer 在时间维度上的归一化]
        means = x_enc.mean(1, keepdim=True).detach()
        # 中心化，减去均值
        x_enc = x_enc - means
        # 计算标准差 [B,T]
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        # 归一化
        x_enc /= stdev

        # embedding
        # [嵌入：将一个数字投影到一个 C 通道的向量]
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [[B,T,C]，其中 C 是 d_model]
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(
            0, 2, 1)  # align temporal dimension [调整时间维度 [B,pred_len+seq_len,C]]

        # [TimesNet：通过 TimesBlock，每个都包含层归一化，通过 self.layer 次]
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))

        # porject back
        # [投影回去  #[B,T,d_model]-->[B,T,c_out]]
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        # 非定常 Transformer 的反归一化
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))  # [将 stdev 扩展以适应 dec_out]
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))  # [将 mean 扩展以适应 dec_out]
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, None)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # embedding
        enc_out = self.enc_embedding(x_enc, None)  # [B,T,C]
        # 对输入进行嵌入操作，x_enc是输入，enc_out是嵌入后的结果，[B, T, C]

        # TimesNet
        for i in range(self.layer):
            # 对嵌入结果进行多层TimesNet处理
            enc_out = self.layer_norm(self.model[i](enc_out))

        # Output
        # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.act(enc_out)  # 对嵌入结果应用激活函数
        output = self.dropout(output)  # 对激活后的结果进行Dropout操作
        # zero-out padding embeddings
        output = output * x_mark_enc.unsqueeze(-1)  # 将填充部分的嵌入值设为0，x_mark_enc是填充标记
        # (batch_size, seq_length * d_model)
        output = output.reshape(output.shape[0], -1)  # 对输出进行reshape，将其转换为一维向量
        output = self.projection(output)  # (batch_size, num_classes)  # 对输出进行投影，得到最终的分类结果 (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
