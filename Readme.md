# Time Series Library

This project includes a series of implementations of cutting-edge deep learning models for time series analysis. Built primarily on the PyTorch framework, it supports a variety of tasks, including long-term and short-term forecasting, data interpolation, anomaly detection, and classification.

## 📂 Project Structure

## 🚀 Model Overview

### 1. Benchmarks and Classic Models

*   **Vanilla Transformer** ([Transformer.py])
    *   **Description**: Standard Transformer architecture using full attention mechanisms.
    *   **Features**: $O(L^2)$ complexity, as a baseline for time series modeling.
    *   **Applicable Tasks**: Forecasting, interpolation, anomaly detection, and classification.

*   **Autoformer** ([Autoformer.py])
    *   **Description**: The series decomposition mechanism and the autocorrelation mechanism have been introduced.
    *   **Features**: $O(L \log L)$ complexity, by decomposing the trend and seasonal components, we can better capture long-term dependencies.
    *   **Core components**: `series_decomp`, `AutoCorrelationLayer`, `Encoder/Decoder` with moving average.

### 2. TimesNet Series Variants
All TimesNet variants are based on the core idea of **TimesNet**: reshaping one-dimensional time series into two-dimensional tensors based on significant periods, and using established 2D CNNs (Inception Blocks) to capture changes within and between periods.

*   **TimesNet** ([TimesNet.py])
    *   **Description**: Original TimesNet implementation.
    *   **Core Processes**: Extracting dominant periods using FFT -> Rewrite as a 2D variable -> Inception Block Convoluton -> Adaptive aggregation.
    *   **Normalization**: Using a normalization/denormalization strategy based on the Non-stationary Transformer to address non-stationarity.

*   **SE_TimesNet** ([SE_TimesNet.py])
    *   **Areas for improvement**: An **SE Layer (Squeeze-and-Excitation)** has been introduced following the convolutional section of [TimesBlock].
    *   **Function**: By learning dependencies between channels through global averaging pooling and fully connected layers, the system automatically weights feature channels to enhance the representation of important features.

*   **CBAM_TimesNet** ([CBAM_TimesNet.py])
    *   **Areas for improvement**: The **CBAM (Convolutional Block Attention Module)** was introduced following the convolutional section of [TimesBlock].
    *   **Function**: By combining channel attention and spatial attention, the model focuses on both “what” is important and “where” it is important, thereby further enhancing its feature extraction capabilities.

*   **MSA-TimesNet** ([MSA-TimesNet.py])
    *   **Areas for improvement**: [TimesBlock] introduces a **Block (Multi-Head Self-Attention + MLP)** architecture similar to that of the Vision Transformer.
    *   **Function**: After extracting local periodic features via 2D convolution, a self-attention mechanism is used to capture global dependencies, combining the local nature of CNNs with the global nature of Transformers.



## 💡 Example of Configuration Parameters


```python
class Configs:
    def __init__(self):
        self.task_name = 'long_term_forecast' # 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification'
        self.seq_len = 96
        self.label_len = 48
        self.pred_len = 96
        self.enc_in = 7
        self.dec_in = 7
        self.c_out = 7
        self.d_model = 512
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.d_ff = 2048
        self.factor = 3
        self.dropout = 0.1
        self.embed = 'timeF'
        self.freq = 'h'
        self.activation = 'gelu'
        self.output_attention = False
        self.moving_avg = 25 # for Autoformer
        self.top_k = 5       # for TimesNet variants
        self.num_kernels = 6 # for TimesNet variants
        self.num_class = 2   # for classificationimport torch
from models.TimesNet import Model as TimesNetModel
# 或 from models.SE_TimesNet import Model as SETimesNetModel
# 或 from models.Autoformer import Model as AutoformerModel

configs = Configs()
model = TimesNetModel(configs)
model.eval()

# 模拟输入数据
batch_size = 32
x_enc = torch.randn(batch_size, configs.seq_len, configs.enc_in)
x_mark_enc = torch.randn(batch_size, configs.seq_len, 4) # 时间标记
x_dec = torch.randn(batch_size, configs.label_len + configs.pred_len, configs.dec_in)
x_mark_dec = torch.randn(batch_size, configs.label_len + configs.pred_len, 4)

# 前向传播
with torch.no_grad():
    output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
    
print(output.shape) # [B, pred_len, C] for forecast
