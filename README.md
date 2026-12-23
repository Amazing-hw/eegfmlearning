# OmniEEG-0.1 离线推理

仓库通过 Git LFS 保存 FP32 编码器和 Brain_Atlas 模板。请在联网的机器上安装 Git LFS，执行以下命令后再把 `OmniEEG-0.1` 目录传给服务器。直接下载 GitHub 网页的 ZIP 可能只得到权重指针。

```bash
git lfs install
git clone https://github.com/Amazing-hw/eegfmlearning.git
cd eegfmlearning
git lfs pull
git lfs fsck
```

在服务器上进入 `OmniEEG-0.1`。准备 Python 3.10+、与设备匹配的 PyTorch 2.1+、NumPy 1.24+ 和 safetensors 0.4+。环境已就绪时可完全离线运行。

```bash
python local_features.py
```

自检用两路 200 Hz、30 秒合成信号，预期输出 `(1, 1024)`。处理自己的数据时，输入为 `[窗口数, 通道数, 采样点数]` 的 NumPy 数组。脚本不会重采样。下方导联名仅作示例，请按实际导联及顺序替换。

```bash
python local_features.py --input eeg.npy --sfreq 200 --channels C3-M2 C4-M1 --output features.npy
```

自定义位置可将 `--channels C3-M2 C4-M1` 换成 `--coords coords.npy`，形状为 `[通道数, 3]`，采用 MNE head 坐标系，单位为米。输出为每窗 1024 维特征。预测下游任务标签还需要相应的已训练任务头。

模型来自 Omni-Intel 的 [OmniEEG 源码](https://github.com/Omni-Intel/OmniEEG-0.1/tree/860c335eb6804713795b92f945f65f379c8c658d) 和 [预训练权重](https://huggingface.co/omni-intel/OmniEEG-0.1/tree/c3c421514ab48bccb42bb7db9c7b5be9fdde189a)，遵循 [CC BY-NC 4.0](OmniEEG-0.1/LICENSE)。本仓库另附本地特征提取脚本和依赖清单。
