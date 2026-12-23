# OmniEEG-0.1 离线推理

[**下载完整离线推理包 OmniEEG-0.1-offline.zip**](https://github.com/Amazing-hw/eegfmlearning/releases/download/v0.1-offline/OmniEEG-0.1-offline.zip)

这个 ZIP 已包含推理代码、FP32 编码器、Brain_Atlas 模板和配置。只需下载一次，解压后可将整个 `OmniEEG-0.1` 文件夹复制到离线服务器。无需 Git、Git LFS 或模型平台账号。请使用上方完整包，GitHub 默认的 **Code → Download ZIP** 和 **Source code** 下载项可能仅包含权重指针。

## 运行

使用已有的 Python 3.10+ 环境，需安装与设备匹配的 PyTorch 2.1+、NumPy 1.24+ 和 safetensors 0.4+。这些运行库不包含在 ZIP 中。脚本根据自身位置加载 `weights/` 下的本地文件，不会联网下载模型。

```bash
cd OmniEEG-0.1
python local_features.py
```

自检用两路 200 Hz、30 秒合成信号，预期输出 `(1, 1024)`。处理自己的数据时，输入为 `[窗口数, 通道数, 采样点数]` 的 NumPy 数组。脚本不会重采样。下方导联名仅作示例，请按实际导联及顺序替换。

```bash
python local_features.py --input eeg.npy --sfreq 200 --channels C3-M2 C4-M1 --output features.npy
```

自定义位置可将 `--channels C3-M2 C4-M1` 换成 `--coords coords.npy`，形状为 `[通道数, 3]`，采用 MNE head 坐标系，单位为米。输出为每窗 1024 维特征。预测下游任务标签还需要相应的已训练任务头。

## 文件与许可

完整解压后，`weights/model.safetensors` 为 1,126,449,496 字节，`weights/brain_atlas_forward.safetensors` 为 257,447,650 字节。Linux 下可在解压目录用 `sha256sum -c SHA256SUMS` 校验文件。

模型来自 Omni-Intel 的 [OmniEEG 源码](https://github.com/Omni-Intel/OmniEEG-0.1/tree/860c335eb6804713795b92f945f65f379c8c658d) 和 [预训练权重](https://huggingface.co/omni-intel/OmniEEG-0.1/tree/c3c421514ab48bccb42bb7db9c7b5be9fdde189a)，遵循 [CC BY-NC 4.0](OmniEEG-0.1/LICENSE)。本仓库另附本地特征提取脚本和依赖清单。
