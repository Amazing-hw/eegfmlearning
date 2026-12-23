"""在本地加载 OmniEEG-0.1，检查双通道推理或按窗口导出特征。"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from omnieeg import OmniEEG, resolve_channel_positions


WEIGHTS = Path(__file__).resolve().parent / "weights"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    p.add_argument("--input", type=Path, help="200 Hz .npy，形状 [窗口数, 通道数, 采样点数]")
    p.add_argument("--output", type=Path, help="保存到新的 .npy 文件，输出 [窗口数, 1024]")
    p.add_argument("--sfreq", type=float, help="实际输入采样率（Hz），脚本不会自动重采样")
    p.add_argument("--batch-size", type=int, default=4)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--channels", nargs="+", help="与数组通道顺序一致的标准导联名")
    g.add_argument("--coords", type=Path, help="自定义位置 .npy，形状 [通道数, 3]，MNE head 坐标，米")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size 必须为正整数")
    if not WEIGHTS.is_dir():
        p.error(f"找不到本地权重目录 {WEIGHTS}")
    if args.input is None:
        if args.channels or args.coords or args.output or args.sfreq is not None:
            p.error("处理个人数据时需要指定 --input，不带参数只运行合成数据自检")
        print("Self-test only: synthetic data, C3-M2 and C4-M1, 30 s at 200 Hz")
        args.channels = ["C3-M2", "C4-M1"]
        data = np.random.default_rng(42).standard_normal((1, 2, 6000), dtype=np.float32)
    else:
        if args.sfreq != 200:
            p.error("请先将数据重采样到 200 Hz，再指定 --sfreq 200")
        if not args.coords and not args.channels:
            p.error("请按真实通道顺序传入 --channels 或 --coords")
        if args.output is None or args.output.suffix != ".npy" or args.output.exists():
            p.error("--output 应为尚不存在的 .npy 文件，避免覆盖")
        if args.input.suffix != ".npy":
            p.error("--input 仅接受 .npy")
        data = np.load(args.input, mmap_mode="r", allow_pickle=False)
        if data.ndim != 3 or not all(data.shape) or data.dtype.kind not in "fiu":
            p.error("输入应为非空数值数组 [窗口数, 通道数, 采样点数]")
    if data.shape[-1] % 100:
        print("Warning: the encoder pads windows shorter than 100 samples or drops a partial trailing patch.")
    if args.coords:
        xyz = np.load(args.coords, allow_pickle=False)
        if xyz.shape != (data.shape[1], 3) or xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all():
            p.error("坐标应为 [通道数,3] 形状的有限数值数组")
        norms = np.linalg.norm(xyz, axis=1)
        if (norms == 0).any() or (norms > 1).any():
            p.error("请检查坐标原点与单位，使用 MNE head 坐标，单位为米")
        layout = dict(coords_3d=torch.tensor(xyz, dtype=torch.float32), coordinate_frame="head_to_mri")
    else:
        if len(args.channels) != data.shape[1]:
            p.error("--channels 数量与数据的通道数不匹配")
        resolve_channel_positions(args.channels, strict=True)
        layout = dict(channel_names=args.channels)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Input: {data.shape}")
    model = OmniEEG.from_pretrained(WEIGHTS, local_files_only=True, device=device).eval()
    features = np.empty((len(data), model.config.d_model), dtype=np.float32)
    with torch.inference_mode():
        pos, prior = model.encode_layout(**layout)
        for start in range(0, len(data), args.batch_size):
            x = np.array(data[start:start+args.batch_size], dtype=np.float32, copy=True, order="C")
            if not np.isfinite(x).all():
                p.error(f"从窗口 {start} 开始的批次含 NaN 或 Inf，请先处理")
            x = torch.from_numpy(x).to(device)
            emb = model.extract_features(x, pos_mri=pos, atlas_prior=prior, pool="mean")
            valid = torch.isfinite(emb).all(dim=1) & (emb.abs().sum(dim=1) > 0)
            if not valid.all():
                bad = (start + (~valid).nonzero().flatten()).tolist()
                raise ValueError(f"窗口 {bad} 的特征全零或非有限，请检查信号是否平直或无效")
            features[start:start+len(x)] = emb.cpu().numpy()
    print(f"OK | Features: {features.shape}, {features.dtype}, finite and nonzero")
    if args.output:
        with args.output.open("xb") as fp:
            np.save(fp, features, allow_pickle=False)
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
