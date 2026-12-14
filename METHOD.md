# 试训记录与复现方法

## 一次小规模实验

2026 年 11 月 12 日在 Windows、Python 3.12、PyTorch 2.7.1 + cu118、RTX 4060 环境运行。目标是验证预处理、特征提取、训练、导出与试听能否连续完成，并比较有无索引的听感。

初次训练在第五轮保存了生成器和判别器的检查点。导出推理小模型时，目标目录 `assets/weights` 尚未创建，导出失败。补建目录后从生成器检查点重新导出成功。训练脚本现在会在开始训练前创建导出目录。

训练日志每 200 步记录一组数据。[loss.csv](loss.csv) 仅保留步数、轮次和五个损失项。图中使用 `loss_mel` 的八次采样值，不对相邻点进行平滑。第 1400 步是日志中的最后一个采样点，并非第五轮结束时的平均损失。

## 复查公开数据

用 Python 3.12 执行以下命令。第一条检查公开数据的步数、轮次、时长、峰值和两组参数。第二条只输出本地推理计划，不读取音频。

```powershell
python check-results.py
python audition-rvc.py --model local/model.pth --input local/dry.wav
```

结果校验使用本次实验的统计快照。由于仓库没有原始材料和权重，无法从中还原对应的音色。

## 用自己的素材试跑

以下为独立实验环境的操作示例。请选择有使用和声音转换授权的单人干声。仅使用来源可信的模型文件。

1. 将 [RVC 上游代码](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/81eed5e8f68b6bed1789f682fe78cdd324495afc) 放到 `vendor/RVC`，按该版本说明准备 Python 依赖和 FFmpeg。脚本通过当前 Python 环境运行。
2. 在上游目录准备 `assets/pretrained_v2/f0G40k.pth`、`f0D40k.pth`、`assets/hubert_base`、`assets/rmvpe/rmvpe.pt` 及 `logs/mute` 下的 40 kHz 静音样例和配套特征。
3. 使用上游预处理及特征提取流程，在新实验目录 `vendor/RVC/logs/trial01` 生成 `0_gt_wavs`、`3_feature768`、`2a_f0` 和 `2b-f0nsf`。脚本会按文件名检查每个 WAV 的配套特征。
4. 在本仓库根目录执行准备命令。它会重写这个实验目录内的 `config.json`、`filelist.txt` 和 `training-plan.json`。请为新实验选择独立目录。

```powershell
python prepare-training.py --experiment trial01 --epochs 5 --batch-size 1 --save-every 5
```

确认清单后，添加 `--run` 才会启动训练。脚本使用单张 CUDA 显卡，关闭全量显存缓存和数据预取。公开版将默认轮数从早期准备脚本的 20 改成试验实际使用的 5。

5. 在上游工具中导出可推理的小模型并建立索引。将下面的示例路径换成个人授权文件的位置。两次使用同一段干声，固定音高偏移 0、RMVPE、protect 0.33，不混伴奏。

```powershell
python audition-rvc.py --model local/model.pth --input local/dry.wav --output local/a.wav --run
python audition-rvc.py --model local/model.pth --input local/dry.wav --index local/model.index --index-rate 0.3 --output local/b.wav --run
```

脚本拒绝覆盖已有的音频输出。新生成的推理计划会记录本机绝对路径，留在本地即可。建议在相同响度下交替试听同一句，分别记录电音、尾音、音准和混响残留。下一轮优先逐段复听训练材料，再单独改变一个变量。
