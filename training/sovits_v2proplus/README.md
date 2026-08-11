# 女射手 v2ProPlus SoVITS-only 微调

这套文件只负责准备和训练“音色层”，不会训练 GPT 语义模型。原因是当前最主要的问题是声音不像本人；对约一分钟的单人中文素材，先微调 SoVITS 比同时训练 GPT 更稳，也更适合 RTX 3060 Laptop 6GB。

## 当前检查结论

- 原音频：`D:\桌面\女射手座.mp3`
- 规格：84.349 秒、44.1 kHz、双声道、192 kbps
- 项目内 32 kHz 单声道版本检测到约 38.7% 静音，实际有效语音约 52 秒，属于“刚够微调”的数据量。
- `s2Gv2ProPlus.pth` 已存在，200,125,741 字节，SHA256 与官方一致。
- CN-HuBERT、中文 RoBERTa、ERes2Net、SenseVoice 和 G2PW 都已存在。
- 唯一缺失：`s2Dv2ProPlus.pth`。没有判别器底模不能正确微调。

## 唯一需要下载的文件

官方来源：

`https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/v2Pro/s2Dv2ProPlus.pth?download=true`

- 精确大小：126,432,639 字节（120.575 MiB）
- SHA256：`635cd84bf6f7f9b8d41c88c7106f81d782c794c61f931845214ea037b0c5bef2`
- Hugging Face 官方目录：`https://huggingface.co/lj1995/GPT-SoVITS/tree/main/v2Pro`
- 官方仓库 README 明确把它列为 v2Pro/v2ProPlus 训练所需权重。

按用户的下载目录约定，下载时先放到 `D:\下载`：

```cmd
curl.exe -L --fail --retry 3 "https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/v2Pro/s2Dv2ProPlus.pth?download=true" -o "D:\下载\s2Dv2ProPlus.pth"
certutil -hashfile "D:\下载\s2Dv2ProPlus.pth" SHA256
copy /y "D:\下载\s2Dv2ProPlus.pth" "D:\code\工作\ai配音(不用读取)\engines\GPT-SoVITS\GPT_SoVITS\pretrained_models\v2Pro\s2Dv2ProPlus.pth"
```

本次没有执行这些命令，也没有下载任何模型。

## 运行顺序

1. 双击 `01-check-only.cmd`。它只读检查，不生成数据。
2. 双击 `02-build-transcript.cmd`。它会用官方切片器切出训练片段，并用本地 SenseVoice 逐段转写；超过 12 秒的片段只在检测到明确静音谷值时继续切分，不会按固定时长切断词语。
3. 检查 `work\female_archer.list` 和 `work\asr_audit.csv`。一句文字错一个字都会污染训练，必须先修正转写错误。
4. 停止当前网页和 Python 语音 worker，确保至少 4.5 GB 空闲显存，再双击 `03-extract-features.cmd`。它会运行官方的文本/音素、CN-HuBERT 和 ERes2Net 特征准备。
5. 放好并校验缺失的判别器权重后，保持推理服务关闭，双击 `04-train-sovits.cmd`。

特征目录会记录 `female_archer.list` 的 SHA256。若提取特征后又修改了台词，脚本会拒绝混用旧 BERT 特征；把 `work\experiment` 整体移走后重新执行第 4 步即可。

准备阶段不会生成 GPT 的 `6-name2semantic.tsv`，这是故意的：SoVITS-only 训练不读取它。实际训练只读取：

- `2-name2text.txt`
- `4-cnhubert\*.pt`
- `5-wav32k\*.wav`
- `7-sv_cn\*.pt`

## 6GB 显存参数

- `batch_size=1`
- `fp16_run=true`
- `epochs=8`
- 每 2 epoch 导出一次推理权重
- 生成器底模：`s2Gv2ProPlus.pth`
- 判别器底模：`s2Dv2ProPlus.pth`

注意：官方 WebUI 会把 `grad_ckpt` 写进 v2ProPlus 配置，但 `GPT_SoVITS/s2_train.py` 没有读取该值，所以它不能降低 v2ProPlus 训练显存。真正有效的措施是关闭推理服务和使用 batch size 1。

训练候选权重会出现在 `work\weights`。建议依次试听 epoch 2、4、6、8，而不是默认最后一个最好。数据只有约一分钟，epoch 越高越可能更像，也越可能过拟合、咬字变差。

## 质量边界

这段素材足以验证 SoVITS-only 微调是否明显改善音色，但不属于理想商业训练集。若 8 epoch 仍不够像，下一步不是无限加 epoch，而是补录 3-5 分钟干净、单人、无音乐、不同声调和语速的原声；儿童声尤其需要避免背景音乐、混响、家长串音和情绪跨度过大。
