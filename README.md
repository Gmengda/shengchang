# 声场 · 儿童声音工作台

这是一个本机运行的儿童声音克隆与中文配音工作台。声音克隆、专属微调、文字转语音和 SenseVoice 识别都在本机运行，不按生成次数收费。稿件朗读方案会先调用已配置的 DeepSeek API，DeepSeek 会按其账户规则计费。

## 启动

直接双击 `启动AI配音.cmd`。也可以双击 `start-voice-foundry.cmd`，或在 PowerShell 中运行：

```powershell
cd 'D:\code\工作\ai配音'
npm.cmd start
```

然后打开 <http://localhost:4181/>。

## 关闭

直接双击 `关闭AI配音.cmd`。它会按顺序停掉本项目的主服务（node）、推理/训练/音色设计子进程（python）和后台控制台窗口，并确认 4181/4182 端口已释放；不会影响电脑上其他无关的 node 或 python 程序。

服务日志写入 `.data\server.log` 和 `.data\server.err.log`，单个文件超过 5 MB 时会在下次启动时自动滚动为同名 `.old` 文件。

## 架构

| 组件 | 入口 | 职责 |
|---|---|---|
| Web 服务器（端口 4181） | `server.js` | 零依赖 Node HTTP 服务：静态页面、REST API、DeepSeek 朗读导演、worker 与训练进程编排 |
| 推理 worker（端口 4182） | `gpt_worker.py` | FastAPI + GPT-SoVITS：声音克隆分析、分段合成、声纹与文字准确率质量门禁 |
| 微调流水线 | `training/voice_pipeline.py` | 一键高相似优化：切分 → 特征提取 → 8 epoch 训练 → 候选评估 → 安装最佳模型；进程锁 + 断点续跑 |
| 前端 | `public/` | 无框架单页应用 |

两个进程通过本机 HTTP 通信，训练与推理互斥（同一块 GPU），由 `server.js` 统一调度，训练进程独立于网页服务器存活。

## 使用流程

1. 上传家长已授权的孩子录音，勾选授权确认并创建声音；系统会自动识别参考台词并选取最多 3 段同源人声。
2. 新声音可点击"一键高相似优化"。RTX 3060 6GB 首次完整优化约需 40-60 分钟，网页关闭或重启后会自动恢复进度。
3. 输入中文稿子，点击“DeepSeek 分析稿件”。确认后稿件会发送给已配置的 DeepSeek；分析完成会先展示语义分段、情绪、语速、表现力和停顿，不会立即生成音频。
4. 在朗读方案中逐段修改情绪标签或参数，然后点击“使用当前方案生成配音”。手工调整的段落会锁定边界，避免合成时被相邻段合并；原文变化后必须重新分析。
5. 生成后可以立即试听或下载 WAV；界面会显示声纹相似度、最低分、段间一致性、文字准确率和最终执行分段。
6. 在"我的声音"和"生成记录"中可以删除资产；删除会清理参考音频、训练缓存和生成文件。

## 本机要求

- Windows 10/11
- Node.js 18+
- NVIDIA GPU（当前已按 RTX 3060 6GB 配置 CUDA PyTorch）
- 配音权重位于 `engines\GPT-SoVITS\GPT_SoVITS\pretrained_models`
- 中文识别权重位于 `engines\GPT-SoVITS\tools\asr\models\SenseVoiceSmall`

模型首次加载可能需要几分钟。应用不会在模型未就绪时伪造演示音频，而是直接显示明确的错误状态。

DeepSeek Key 使用当前 Windows 用户的 DPAPI 加密保存在 `.data\deepseek.json`，不会发送给浏览器前端，也不会写入训练日志。

## 数据位置

- 参考声音：`voice_assets\`
- 生成音频：`generated\`
- 生成记录：`.data\history.json`
- 训练状态与断点：`training\jobs\`
- GPT-SoVITS 独立环境：`.tools\gpt-python\`

所有文件都留在项目目录内。儿童声音默认私有，不提供公开声音市场。

## 版本控制说明

仓库只纳管代码与配置（`server.js`、`gpt_worker.py`、`public/`、`training/` 脚本、启动脚本）。以下内容体积大或属于本机私有数据，已通过 `.gitignore` 排除，不会进入版本库：

- `engines/`、`.tools/`：模型引擎与独立 Python 运行环境（约 9 GB）
- `voice_assets/`、`generated/`、`.data/`：儿童声音数据、生成音频、密钥与日志
- `training/jobs/` 及训练中间产物
