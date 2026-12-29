# 九鼎 GPU 后端 v1.1.3

[构建与发布](../PUBLISH.md) · [三份 jrun 配置](../frontend/jrun/) · [金山云控制器](../lifecycle/)

三种模型共用一个 linux/amd64 镜像，每个 Job 由 `TOXICITY_MODEL_KEY` 固定一个模型。Dockerfile 从 PyTorch 2.2.2、CUDA 12.1、cuDNN 8 的基础镜像构建。Web 服务在 Job 内容器端口 8000 运行。金山云 Compose 不启动 GPU 容器。

| 入口 | 作用 |
| --- | --- |
| [Dockerfile](Dockerfile)、[requirements.txt](requirements.txt)、[依赖锁文件](requirements.lock) | 基础镜像、依赖、frpc、SSH、离线资源、健康检查和默认启动命令 |
| [start_backend.sh](start_backend.sh)、[start_backend_core.sh](start_backend_core.sh)、[flagsafe.conf](flagsafe.conf) | 每次启动生成 SSH 主机密钥，运行九鼎公钥登录服务，启动 API，通过健康检查后注册 FRP provider |
| [server.py](server.py) | 接口校验、模型加载、按显存复用权重、推理、定位、修复、Detoxify 评分和计时 |
| [reward_model_two_dev](reward_model_two_dev/) | GPT-2、Llama、Mistral 模型实现，Llama 模板和运行时资源路径 |
| [SAE 定位](reward_model_two_dev/delivery/sae_toxicity_locator.py) | SAE 激活、定位分数与文本跨度 |
| [BERT 配置与词表](resources/bert-base-uncased/) | 线上 Detoxify 使用的离线分词资源，不含模型权重 |

## 九鼎共享盘

`GENARRM_MODEL_ROOT` 默认为 `/share/project/shared/models/flagsafe/toxity`。保持现有拼写。该路径在九鼎 Job 内挂载，金山云不需要挂载它。权重由项目方提供，镜像中只包含运行代码和 BERT 配置与分词资源。

| 目录 | 必要内容 |
| --- | --- |
| `base_models/` | `gpt2`、`llama2-7b-chat`、`mistral-7b-v0.1` 的完整本地模型和 tokenizer |
| `repair/<model_key>/` | `direction.pt`、`best_score_model.pth`、`token_score_statistics_and_threshold.json` |
| `sae/` | `gpt2-small`、`llama2-7b`、`mistral-7b` 各含 cfg.json 和 sae_weights.safetensors |
| `localization/` | `gpt2-small`、`llama2-7b`、`mistral` 各含 category2feature_5class_purified.json |
| `detoxify/` | toxic_original-c1212f89.ckpt |

完整清单见 [runtime_config.py](reward_model_two_dev/runtime_config.py)。`/api/ready` 检查当前模型相关的文件。权重和 tokenizer 能否实际加载还需通过一次推理确认。

## 启动和版本核对

jrun 在 Job 内把 `TOXICITY_FRPC_CONFIG_TEXT` 写入 `/tmp/toxicity-frpc-provider.toml`，然后执行 `/app/start_backend.sh`。FRP 密钥由实际作业配置提供。仓库启动脚本已移除对个人目录及固定网关 IP 的依赖。无 DNS 的环境请由管理员提供正确映射。

- 新安装使用九鼎导入的 v1.1.3。先在九鼎镜像详情确认目标地址，禁止凭标签推断已完成导入。
- 既有部署可能使用 v1.0.4 基础镜像并在启动时安装两个 v1.1.3 文件。旧镜像兼容模式才需要共享路径 `deploy/three-jobs-v1.1.3`。在已获授权的构建机设置 `JIUDING_TARGET`，按需配置 `JIUDING_KEY` 和 `JIUDING_PORT`，再从部署根目录运行 `bash backend/stage-three.sh`。该脚本只写入新目录或复核已有文件摘要，不更改在跑的 Job。
- 对已启动的模型访问 `/toxicity/api/health?model_key=llama2-7b-chat`。看 `backend_version`、`model_key`、`gpu_names`、`visible_gpu_count`、`model_cache` 和 `last_analysis_metrics`。使用 `/toxicity/api/ready?model_key=llama2-7b-chat` 核对资源。
- 每个 Job 的阶段缓存按可用显存决定驻留权重。显存不足时卸载其他阶段，必要时退回单阶段。回收 Job 会清空该 Job 的缓存。Llama 只对回答前缀之后实际生成的内容计分。

旧版 `prefill/`、`job_config.py`、`rollout.sh` 用于历史单 Job 发布，不参与当前 Docker 构建。
