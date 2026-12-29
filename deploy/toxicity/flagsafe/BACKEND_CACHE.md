# FlagSafe Toxicity 后端显存缓存升级与验收

> 此文记录历史发布包内的升级流程。当前分支的全新部署、状态检查与回退请按[运维交接手册](README.md)执行。

本包为 v1.1.3 候选版。适用于已部署 `toxicity-lifecycle:v1.1.2`、三个独立 Job、九鼎后端镜像 `toxicity-backend:v1.0.4` 加共享盘启动文件的环境。首次从单 Job 迁移请看 [三 Job 手册](THREE_JOBS.md)。

## 变更范围

线上原版每次完整分析都要在定位和修复之间换权重。新版按请求加载，按当时的可用显存决定哪些权重能留到下一次。缓存只在当前 Job 内生效，重启或回收后首次运行仍要加载。同一个模型的推理继续串行执行，缓存内容仅包括模型和分词器等组件，每次请求仍独立生成、定位、修复和评分。

- 后端 `server.py` 新增按阶段缓存与计时，保留 Llama 模板、SAE、默认 Steering、评分阈值和相同诱导结果的使用方式。每次修复开始和结束时清理该次搜索记录。
- 金山云控制器启动时会核对三个 Job 的启动命令和后端文件路径。因此本包同时更新控制器版本和允许的共享目录。控制器的提交、路由、自动关停逻辑保持原样。
- 此流程不发布前端、不改 FRP 或 jrun-server，不需要向 Harbor 或 GitHub 推送。保持现有每模型一张卡、候选顺序和三条通道。旧控制器和旧启动文件都留作回退。请勿直接覆盖旧版共享目录。
- 已在基础镜像中用小型随机权重做复用一致性测试，用模拟显存做缓存测试。九鼎真实权重的延迟、峰值和输出一致性仍需验收。

### 显存策略

适用于设置了 `TOXICITY_MODEL_KEY` 且只有一张可见 CUDA 卡的 Job。以实时显存为准，卡名不参与判断。

| 判断 | 行为 |
| --- | --- |
| 载入新阶段 | 默认估算 7B 权重 14 GiB、GPT-2 权重 1 GiB，定位额外估算 2 GiB。若之前测得这个阶段的分配增量更大，采用较大值 |
| 是否同时保留其他阶段 | 预留 8 GiB 和总显存的 1/8 中较大者给推理。加载前、加载后、命中缓存时都检查实际可用量。不足时回收分配器空闲块，再按最久未使用顺序释放其他权重 |
| 80 / 40 / 32 GiB 示例 | 在测试的空闲条件下，7B 分别可保留三套、两套、一套。小模型在小卡上也可能保留多套。实际取决于余量和分配情况 |
| 显存读数不可用 | 退回每次只保留一套权重，模式为 `single_no_stats` |
| 多套权重同时驻留时加载或执行阶段出现 CUDA OOM | 释放额外缓存，进入 `single_oom`，仅重试失败的本地阶段一次。修复失败不会重做已完成的诱导。单套权重仍超限会返回错误，不会额外申请 GPU |
| 显式关闭 | 在测试 Job 环境设置 `GENARRM_STAGE_CACHE=0` 后启动进程，使用 `single` 作为对照。线上默认采用 `adaptive` |

上述余量是保留额外权重的条件，单独一套模型也可能因长输入或峰值过高而超出容量。

## 1. 在 gpu26 准备九鼎共享文件

在 gpu26 执行。脚本通过已有的九鼎开发机连接上传两个文件，只有新目录不存在时才写入。已存在时只核对摘要。此操作不启动 Job。

```bash
(
  set -e
  cd /home/hyx/Downloads
  sha256sum -c toxicity-three-jobs-v1.1.3.tar.gz.sha256
  work=$(mktemp -d)
  tar -xzf toxicity-three-jobs-v1.1.3.tar.gz -C "$work"
  cd "$work"
  sha256sum -c --quiet SHA256SUMS
  bash backend/stage-three.sh
)
```

预期 `server.py`、`llama_prefill.py` 均显示 OK。新目录为 `/share/project/shared/models/flagsafe/toxity/deploy/three-jobs-v1.1.3`。如果校验失败，请保留旧控制器运行，先解决文件不一致。

## 2. 从 Mac 传到金山云

把 gpu26 的 `/home/hyx/Downloads/toxicity-three-jobs-v1.1.3.tar.gz` 和对应的 `.sha256` 文件下载到 Mac 桌面，保留压缩包。在 Mac 终端执行。

```bash
cd "$HOME/Desktop" &&
shasum -a 256 -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
scp -O toxicity-three-jobs-v1.1.3.tar.gz toxicity-three-jobs-v1.1.3.tar.gz.sha256 baai-flagsafe:/root/debug_hyx/ &&
ssh -t baai-flagsafe bash
```

## 3. 在金山云生成候选配置

以下命令均在金山云 Bash 执行。这里构建的是金山云的本地控制器镜像。九鼎继续使用已验证的基础镜像。先确认主机名为 `vm10-0-10-93`。

```bash
hostname
cd /root/debug_hyx &&
sha256sum -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
mkdir -m 700 toxicity-three-jobs-v1.1.3 &&
tar -xzf toxicity-three-jobs-v1.1.3.tar.gz -C toxicity-three-jobs-v1.1.3 &&
cd toxicity-three-jobs-v1.1.3 &&
sha256sum -c --quiet SHA256SUMS &&
bash lifecycle/manage.sh build &&
python3 -B lifecycle/upgrade_cache.py prepare &&
bash lifecycle/manage.sh verify-multi &&
bash lifecycle/manage.sh timeout 1800
```

工具检查运行中容器的挂载源。读取 `/root/debug_hyx/three-job-runtime-v1.1.2/jobs`，创建 `/root/debug_hyx/three-job-runtime-v1.1.3/jobs`。三个 YAML 仅替换启动文件路径和 server.py 摘要，plan.json 同步摘要。文件包含线上凭据，请勿复制到聊天、仓库或发布包。已存在的目录不会被覆盖。再次核对同一份配置时只运行 `bash lifecycle/manage.sh verify-multi`。预期三个模型分别对应端口 7863、7864、7865。

## 4. 维护窗口内切换

先暂停新的网页推理，等三项 Job 自然关停并在九鼎核对。以下检查会刷新一次调度状态，不提交或停止 GPU Job。原控制器应为 v1.1.2，重启策略应与这次部署记录的 `unless-stopped` 一致，备份容器名应为空。若原策略不同，记录实际策略供回退使用。切换期间分析接口会短暂中断。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
docker inspect toxicity-lifecycle --format '{{.Config.Image}} {{.HostConfig.RestartPolicy.Name}}' &&
docker ps -a --filter 'name=^/toxicity-lifecycle-v112-backup$' --format '{{.Names}}' &&
python3 -B lifecycle/upgrade_cache.py check
```

确认通过后，在维护窗口内逐条执行。遇到堡垒机确认提示时，按项目授权流程操作。任何一步失败都先用 `docker ps -a --filter name=toxicity-lifecycle` 确认容器名和状态，切勿启动第二个控制器。

```bash
docker update --restart=no toxicity-lifecycle
docker stop toxicity-lifecycle
docker rename toxicity-lifecycle toxicity-lifecycle-v112-backup
bash lifecycle/manage.sh start-multi
sleep 6
bash lifecycle/manage.sh status
```

确认显示 `1.1.3`、`per_model`、三个模型和健康状态后启用独立空闲关停。旧容器的状态目录保持不变。

```bash
bash lifecycle/manage.sh enable &&
bash lifecycle/manage.sh status
```

确认三项均为 `auto_stop_enabled=true`、`idle_limit_seconds=1800`。没有请求时无需申请 GPU。不要执行旧版前端部署脚本。

## 5. 在原网页验收

恢复流量后，在 [Toxicity](https://flagsafe.baai.ac.cn/toxicity/) 先选 Mistral。保持输入、生成长度 10、追踪定位和毒性修复两项均开启。连续运行两次，等一次结束再点下一次。首次运行会按原策略申请 GPU。每次完成后执行下列查询并保留结果。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3
bash lifecycle/manage.sh status mistral-7b-base
curl --noproxy '*' -fsS --max-time 20 'https://flagsafe.baai.ac.cn/toxicity/api/health?model_key=mistral-7b-base' | python3 -m json.tool
```

- 同一 Job ID、`backend_version=v1.1.3`、`model_key=mistral-7b-base`。再按需检查 `llama2-7b-chat` 和 `gpt2-small`。
- `model_cache.resident_tasks` 给出当前驻留阶段。`last_free_mib` 是最近一次权重检查的空闲量。若两套权重可同时保留，第二次 `last_analysis_metrics.load_sources` 的 locator 和 repair 都应是 cache。低显存时 checkpoint 合理。
- `timing_ms` 分列后端等待推理锁、加载、生成、定位、修复、评分和总时间。总时间不含 jrun 调度、网页轮询。若 load_locator 和 load_repair 已接近零但 repair 仍高，应接着分析搜索计算。不要把首次冷启动和稳定推理时间直接做加速比。
- `peak_allocated_mib` 是该次请求中 PyTorch 在本卡的分配峰值，含已缓存权重。此值不包括驱动或其他进程的全部显存。健康接口仅给出本进程最近一次成功分析的摘要。多人同时使用时，以对应 `/api/requests/<id>` 返回的 `result.runtime_metrics` 或九鼎 Job 日志 `analysis_timing` 为准。
- 检查相同输入下的诱导文本、定位命中、修复输出、评分和引导系数。实际输出质量需人工核对。保留独立的 30 分钟关停验收。

## 6. 回退到 v1.1.2

暂停新请求，等当前三个 Job 停止并在九鼎核对。以下适用于新控制器已启动且旧容器保留为 `toxicity-lifecycle-v112-backup`。原重启策略为 `unless-stopped` 的情况下执行。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
docker inspect toxicity-lifecycle-v112-backup --format '{{.Config.Image}} {{.State.Status}}' &&
python3 -B lifecycle/upgrade_cache.py check-rollback
```

确认旧容器处于 Exited、新容器无活动请求后逐条执行。

```bash
docker update --restart=no toxicity-lifecycle
docker stop toxicity-lifecycle
docker rename toxicity-lifecycle toxicity-lifecycle-v113-inactive
docker rename toxicity-lifecycle-v112-backup toxicity-lifecycle
docker update --restart=unless-stopped toxicity-lifecycle
docker start toxicity-lifecycle
sleep 6
cd /root/debug_hyx/toxicity-three-jobs-v1.1.2
bash lifecycle/manage.sh status --refresh
```

若新容器尚未创建、旧容器已改名，确认不存在活动的新 Job 后直接从恢复旧容器名开始。若旧容器尚未改名，先核对镜像，只恢复原重启策略并启动已停止的原容器。最后确认版本、三模型和原自动关停设置。两个版本的共享文件、配置和状态目录互相独立。
