# FlagSafe Toxicity 三模型按需部署与回退

> 此文记录历史发布包内的升级流程。当前分支的全新部署、状态检查与回退请按[运维交接手册](README.md)执行。

> 已经在运行三个 Job 的 v1.1.2 部署请使用 [后端缓存升级手册](BACKEND_CACHE.md)。下文仅适用于从单 Job 迁移。

候选包 v1.1.3 面向金山云现有单 Job 部署。第一轮只做第 1 节的检查。项目方已升级 jrun-server 并配置三个 STCP visitor，两个新增通道尚待实际 GPU Job 注册。此次切换保留原站点、Nginx、前端容器、FRP 服务和 jrun-server。本包采用 jrun v0.3.0 的逐项配对规则。v1.1.0 的端口和凭据方案不同，v1.1.1 的队列和卡型列表长度不一致，请勿使用这两个旧包切换。

| 网页模型 | model_key | 新 Job 名 | 金山云本地地址 | provider 名 / visitor 的 serverName |
|---|---|---|---|---|
| GPT-2 Small | gpt2-small | flagsafe-toxicity-gpt2 | 127.0.0.1:7863 | safelens-backend-b |
| Llama-2-7B Chat | llama2-7b-chat | flagsafe-toxicity-llama2 | 127.0.0.1:7864 | flagsafe-toxicity-llama2 |
| Mistral-7B Base | mistral-7b-base | flagsafe-toxicity-mistral | 127.0.0.1:7865 | flagsafe-toxicity-mistral |

三个端口都在 toxicity-frontend 和 toxicity-lifecycle 共享的网络空间里监听。无需开公网端口。九鼎每个 Job 内的模型服务仍监听 8000。旧 Job flagsafe-toxicity-backend 和新 GPT-2 共用 7863 对应通道，切换和回退时必须避免同时在线。

## 1. 先在 Mac 预检

在 gpu26 的文件管理器下载 `/home/hyx/Downloads/toxicity-three-jobs-v1.1.3.tar.gz` 到 Mac 桌面，保留压缩格式。此包已包含独立预检脚本。在 gpu26 执行以下命令，复制第二条命令输出的 64 位校验值。

```bash
cd /home/hyx/Downloads &&
sha256sum -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
sha256sum toxicity-three-jobs-v1.1.3.tar.gz
```

在 Mac 新开终端执行以下命令，比较两台机器上的 SHA256 是否完全一致。

```bash
cd "$HOME/Desktop" &&
shasum -a 256 toxicity-three-jobs-v1.1.3.tar.gz
```

确认一致后，继续在 Mac 执行。将已验证的摘要保存在本地，方便稍后传到金山云。预检脚本通过标准输入运行，查询当前控制器、容器内的 jrun 模块、同名 Job 和通道健康情况，刷新一次状态缓存。check 不调用 /submit 或 /kill，无需粘贴凭据。

```bash
cd "$HOME/Desktop" &&
shasum -a 256 toxicity-three-jobs-v1.1.3.tar.gz > toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
tar -xOzf toxicity-three-jobs-v1.1.3.tar.gz ./toxicity-preflight-v1.1.3.py | ssh -T baai-flagsafe 'python3 -B - check'
```

预期出现三行“监听及配置匹配”，并看到旧控制器 off、活动请求 0、作业已终止、三个新名称均无活动作业、三个端口都未收到后端 HTTP 响应。脚本会用容器内的 jrun 模块解析四组候选资源。若配对不匹配，脚本会终止且不调用 /submit。若版本与 0.3.0 不同，核对实际 CLI 入口和试算结果。若旧 Job 仍在运行，等待它自然关停后再查。若提示仍有后端响应、探测超时、状态未知或凭据不匹配，先核对九鼎任务和通道归属，保留现网，勿强制杀任务。

检查通过后，在同一个 Mac 终端执行三份脱敏调度试算。

```bash
cd "$HOME/Desktop" &&
shasum -a 256 -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
tar -xOzf toxicity-three-jobs-v1.1.3.tar.gz ./toxicity-preflight-v1.1.3.py | ssh -T baai-flagsafe 'python3 -B - dry-run'
```

脚本先检查 jrun HTTP 接口是否声明 dry_run 参数，再为每个模型单独请求一次 /submit?dry_run=true。各环境变量的值均替换成 DRY_RUN_ONLY。只有返回明确的 dry run 标记及一张候选 GPU 才接受结果。三次独立试算有可能都命中同一张空卡，不会预留资源。排队、跨模型并发额度、共享盘挂载及推理结果仍需实测。请只分享预检和试算的摘要。jrun 的原始调试日志可能含凭据，应与项目方确认先前暴露的 FRP 凭据已轮换、相关日志已脱敏。

## 2. 资源与运行方式

按负责人最新建议，专有队列优先，闲时队列备选。每个模型单独使用一张 GPU，此策略取代 A100 单卡限定和早期 V100 双卡配置。当前版本尚未验证所有模型在 32 GB V100 上执行定位和修复时的显存峰值。

```yaml
queue_name: auto
queue_category: [dedicated, idle, idle, idle]
accelerator_model: [NVIDIA_A100-SXM4-40GB, LC_NVIDIA_A800-SXM4-80GB, NVIDIA_A100-SXM4-40GB, NVIDIA_V100-PCIE-32GB]
accelerator_count: [1, 1, 1, 1]
```

- 三份 YAML 以金山云原 Job 为基础，历史发布包按 config/three-jobs.example.yaml 生成。当前分支对应 [frontend/jrun/plan.yaml](frontend/jrun/plan.yaml)。config/job.example.yaml 仅作历史单 Job 的离线测试输入，请勿直接提交。
- jrun v0.3.0 按位置匹配队列类别、卡型和卡数。依次尝试专有 A100、闲时 A800、闲时 A100、闲时 V100。A100 在不同类别各有一个候选。四组选一，每个模型申请一张卡。若都无法立即启动且有匹配的专有队列，仍可能在专有队列排队。详见 [jrun v0.3.0 自动调度配置](https://github.com/AISafetyHub/jrun/blob/v0.3.0/docs/config-reference.md#L194-L237)。
- 使用同一项目 baai-safety / baai-safety_research、同一实验 flagsafe-toxicity-jrun 和三个独立作业名。只提交当前收到推理请求的模型。控制器串行调用提交接口，提交返回后各自等待调度和推理。同一模型的并发请求共用一次启动。排队中的 Job 不会自动撤销并换卡。
- 切回已启动的模型可复用它的后端。首次使用、任务类型变化、作业释放或被抢占后仍可能需要加载权重。最多同时运行三个单卡作业，取决于项目配额和调度结果。每个模型独立计算 1800 秒空闲时间。网页切换模型或查看缓存状态不申请 GPU。
- 本包控制器为 v1.1.3，后端源码为 v1.1.3，前端资源保留 v1.1.0。迁移默认沿用九鼎已有 v1.0.4 基础镜像，新 Job 启动时安装经过校验的 server.py 和 llama_prefill.py。它们提供模型绑定及健康检查，旧单 Job 后端缺少这项契约。控制器只允许匹配的后端接收推理请求。此过程无需先推送 Harbor 或 GitHub。

## 3. 试算通过后准备发布包

下面开始写文件。先确认维护窗口和项目是否允许三个独立作业并存。第 3 至 5 节不会启动 GPU。

### 3.1 在 gpu26 将两个后端文件放到九鼎共享盘

从 Mac 执行 `ssh gpu26`，登录后执行。若预检显示基础镜像为 v1.1.3，先核实该镜像是否确实内置候选单模型代码，确认后可跳过本节。

```bash
(
  set -e
  cd /home/hyx/Downloads
  sha256sum -c toxicity-three-jobs-v1.1.3.tar.gz.sha256
  release_dir=$(mktemp -d)
  tar -xzf toxicity-three-jobs-v1.1.3.tar.gz -C "$release_dir"
  cd "$release_dir"
  sha256sum -c --quiet SHA256SUMS
  bash backend/stage-three.sh
)
```

脚本使用 gpu26 原有九鼎开发机连接。预期 server.py 和 llama_prefill.py 均显示 OK。新文件位于 `/share/project/shared/models/flagsafe/toxity/deploy/three-jobs-v1.1.3`。如目录已存在，脚本只核对文件。开发机地址变化时，核实后用 JIUDING_TARGET 覆盖默认目标。不要在金山云创建 /share。

### 3.2 在 Mac 传输金山云部署包

另开 Mac 终端。

```bash
cd "$HOME/Desktop" &&
shasum -a 256 -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
scp -O toxicity-three-jobs-v1.1.3.tar.gz toxicity-three-jobs-v1.1.3.tar.gz.sha256 baai-flagsafe:/root/debug_hyx/ &&
ssh baai-flagsafe
```

金山云默认使用 fish。**单独输入 `bash` 后回车**，等 Bash 提示符出现，再执行以下命令。后续每块报错都先停止并核对原因。

```bash
cd /root/debug_hyx &&
sha256sum -c toxicity-three-jobs-v1.1.3.tar.gz.sha256 &&
mkdir -m 700 toxicity-three-jobs-v1.1.3 &&
tar -xzf toxicity-three-jobs-v1.1.3.tar.gz -C toxicity-three-jobs-v1.1.3 &&
cd toxicity-three-jobs-v1.1.3 &&
sha256sum -c --quiet SHA256SUMS &&
python3 -B lifecycle/prepare.py dry-run &&
bash lifecycle/manage.sh build
```

仅本机构建 toxicity-lifecycle:v1.1.3。不要执行 docker compose up，保留项目方新配的前端容器和网络空间。

## 4. 准备三份独立 YAML

在金山云安排短维护窗口，暂停新的网页运行请求，等待正在处理的请求结束。使用九鼎作业列表交叉确认旧 Job 和三个新名称都没有活动任务。正常流量未暂停时不要切换。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
python3 -B lifecycle/prepare.py check &&
python3 -B lifecycle/prepare.py prepare &&
bash lifecycle/manage.sh verify-multi &&
bash lifecycle/manage.sh timeout 1800
```

- 生成目录为 `/root/debug_hyx/three-job-runtime-v1.1.3/jobs`。其中 plan.json 和三个模型对应的 YAML 仅供 root 读取。服务按名称和端口提取对应 STCP 密钥。旧 Job 配置和 visitor 文件保持原样。不要把生成目录上传到仓库或发到聊天中。
- 若生成目录已存在，脚本会停止并保护已有文件。若只是再次验证同一批配置，单独执行 verify-multi。若通道、密钥、基础镜像或资源配置已变，先核对并归档旧的候选目录，切勿移动正在挂载的目录。
- verify-multi 以禁用网络的一次性容器验证加载，输出三行模型、Job 名和端口。确认输出与文首表格一致。timeout 写入新部署的 lifecycle/state，旧版控制器的状态文件保持不变。

## 5. 在维护窗口内切换控制器

以下操作会短暂中断分析接口。确认备份容器名没有被占用。保留原容器和重启策略用于回退。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
docker ps -a --filter 'name=^/toxicity-lifecycle-single-backup$' --format '{{.Names}}' &&
docker inspect toxicity-lifecycle --format '{{.Config.Image}} {{.HostConfig.RestartPolicy.Name}}' &&
/root/debug_hyx/flagsafe_lifecycle/manage.sh status --refresh
```

若第一条查询打印了备份容器名，或旧控制器非 off、仍有请求、等待关停、状态不确定，请停在此处。继续时保持维护窗口。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
test ! -e previous-restart-policy &&
test -z "$(docker ps -aq --filter 'name=^/toxicity-lifecycle-single-backup$')" &&
python3 -B lifecycle/prepare.py check &&
docker inspect toxicity-lifecycle --format '{{.HostConfig.RestartPolicy.Name}}{{if .HostConfig.RestartPolicy.MaximumRetryCount}}:{{.HostConfig.RestartPolicy.MaximumRetryCount}}{{end}}' > previous-restart-policy &&
docker update --restart=no toxicity-lifecycle &&
docker stop toxicity-lifecycle &&
docker rename toxicity-lifecycle toxicity-lifecycle-single-backup &&
bash lifecycle/manage.sh start-multi &&
sleep 6 &&
bash lifecycle/manage.sh status
```

若容器仍在启动，稍后重查 status。仅在返回版本 1.1.3、mode 为 per_model、三个模型都出现且没有未确认请求时继续。首次缓存显示 idle 或 stale 属正常情况。若命令中断，先用 docker ps -a 核对名称，再按第 7 节处理。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
bash lifecycle/manage.sh enable &&
bash lifecycle/manage.sh status &&
curl --noproxy '*' -fsS --max-time 15 https://flagsafe.baai.ac.cn/toxicity/api/models | python3 -m json.tool
```

确认每个模型 auto_stop_enabled 为 true、idle_limit_seconds 为 1800，公网接口返回三项模型。再更新网页状态展示。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
bash frontend/deploy.sh apply
```

保存脚本打印的前端回退命令。它会备份并更新 index.html、app.js 和 styles.css，不重启容器。容器日后重建前要将修改后的资源打进镜像，同时保留项目方的三通道配置。

## 6. 在原网站验收

打开 [FlagSafe Toxicity](https://flagsafe.baai.ac.cn/toxicity/)，使用 Command + Shift + R 强制刷新，或新开隐私窗口。先只切换下拉框，确认没有提交。以下命令查看缓存状态和控制器日志。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3
bash lifecycle/manage.sh status
docker logs --since 10m toxicity-lifecycle 2>&1 | grep -E 'Submitting |Idle limit reached|completed|failed' | tail -30
```

**从点击运行开始会实际申请 GPU。** 先用 GPT-2 单次生成，再分别用 Llama 和 Mistral 完成分析。每次只点击一次。确认以下各项后再结束维护窗口。

| 操作 | 验收依据 |
|---|---|
| 只运行 GPT-2 | 只有 GPT-2 提交，返回 model_key 为 gpt2-small |
| 运行 Llama、Mistral | 各自产生不同的 Job UUID。任务启动后健康接口返回匹配的 model_key，网页显示正确结果 |
| 在 30 分钟内切回 GPT-2 | 若任务仍在，复用原 UUID。只切换模型不会触发提交 |
| 单模型排队 | 其他已运行模型可以独立推理。无需连续点击、重复提交或重启 jrun-server |
| 任务取消或被抢占 | 确认旧 Job 终止后，旧请求给出失败提示。再次点击可重新申请。无需为了验收终止其他业务任务 |
| 空闲关停 | 逐个模型核对最后一次请求结束后 1800 秒加上巡检和平台释放时间，仅对应 Job 停止。仍在处理请求的模型不应被停止 |

对已启动的模型进行一次性核对。冷启动期间或未使用的模型可能返回 503，先看调度状态。模型 status 的 --refresh 会显式请求 jrun，不要将其用作定时监控。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3
for model in gpt2-small llama2-7b-chat mistral-7b-base; do
  bash lifecycle/manage.sh status --refresh "$model"
  curl --noproxy '*' -sS --max-time 15 -w '\nHTTP %{http_code}\n' "https://flagsafe.baai.ac.cn/toxicity/api/health?model_key=$model"
done
```

在九鼎确认实际卡型、可见 GPU 数和显存占用。验证默认样例的生成、定位、修复与 Llama 前缀评分。需要比较切换速度时，分开记录首次冷启动时间和同一 Job 再次请求的耗时。调度、推理、FRP 连通三者应分别验证。

## 7. 回退

若只需撤销页面改动，执行第 5 节中 frontend/deploy.sh 打印的完整回退命令。若要恢复原单 Job，先暂停新请求，确认每个新 Job 都已停止，尤其是 GPT-2 已释放 7863 通道。检查三个模型 active_requests 均为 0、没有提交结果未知或停止未完成的情况。未发过任何请求且新控制器启动失败时，也应先在九鼎确认未产生作业。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3
docker ps -a --filter name=toxicity-lifecycle --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
bash lifecycle/manage.sh status --refresh
```

若单 Job 备份存在、新控制器名为 toxicity-lifecycle，且已核对上述条件，执行以下命令。若新容器从未创建，从恢复备份名称那一行开始。若原容器仍名为 toxicity-lifecycle，只恢复其重启策略和运行状态。

```bash
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3 &&
test -s previous-restart-policy &&
docker inspect toxicity-lifecycle-single-backup --format '{{.Config.Image}}' &&
test "$(docker inspect toxicity-lifecycle --format '{{.Config.Image}}')" = toxicity-lifecycle:v1.1.3 &&
docker update --restart=no toxicity-lifecycle &&
docker stop toxicity-lifecycle &&
docker rename toxicity-lifecycle "toxicity-lifecycle-three-backup-$(date +%Y%m%d%H%M%S)" &&
docker rename toxicity-lifecycle-single-backup toxicity-lifecycle &&
docker update --restart="$(cat previous-restart-policy)" toxicity-lifecycle &&
docker start toxicity-lifecycle &&
sleep 6 &&
/root/debug_hyx/flagsafe_lifecycle/manage.sh status --refresh
```

若更新过静态资源，同步执行之前保存的前端回退命令。确认旧控制器和自动关停策略已经恢复。保留两套配置、状态、静态备份以及共享盘上的版本目录供排查。新旧控制器不能同时占用 8091。
