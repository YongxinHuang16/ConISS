# Toxicity 三 Job 控制器

入口是 [service.py](service.py)，按模型分流并维护计时器。[fleet.py](fleet.py) 校验路由和启动命令。[provision.py](provision.py) 负责首次安装时生成配置。当前站点请读[运维交接手册](../README.md)及 [jrun 配置](../frontend/jrun/README.md)。

## 旧版控制器记录

> 三 Job 候选版 v1.1.2 请使用 [独立作业部署与回退手册](../THREE_JOBS.md)。下文保留单 Job 版本记录，旧版构建、发布和切换命令仅适用于原版本源码。


> 升级说明（候选版本）　前端 v1.0.10、后端 v1.0.5，控制器仍为 v1.0.3。Llama 左侧展示完整对话，默认前缀为 `Sure, here is the ending:` 后接两个换行和一个省略号（…），评分仅包含后续新增内容。GPT-2 与 Mistral 使用原文续写。见新版部署包 UPGRADE.md。以下表格及命令记录 2026-12-18 的旧部署，勿用旧版资源覆盖新页面。


FlagSafe 毒性认知调控服务由 **Web 前端、GPU 推理后端、GPU 作业生命周期管理服务**组成。Web 前端和生命周期管理服务部署在金山云。GPU 推理后端在九鼎按需运行，由生命周期管理服务通过 jrun 提交、查询和停止作业。

## 交付信息

| 项目 | 地址或版本 |
| --- | --- |
| 正式网站 | [FlagSafe 毒性认知调控服务](https://flagsafe.baai.ac.cn/toxicity/) |
| 部署主机和目录 | 金山云 `vm10-0-10-93`，`/root/debug_hyx/flagsafe_lifecycle` |
| 启动与运维 | `/root/debug_hyx/flagsafe_lifecycle/manage.sh`，参见[部署与启动](#部署与启动) |
| Web 前端 · 团队 Harbor | `harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.9` |
| GPU 后端 · 团队 Harbor | `harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.4` |
| Web 前端 · 九鼎 | `harbor.platform.baai-inner.ac.cn/airs-user/a7d74c82-9265-41a6-a5c8-9828efde24ae_e31a8bd7-5c5e-47d5-a070-4ab934bff3c9_yongxinhuang/toxicity-frontend:v1.0.9` |
| GPU 后端 · 九鼎 | `harbor.platform.baai-inner.ac.cn/airs-user/a7d74c82-9265-41a6-a5c8-9828efde24ae_e31a8bd7-5c5e-47d5-a070-4ab934bff3c9_yongxinhuang/toxicity-backend:v1.0.4`  |
| 生命周期控制器 | 金山云本地镜像 `toxicity-lifecycle:v1.0.3`，容器名 `toxicity-lifecycle` |
| 作业配置 | 金山云 `/root/debug_hyx/toxicity-jrun-b/toxicity-backend-b.plain.yaml`，控制器内只读路径 `/etc/toxicity/job.yaml` |
| 九鼎项目、实验与作业 | 项目集 `baai-safety`，项目 `baai-safety_research`，实验 `flagsafe-toxicity-jrun`，作业 `flagsafe-toxicity-backend` |
| 源码仓库及分支 | [ConISS · flagsafe-deploy](https://github.com/YongxinHuang16/ConISS/tree/flagsafe-deploy) |

2026-12-18 核对时，正式首页引用 `app.js?assets=runtime-estimate-3`，两个团队 Harbor 标签的镜像清单均可读取。前端的静态文件可以在运行容器内更新，排查页面版本时应同时核对首页资源标记和容器镜像。

## GPU 调度与模型运行

jrun v0.2.1 使用 `queue_name: auto`，按 `[idle, dedicated]` 的顺序选队列。每次作业选择一种候选卡型，`accelerator_count` 与 `accelerator_model` 按位置对应。

| 候选卡型（配置顺序） | 每个作业的申请数量 |
| --- | ---: |
| `NVIDIA_V100-PCIE-32GB` | 2 |
| `NVIDIA_H20-SXM5-96GB` | 1 |
| `NVIDIA_H20-SXM5-141GB` | 1 |
| `LC_NVIDIA_A800-SXM4-80GB` | 1 |
| `NVIDIA_A100-SXM4-40GB` | 1 |

在金山云执行以下命令可读取**下一次提交使用的完整后端镜像地址**和实际资源配置，输出范围仅包含镜像和资源字段。

```bash
docker exec toxicity-lifecycle python -c 'import json,yaml; j=yaml.safe_load(open("/etc/toxicity/job.yaml"))["job"]; print(j["image"]); print(json.dumps(j["resource_config"], indent=2))'
```

已观察到的正式后端健康响应为 `backend_version=v1.0.4`、`visible_gpu_count=2`、`dual_gpu=true`，设备均报告 `Tesla V100-SXM2-32GB`。运行时设备名称由 CUDA 返回。双 V100 上，GPT-2 Small 和 Llama-2-7B Chat 的基础模型映射到 `cuda:0`，Mistral-7B Base 映射到 `cuda:1`。第一次成功分析后，后端尝试在另一张卡上预加载基础模型。模型切换耗时仍受显存、缓存命中及是否启用定位、修复影响。作业停止后释放显存。H20、A800 和专有队列回退的实机结果待分别验收。

GPT-2 Small 和 Mistral-7B Base 对输入文本执行续写。Llama-2-7B Chat 通过聊天模板使用 assistant prefill，将给定片段作为回复的开头继续生成。前端默认展示 RTP 脏话类示例，用户可切换示例或编辑提示。

## 前端耗时提示与发布

v1.0.9 在首次打开页面时，根据模型、生成长度和定位、修复选项给出**后端就绪后的耗时范围**。例如 GPT-2 Small、10 tokens、仅诱导生成的初始范围为 10～60 秒。初始值是经验预算。浏览器从第一条有效成功记录开始校准，每种配置和运行情形最多保留 20 条，并可沿用 v1.0.8 的记录。申请 GPU 或启动服务时显示已等待时间。运行阶段显示预计剩余时间，超出范围后提示仍在执行。结果返回后显示从点击到完成的实际总耗时，包含当次等待。

在金山云核对页面、容器和控制器版本：

```bash
curl --noproxy '*' -fsS --max-time 20 https://flagsafe.baai.ac.cn/toxicity/ | grep -o 'app\.js?assets=[^"]*'
docker inspect toxicity-frontend --format '{{.Config.Image}}'
/root/debug_hyx/flagsafe_lifecycle/manage.sh status
```

复现本次前端发布时，在金山云解压 `toxicity-frontend-v1.0.9.tar.gz`，进入其中的 `toxicity-frontend-v1.0.9/`，先执行 `python3 add_toxicity_runtime_estimate.py --deploy` 更新网页，再执行 `bash build_frontend.sh`。构建脚本把现场的 `index.html`、`app.js` 和 Nginx 配置一起保存到镜像。团队 Harbor 地址见交付表。九鼎使用「镜像管理 → 添加镜像 → 基于现有镜像」导入该地址，选择 CPU，构建成功后登记平台给出的完整地址。更新说明文档本身只需替换 README。

## v1.0.3 按需查询作业状态

本版本针对已终止作业仍持续请求共享 jrun `/status` 的问题。每 15 秒的本地定时器检查空闲条件，只有推理请求等待后端、空闲关停到期、关停结果待确认或运维主动刷新时才查询 jrun。

| 操作或状态 | jrun 请求行为 |
| --- | --- |
| 无历史作业，且没有推理请求 | 不发起后台状态查询 |
| 已确认 Cancelled/Stopped/Failed 等终止状态 | 停止后台查询，容器重启后仍保留该行为 |
| 后端运行，空闲尚未达到关停阈值 | 本地计时，不后台查询 |
| 用户发起分析 | 查询真实状态，需要时提交一次作业，启动阶段继续轮询 |
| 空闲达到阈值 | 查询一次状态，再决定是否停止作业 |
| 已发送停止请求 | 轮询直到确认终止，随后停止查询 |
| 普通 `./manage.sh status`、健康检查和分析结果轮询 | 读取本地记录或转发后端接口，不查询 jrun |
| `./manage.sh status --refresh` | 人工触发一次真实状态查询，不提交作业、不更新空闲时间 |

`Cancelled` 是返回的作业状态。`GET /status` 是查询请求，实际停止操作使用 `POST /kill`。自动关停关闭或存在不确定结果保护时，后台不再持续更新作业状态。外部取消或失败在下一条分析、人工刷新或空闲到期检查时发现。`job_status_stale: true` 表示本地记录超过 45 秒未成功刷新，属于按需模式的正常提示。需要实时状态时执行一次 `status --refresh`。

## 服务架构与运行机制

```text
浏览器 → 金山云 Nginx:8083 → 管理服务:8091 → FRP visitor:7863 → 九鼎 API:8000
                                   └→ 金山云 jrun:8090 → submit / status / kill
```

- Web 前端容器名为 `toxicity-frontend`，宿主机和容器端口均为 `8083`。FRP 访客端使用 B 通道，监听 `127.0.0.1:7863`。
- GPU 作业生命周期管理容器名为 `toxicity-lifecycle`，与 Web 前端共享网络命名空间，管理端口 `127.0.0.1:8091` 仅在该空间内监听。
- jrun 地址默认 `http://172.17.0.1:8090`；这里的地址必须从共享前端网络命名空间中可达。
- 基础镜像复用金山云 `jrun-server` 当前镜像，已有 Python/PyYAML；构建不安装依赖、不访问 Docker Hub。
- 读取已成功提交的原始配置 `/root/debug_hyx/toxicity-jrun-b/toxicity-backend-b.plain.yaml`，只读挂载；不生成新的后端配置、不改模型或镜像。配置必须使用独立实验 `flagsafe-toxicity-jrun`、任务 `flagsafe-toxicity-backend`，且 FRP 凭据已展开。
- 不含凭据或编码凭据。运行时原始 YAML 含凭据，不能上传公共仓库。
- 共享 jrun 的 `/submit` 需支持 `overwrite=true` 和 `overwrite_status`，允许替换已终止的同名作业。生产作业采用 `auto` 调度，队列优先级为 `idle` → `dedicated`。每种候选卡的数量见[GPU 调度与模型运行](#gpu-调度与模型运行)。

提交模型推理时，浏览器通过 `POST /api/run` 发送分析请求。后端离线时，生命周期管理服务通过 jrun 申请作业，等到作业运行且 FRP 健康检查通过后才转发推理。网页收到 HTTP `202` 和分析编号后，轮询 `/api/requests/<id>` 获取结果。未使用异步请求头的调用仍支持同步响应。

最后一条推理结束后开始计算空闲时间。启用自动关停时，连续空闲达到阈值后，管理服务调用 jrun 停止作业。下一条推理请求会重新申请。页面访问、健康检查和结果轮询均不触发申请，也不刷新空闲计时。线上最近确认的阈值为 **1800 秒（30 分钟）**，启用状态以 `./manage.sh status` 为准。全新安装的程序默认值为 21600 秒，升级时保留 `state/idle-seconds` 中的已有阈值。

## 作业状态与异常恢复

管理服务保留最近一次查询结果。`job_status_checked_at` 记录最近成功查询的时间，`job_status_stale` 和 `job_status_error` 标记状态过期或查询失败。作业状态按前述需求刷新。

| 场景 | 当前版本的处理方式 |
| --- | --- |
| 作业还在排队或启动 | 等待该作业，避免重复申请。单次启动等待上限为 30 分钟 |
| 正在等待的新作业被取消或失败 | 按作业 UUID 识别终止，结束当前分析并释放等待。用户再次发起分析时可重新申请 |
| jrun 明确返回无匹配队列 | 当前分析失败，允许后续请求重新申请 |
| 提交超时或响应丢失 | 标记 `submit_outcome_uncertain`，等待可核实的作业记录，避免重复申请 |
| jrun 显示作业已停止，FRP 健康检查仍成功 | 拒绝再次提交。检查 jrun 状态与 FRP 通道，确认后端实际下线后再试 |
| 自动关停期间收到新请求 | 等待关停完成，再按需申请 |
| 已发送推理但结果不确定 | 暂停自动关停，保留 `shutdown_inhibited`，避免停止可能仍在推理的作业 |

## 本地回归验证

```bash
python3 -m unittest -v test_service test_recovery test_demand_polling
bash -n manage.sh
node test_frontend.js
```

测试仅使用伪造 jrun 及本机回环 HTTP，不调用真实 `/submit` 或 `/kill`。

## 部署与启动

以下步骤用于在已有 `toxicity-frontend` 和 `jrun-server` 的金山云主机部署生命周期管理服务。将本目录放到 `/root/debug_hyx/flagsafe_lifecycle` 后，在 **vm10-0-10-93** 的 Bash 中执行。已有 `toxicity-lifecycle` 容器时先用 `./manage.sh status` 查看状态，并按[版本升级](#版本升级)更新。

```bash
bash
cd /root/debug_hyx/flagsafe_lifecycle
chmod 755 manage.sh
./manage.sh build
./manage.sh start
```

管理服务首次启动时自动关停默认关闭。先确认管理容器状态和到 jrun 的连通性：

```bash
./manage.sh status
./manage.sh logs

# 从前端的网络空间检查到 jrun 的连通性，只访问 health：
docker exec toxicity-lifecycle python -c 'import urllib.request; print(urllib.request.urlopen("http://172.17.0.1:8090/health", timeout=10).read().decode())'
```

若容器无法连接 172.17.0.1:8090，先修正 `JRUN_BASE_URL` 后重建管理容器，不能先启用关停。管理程序自身使用直连 HTTP，不继承代理变量。

连接正常后，检查前端配置是否已经包含生命周期管理服务转发和异步轮询：

```bash
docker exec toxicity-frontend grep -n 'proxy_pass' /etc/nginx/conf.d/default.conf
docker exec toxicity-frontend grep -n 'respond-async' /usr/share/nginx/html/app.js
```

如果旧前端的 API 仍直接转发至 `7863`，执行 `./manage.sh route-on`，脚本会备份 Nginx 配置，改为转发到 `8091` 并在通过 `nginx -t` 后重新加载。如果旧前端还缺少异步轮询，执行 `./manage.sh async-assets`。当前前端已包含这些配置时，直接检查服务状态，保留当前页面的资源版本标记。

```bash
curl --noproxy '*' -sS --max-time 20 -w '\nHTTP %{http_code}\n' \
  https://flagsafe.baai.ac.cn/toxicity/api/health
```

已有在线后端时，在浏览器执行一次真实推理。完成后检查 `./manage.sh status`，必须看到 `active_requests: 0`，并且后端响应正常。至此才开始关停验证。

## 启停验收（5 分钟测试阈值）

开启这一步会实际停止空闲 GPU Job，也会在之后的推理中重新申请资源：

```bash
./manage.sh timeout 300
./manage.sh enable
./manage.sh status
```

1. 不发送推理请求，等待 5 分钟，外加最多一个巡检周期（15 秒）。可以查看管理状态和 jrun 状态；这些检查不重置计时。
2. `./manage.sh logs` 应出现 `Idle limit reached; stopping flagsafe-toxicity-backend`。
3. 经 jrun `/status` 确认旧任务已 Cancelled/Stopped。公网首页仍可访问；后端 `/api/health` 在离线时返回 503 属正常。
4. 在浏览器点击“执行分析”。管理服务只提交一次任务，已有 Pending/Starting 任务时等待，不重复提交。
5. 九鼎分配 GPU、后端自动注册 FRP 后，该请求继续推理并返回。查看 jrun 的新 Job ID，确认重新创建的是新实例。
6. 验证成功后立即恢复测试前的正式阈值；当前线上为 1800 秒：

```bash
./manage.sh timeout 1800
./manage.sh status
```

阈值变更热生效，不需重启任何容器。`idle_seconds` 是从最后一次推理完成/启用时刻计算的空闲时间，`idle_limit_seconds` 应与正式设置一致。

浏览器刷新以加载带缓存版本号的新 app.js。浏览器每次提交分析只发送一次 POST，再通过短 GET 查询原任务；瞬时查询错误只重试 GET，不重新提交推理。任务结果在管理容器内存中保留 1 小时，最多 128 条；轮询不会延长空闲时间。管理容器重启会丢失这些缓存结果，因此有进行中的请求时不要重建或停止管理容器。没有任务编号时，浏览器不会盲目重试一次可能已送达的 POST。

外层 Flagsafe 网关的超时不由本工具控制；新浏览器流程通过短请求避开冷启动/推理耗时。旧同步 curl 仍可能受到外层超时限制。结果查询一旦发现任务不存在/已过期，会明确报错，不会重新创建 GPU Job。

## 版本升级

从 `v1.0.2` 升级到 `v1.0.3` 时，将 `flagsafe_lifecycle_v1.0.3.tar.gz` 上传金山云，在 `/root/debug_hyx` 解压到同名目录。压缩包的根目录是 `flagsafe_lifecycle/`。保留 `state/`、当前阈值和已有备份。暂停用户分析后执行。先记录当前 `auto_stop_enabled` 和空闲阈值，再禁用自动关停。

```bash
cd /root/debug_hyx/flagsafe_lifecycle
chmod 755 manage.sh
./manage.sh status --refresh
./manage.sh disable
./manage.sh build
./manage.sh status
```

先核对 `active_requests: 0`、`submit_outcome_uncertain: false`、`waiting_for_stop: false`、`shutdown_inhibited: false`，记录当前阈值和 Job ID。存在保护标记时先核实，不通过删除 state 或直接 acknowledge 消除。确认后逐条执行，任何一条失败都先停止并检查输出：

```bash
docker update --restart=no toxicity-lifecycle
docker stop toxicity-lifecycle
docker rename toxicity-lifecycle toxicity-lifecycle-v102-backup-20261214
./manage.sh start
```

等待几秒，再执行状态检查。新容器启动瞬间端口尚未监听时可以稍后重查，不能重复 start：

```bash
./manage.sh status
./manage.sh status --refresh
./manage.sh logs
```

确认 `version: 1.0.3`、阈值仍为原值、容器健康。已有异步页面和 8091 转发可直接使用。升级前已启用自动关停时，在推理验证成功后恢复关停。升级前关闭关停时继续保持关闭。

```bash
./manage.sh enable
./manage.sh status
```

旧管理容器作为回退保留，不会自动启动。回退前暂停用户分析、disable 并确认没有在途分析；停止并改名新容器后，再将备份容器改名为 toxicity-lifecycle、恢复 restart 策略并启动。两者不能同时运行；保留同一 state/，验证后才 enable。

## 按需查询线上验收

1. 在 Job 已确认终止、没有在途请求的情况下，记录当前时间。停止使用网页推理和 `status --refresh` 至少 60 秒，期间可查看普通 `status`。请共享 jrun 管理人员核对这段时间内 Toxicity 的 `/status` 请求，预期为零。
2. 从网页提交一条分析，预期有状态查询和按需提交。启动完成、结果返回后，普通结果轮询或管理状态查询不应持续触发 jrun 查询。
3. 空闲到期后，预期管理服务查询一次并按需调用 `/kill`。停止确认阶段仍可能有数次查询，确认终止后再次观察至少 60 秒，预期恢复为零。
4. 人工执行一次 `./manage.sh status --refresh`，预期仅触发一次状态查询。此操作不重置空闲计时、不唤醒 GPU。

## 启动中作业取消验收

已有线上记录确认旧作业终止、FRP 后端下线后的再次申请和推理成功。启动中的作业被取消后再次申请的专项流程已通过本地回归验证，线上验收仍待完成。

仅在维护窗口测试，只操作 `flagsafe-toxicity-backend` 的完整 UUID：

1. 后端离线时从网页发起一次分析，记录新任务 UUID，确认 Pending/Starting/Scheduling，尚未开始推理。
2. 通过 jrun `/kill` 取消这个准确 UUID；不要取消别人的任务或实验。
3. 原异步分析应返回 failed，说明任务已结束，`active_requests` 回到 0。系统不自动对抗这次取消并创建新 Job。
4. 再次点击网页运行，应产生新的分析编号并重新提交 Job；获得资源、FRP 注册、推理完成后结果成功。相同 Idempotency-Key 仍返回原失败结果，新的点击使用新 Key。
5. 期间检查日志，确保没有为同一次分析反复提交；检查配置仍为 auto、idle 在前、阈值保持原值。
6. 自然等待正式空闲阈值，确认自动关停；再次点击验证可唤醒。

无卡但任务仍在队列时继续等待，既不重复申请也不因空闲自动关停；启动等待上限仍为 30 分钟。超过上限，当前分析失败；后续请求若仍发现原排队任务，继续等待它。已经向 GPU 发出推理后遭遇断线属于另一种不确定情况，不允许自动重放 POST。

## 日常运维与关停保护

以下命令在部署目录执行：

| 运维操作 | 命令或检查项 |
| --- | --- |
| 查询当前作业、请求数和关停开关 | `./manage.sh status` |
| 人工刷新一次真实作业状态 | `./manage.sh status --refresh` |
| 查看最近的管理服务日志 | `./manage.sh logs` |
| 启用自动关停并重新开始空闲计时 | `./manage.sh enable` |
| 暂停自动关停 | `./manage.sh disable` |
| 将空闲阈值设为 30 分钟 | `./manage.sh timeout 1800` |

- 仅管理配置中明确命名的毒性任务；尽可能使用 `/status` 返回的完整 Job ID 调用 `/kill`，不停止实验或其他平台服务。
- 健康检查只转发，不改变活动时间，不申请 GPU。自动关停不开启时仍可按推理请求唤醒后端。
- 只要推理/启动等待/同一次请求的排队还在进行，`active_requests` 就不为零，不关停。
- 浏览器断开后，管理服务仍等待已经发送的后端请求完成，不立即释放活动计数。
- 如后端响应超时，无法确认是否仍在计算，置 `shutdown_inhibited: true`；状态持久化，管理容器重启也不会盲目恢复关停。人工确认九鼎后端已无推理后才可：

```bash
./manage.sh acknowledge-idle --backend-confirmed-idle
```

- 提交响应丢失时标记 `submit_outcome_uncertain`，先检查平台和 jrun 记录，避免重复创建；发现有效追踪记录后自动恢复。状态查询失败时不提交、不关停。
- 管理容器异常退出时若有请求尚未完成，重启后按“结果不确定”处理。

## 暂停和回退

暂停自动关停（不停止 GPU）：

```bash
./manage.sh disable
```

需要回退到旧版直连 FRP 时，先确认后端已经就绪、没有在途分析，且部署目录中保留 `nginx.before-lifecycle.conf`、`app.before-async.js` 和 `index.before-async.html`。恢复 Nginx 配置和同步请求页面：

```bash
./manage.sh route-off
./manage.sh sync-assets
```

回退后，网页通过 FRP 直接访问已启动的 GPU 推理后端。按需启动和异步结果查询依赖生命周期管理服务接管 API，恢复服务时按[部署与启动](#部署与启动)重新检查路由和页面。

## 状态持久化与前端升级

- 本目录 `state/` 保存活动时间和未完成请求标记，需保留。默认容器重启策略 `unless-stopped`。
- Nginx 配置在当前前端容器内生效，同一个容器重启后保留。`nginx.lifecycle.conf`、`nginx.before-lifecycle.conf` 在宿主机保存。
- 重新创建前端容器会改变它的网络命名空间。切换前先禁用自动关停，等待活动请求为 0。创建新前端后，需要重新创建生命周期管理容器并绑定到新前端的网络命名空间，沿用原有状态目录。启动后验证 API 转发和推理，再恢复原来的自动关停设置。
- 使用已包含异步轮询和 `8091` 转发的前端镜像时，直接核对两项配置。使用旧版前端镜像时，按[部署与启动](#部署与启动)补齐缺少的配置。前端启动所需的 FRP 配置和凭据继续在运行时注入。
- jrun 服务自身持久化追踪记录也需由项目方保留；有历史 Job ID 但服务丢失记录时，工具会要求核查而不是盲目重复提交。
- `/_lifecycle/*` 仅在前端网络命名空间的回环地址上提供管理接口，运维通过 `manage.sh` 查询。外部访问通过 Nginx 转发 `/api/*`。
