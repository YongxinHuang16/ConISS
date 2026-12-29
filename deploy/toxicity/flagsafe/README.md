# FlagSafe Toxicity 部署与运维交接

[正式网站](https://flagsafe.baai.ac.cn/toxicity/) · [项目分支](https://github.com/YongxinHuang16/ConISS/tree/flagsafe-deploy) · [镜像构建、发布和回退](PUBLISH.md)

**接管现网请从第 1 节开始。** 新主机或隔离环境请从第 2 节开始。金山云常驻网页和一个控制器。九鼎为三个模型分别提供独立的 GPU Job，用户首次运行所选模型时才申请算力。网页加载和模型下拉框切换都不会申请 GPU。

| 维护对象 | 仓库入口 | 交付版本或用途 |
| --- | --- | --- |
| 网页、Nginx、FRP visitor | [页面源码](frontend/site/) · [前端 Dockerfile](frontend/Dockerfile) · [启动脚本](frontend/start_frontend.sh) | 前端 v1.1.4 |
| 金山云部署 | [compose.yaml](compose.yaml) · [源码构建覆盖文件](compose.build.yaml) | frontend 和 lifecycle 两个服务 |
| GPU 资源、FRP provider | [前端侧 jrun 配置](frontend/jrun/) · [三路 visitor](config/frpc-visitor.toml.example) | jrun 0.3.0，单模型单卡 |
| 任务管理 | [控制器源码](lifecycle/service.py) · [镜像](lifecycle/Dockerfile) · [管理脚本](lifecycle/manage.sh) | v1.1.3，独立计时和回收 |
| GPU 推理 | [后端源码与依赖](backend/) · [后端 Dockerfile](backend/Dockerfile) · [启动脚本](backend/start_backend.sh) | 后端 v1.1.3，三个 Job 共用镜像 |

```text
浏览器 /toxicity/ → 平台网关 → 金山云 :8083 Nginx
  ├─ 网页文件 → /usr/share/nginx/html
  └─ /toxicity/api/* → 127.0.0.1:8091 控制器
       ├─ jrun-server :8090 → 九鼎提交、查询、停止
       └─ 模型对应的本地 visitor → 共享 FRPS → 九鼎 provider → Job 内 :8000
```

控制器和前端共用网络命名空间。仅 8083 用于网关接入。8091 和三个 visitor 只监听容器内的回环地址。共享 jrun-server 和 FRPS 由平台维护，本项目的 Compose 不创建这两项服务。

## 1. 接管金山云现网

以下为 v1.1.3 发布包的部署记录。用容器挂载核对现场路径。旧目录 `/root/debug_hyx/flagsafe_lifecycle` 仅供单 Job 版本追溯。

| 交付项 | 路径 |
| --- | --- |
| 金山云机器部署目录 | `/root/debug_hyx/toxicity-three-jobs-v1.1.3` |
| 启动方式 | `/root/debug_hyx/toxicity-three-jobs-v1.1.3/README.md` 第 4 节，对应[发布包手册](BACKEND_CACHE.md) |
| 三份运行 YAML 和 plan.json | `/root/debug_hyx/three-job-runtime-v1.1.3/jobs` |
| 状态与自动关停开关 | `/root/debug_hyx/toxicity-three-jobs-v1.1.3/lifecycle/state` |
| 九鼎模型与旧镜像的代码覆盖目录 | `/share/project/shared/models/flagsafe/toxity` 和其下的 `deploy/three-jobs-v1.1.3` |

在有权限的运维终端连接金山云，原运维 Mac 使用 `ssh -t baai-flagsafe bash`。以下命令在金山云 Bash 执行，只读检查容器与状态。

```bash
hostname
cd /root/debug_hyx/toxicity-three-jobs-v1.1.3
docker inspect toxicity-frontend toxicity-lifecycle --format '{{.Name}} {{.Config.Image}} {{.State.Status}} {{range .Mounts}}{{.Source}} -> {{.Destination}} {{end}}'
bash lifecycle/manage.sh status
curl --noproxy '*' -fsS --max-time 15 https://flagsafe.baai.ac.cn/toxicity/api/models | python3 -m json.tool
```

预期站点返回 `mode=per_model` 和三项模型。控制器的 `job_status_stale=true` 说明最近没有刷新平台记录，需要核实时执行一次 `bash lifecycle/manage.sh status --refresh`。避免用定时任务持续刷新 jrun。检查镜像时同时核对[前端静态版本](frontend/README.md)和[后端运行版本](backend/README.md)。Harbor 上传或九鼎登记不会自动替换现网容器。

现网已经存在同名容器时，保留当前管理方式。前端已经运行、控制器只是停机且挂载和网络仍匹配时，可以使用 `docker start toxicity-lifecycle` 恢复原容器。只有原控制器已移出且完成旧作业核对，才按原发布包说明使用 `start-multi`。单 Job 的 `start` 不适用于这里。不要在原服务旁再启动第二套控制器。

## 2. 在新环境准备依赖

1. 在 Linux amd64 主机准备 Docker Engine、Compose v2、Bash、Python 3.11、PyYAML 和 curl。源码构建还需要 GNU tar 和 sha256sum。使用已有的 Docker 管理权限，后续操作使用同一系统账号。
2. 申请团队 Harbor 读取权限、九鼎项目集 `baai-safety` 下 `baai-safety_research` 的任务与私有镜像权限，以及共享模型目录的读取权限。核对九鼎后端完整地址。缺少后端镜像时先按[发布手册](PUBLISH.md)导入。
3. 由平台提供已登录的 jrun HTTP 服务，核对 Docker 默认网桥能访问它。金山云记录为 `http://172.17.0.1:8090`。共享 FRPS 需确认 visitor 地址、provider 地址、token 和三条 STCP 通道的密钥。已有相同名称的 provider 时，先完成旧服务交接。
4. 网关将 `/toxicity/` 反代到本机 8083。8083 仅向项目网关开放。九鼎 Job 内须能读取[模型、SAE 和修复资源](backend/README.md)。

```bash
git clone --branch flagsafe-deploy --single-branch https://github.com/YongxinHuang16/ConISS.git
cd ConISS/deploy/toxicity/flagsafe
docker compose version
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install PyYAML==6.0.2
docker login harbor.baai.ac.cn
```

以下第 3 至 5 节均从本目录执行。使用 Python 3.10 时额外安装 `tomli`。没有旧控制器、旧 YAML 或开发机个人目录也可全新部署。

## 3. 生成运行配置

先在仓库外准备一个权限为 0700 的新目录。下例使用当前运维账号的私有目录。保存目录位置，重新登录时需恢复相同的环境变量。

```bash
umask 077
export TOXICITY_HOME="$HOME/.config/flagsafe-toxicity"
export TOXICITY_RUNTIME="$TOXICITY_HOME/runtime-v1.1.3"
export TOXICITY_UID="$(id -u)" TOXICITY_GID="$(id -g)"
export JRUN_BASE_URL=http://172.17.0.1:8090
mkdir -p "$TOXICITY_HOME"
chmod 700 "$TOXICITY_HOME"
cp -n config/runtime.env.example "$TOXICITY_HOME/release.env"
chmod 600 "$TOXICITY_HOME/release.env"
vi "$TOXICITY_HOME/release.env"
```

按[字段说明](frontend/jrun/README.md)完整填写。执行下面命令会在新目录生成 visitor 文件、前端环境、三份模型 YAML 和路由表。目标已存在时程序停止，不覆盖已有文件。配置修改时指定新的版本目录。

```bash
python3 -B lifecycle/provision.py --env-file "$TOXICITY_HOME/release.env" --out "$TOXICITY_RUNTIME"
install -d -m 700 lifecycle/state
docker compose config --quiet
```

使用 `--quiet` 防止 Compose 打印解析后的环境变量。配置、状态、原始 jrun 调试日志和私钥均不得提交仓库。可选的九鼎调度试算见 [jrun 手册](frontend/jrun/README.md)。

## 4. 启动与验收

使用已发布的前端镜像和仓库构建的控制器。若需要从源码构建前端，按[前端手册](frontend/README.md)选择 Compose 覆盖文件。启动前确认容器名和 8083 没有被原站使用。

```bash
docker compose pull frontend
docker compose build lifecycle
docker compose up -d --no-build --wait
docker compose ps
curl -fsS --max-time 10 http://127.0.0.1:8083/toxicity/api/models | python3 -m json.tool
bash lifecycle/manage.sh timeout 1800
bash lifecycle/manage.sh enable
bash lifecycle/manage.sh status
```

三项应显示 `auto_stop_enabled=true` 和 `idle_limit_seconds=1800`。没有请求时可以是 `idle` 或 `off`。若启用失败，先查共享网络、状态目录属主和 Nginx 路由。容器健康只证明控制器和 Nginx 就绪。

以下业务验收会申请 GPU，应在可使用算力时进行。

1. 在网页分别选择 GPT-2、Llama、Mistral，各运行一次。一次只点击一次「运行模型」。记录三次请求的推理结果和对应的 Job ID。
2. 查看下列接口。每个已运行模型应有独立 Job ID，健康接口的 `model_key` 应与本次请求一致，CUDA 可用且后端版本符合预期。不同 Job 内都显示 `cuda:0` 很常见，物理分配以九鼎为准。
3. 切回最先运行的模型，确认仍在空闲期限内时复用原 Job。打开追踪定位和毒性修复，核对原文、分数和修复结果。停止请求后核对各自的自动回收，再次点击应启动新的 Job。

```bash
bash lifecycle/manage.sh status --refresh
for model in gpt2-small llama2-7b-chat mistral-7b-base; do
  curl -fsS --max-time 15 "http://127.0.0.1:8083/toxicity/api/health?model_key=$model" | python3 -m json.tool
  curl -fsS --max-time 15 "http://127.0.0.1:8083/toxicity/api/ready?model_key=$model" | python3 -m json.tool
done
```

## 5. 值班与恢复

在创建该控制器的目录执行管理脚本，确保 `lifecycle/state` 对应容器的 `/state` 挂载。旧发布包和新检出的仓库可能位于不同目录。

| 操作或现象 | 处理 |
| --- | --- |
| 查询单个模型 | `bash lifecycle/manage.sh status llama2-7b-chat`，按需加 `--refresh` |
| 查看控制器日志 | `docker logs --since 15m --tail 100 toxicity-lifecycle`。只分享脱敏的任务名、状态和错误 |
| 暂停、恢复空闲回收 | `bash lifecycle/manage.sh disable` 保留运行中任务，`bash lifecycle/manage.sh enable` 重新计时 |
| 持续 Scheduling | 到九鼎按 Job ID 检查排队和额度。auto 在提交时选候选，等待中的作业不会自动换卡。避免重复提交 |
| 任务被取消 | 核实 UUID 已终止，旧请求返回错误后再次点击。若仍有未跟踪的在线后端，先核对对应通道的 provider 归属 |
| `submit_outcome_uncertain` 或 `shutdown_inhibited` | 核对九鼎任务、最近一次提交和在途请求，保留状态文件。避免通过删状态或反复重启强制重提 |
| `api/health` 返回 503 | 先看是否尚未启动。若已 Running，检查 Job 日志和对应 FRP 通道。仅有本地端口监听不能确认 provider 已注册 |
| `api/ready` 返回 503 | 按 `missing` 核对九鼎挂载和权重文件，特别注意目录实际拼写为 `toxity` |
| 更新或回退 | 先在网关暂停新分析，确认无在途请求和未决提交，并核对旧 Job 已完成回收。保留旧配置、状态、镜像摘要和原启动方式，按[发布手册](PUBLISH.md)切换 |

## 6. 交付验证范围

2026-12-29 在 Linux amd64 独立构建了网页、控制器和推理镜像。控制器与配置测试通过 71 项，包含 jrun 0.3.0 解析和模拟调度。后端镜像通过 27 项 CPU 回归测试。两组前端测试覆盖固定前缀、三种表单、异步请求及轮询恢复。

隔离测试用模拟凭据和本地 FRPS 验证了网页入口、模型列表、三个 visitor 端口，以及三个模型各自的后端启动、健康接口与 provider 注册。此次未占用九鼎 GPU。实际集群配额、模型挂载和推理需在目标环境按第 4 节复验。

历史参考包括[单 Job 记录](SINGLE_JOB.md)、[从单 Job 到三 Job 的迁移](THREE_JOBS.md)和[显存缓存升级](BACKEND_CACHE.md)。历史包包含旧的页面、镜像名和专用切换脚本，日常操作使用本文。
