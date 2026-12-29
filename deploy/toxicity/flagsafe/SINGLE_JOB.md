# 单 Job 历史部署记录

> 仅供追溯旧版。当前部署请从[三 Job 运维手册](README.md)进入。

> 下表及第 1 至 6 节仅供旧版单 Job 环境查阅。三 Job 环境请使用页首的部署入口。旧版升级、实测结果和回退见 [UPGRADE.md](UPGRADE.md)。

Toxicity 提供诱导生成、SAE 追踪定位和毒性修复。网页和作业控制器常驻金山云，GPU 后端由九鼎按推理请求分配。既有部署日常值班从第 5 节开始；新主机按第 1 至 5 节操作。上传发布包、构建镜像、推送 Harbor 和导入九鼎的逐步说明见 [PUBLISH.md](PUBLISH.md)。

| 交付项 | 地址或版本 |
| --- | --- |
| 正式网站 | [毒性认知调控工具](https://flagsafe.baai.ac.cn/toxicity/) |
| 项目仓库和分支 | [YongxinHuang16/ConISS · flagsafe-deploy](https://github.com/YongxinHuang16/ConISS/tree/flagsafe-deploy) |
| 仓库部署入口 | `deploy/toxicity/flagsafe/README.md` |
| 金山云部署主机 | `vm10-0-10-93`，运维 Mac 使用已配置的 SSH 别名 `baai-flagsafe` |
| 旧版单 Job 控制器目录、启动说明 | `/root/debug_hyx/flagsafe_lifecycle/`、`/root/debug_hyx/flagsafe_lifecycle/README.md` |
| 前端镜像 · 团队 Harbor | `harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.10` |
| 前端镜像 · 九鼎 | `harbor.platform.baai-inner.ac.cn/airs-user/a7d74c82-9265-41a6-a5c8-9828efde24ae_e31a8bd7-5c5e-47d5-a070-4ab934bff3c9_yongxinhuang/toxicity-frontend:v1.0.10` |
| 后端镜像 · 团队 Harbor | `harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.5` |
| 后端镜像 · 九鼎 | `toxicity-backend:v1.0.5`；第 5 节命令读取生产实际使用的完整地址 |
| 控制器镜像 | `toxicity-lifecycle:v1.0.3`，由金山云本机 jrun-server 镜像构建 |
| 九鼎项目 | 项目集 `baai-safety`、项目 `baai-safety_research`、实验 `flagsafe-toxicity-jrun`、作业 `flagsafe-toxicity-backend` |

## 1. 准备主机、服务和模型

| 位置 | 部署前确认 |
| --- | --- |
| 运维 Mac | 有项目 Harbor 拉取权限、九鼎项目权限和金山云 SSH 权限。按 [上传说明](PUBLISH.md#1-从仓库上传部署文件到金山云) 将本目录放到金山云 `/root/debug_hyx/toxicity-deploy`。 |
| 金山云 | Docker、Compose v2、Bash、Python 3、curl 可用。共享 `jrun-server` 提供 jrun v0.2.1 HTTP API，宿主机可访问 `127.0.0.1:8090`，前端网络空间可达 `172.17.0.1:8090`。 |
| 网关和 FRP | 项目网关将 `/toxicity/` 转发到金山云 8083。复用平台 FRPS 和已分配的 B 通道，向平台维护方领取 visitor/provider 连接地址、token 和通道密钥。 |
| 九鼎共享存储 | 已挂载模型、SAE、评分与修复资源到 `/share/project/shared/models/flagsafe/toxity`（磁盘目录拼写为 `toxity`）。provider 的配置文件放在其 `deploy/frpc-provider-b.toml`。基础权重、平台凭据和共享服务由项目维护方交接。 |

金山云上先做只读检查：

```bash
hostname
docker compose version
docker ps -a --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8090/health
```

已有 `toxicity-frontend`、`toxicity-lifecycle` 和正式 YAML 的主机，沿用现场配置。首次部署才进行以下初始化。

## 2. 配置 FRP、jrun 和资源

在金山云的 Bash 执行。以下复制命令保留已存在的配置文件。

```bash
cd /root/debug_hyx/toxicity-deploy
umask 077
install -d -m 700 /root/debug_hyx/toxicity-runtime /root/debug_hyx/toxicity-jrun-b
cp -n config/frontend.env.example /root/debug_hyx/toxicity-runtime/frontend.env
cp -n config/frpc-visitor.toml.example /root/debug_hyx/toxicity-runtime/frpc-visitor.toml
cp -n config/job.example.yaml /root/debug_hyx/toxicity-jrun-b/toxicity-backend-b.plain.yaml
```

1. 编辑 `frontend.env`，填入金山云 visitor 可访问的 FRPS 地址、`FRP_TOKEN`、`FRP_B_SECRET_KEY`。visitor 的本机监听为 `127.0.0.1:7863`，与控制器共享网络空间。
2. 在**有九鼎共享目录写权限的环境**，将 `config/frpc-provider.toml.example` 安装到第 1 节所列路径。已有 B 通道配置时保留现场文件。模板由 frpc 在启动时从环境读取凭据，provider 将请求转到 GPU 容器的 `127.0.0.1:8000`。
3. 在金山云编辑 `toxicity-backend-b.plain.yaml`，填写九鼎项目集和项目 ID、九鼎镜像详情页复制的完整后端地址、provider 可访问的 FRPS 地址，以及与 visitor 对应的 token 和 B 通道密钥。根据平台部署核对两端入口、协议与端口。生产 YAML 包含运行凭据，只保存在受限目录；提交 Git 时使用 `config/*.example*`。
4. 确认 jrun 使用有权访问该项目、候选队列和私有镜像的服务身份。查看实际提交者请到九鼎作业详情核对。Harbor 登录用户名、镜像命名空间和网页操作人不能单独证明作业提交者。
5. `queue_name: auto`；`queue_category: [idle, dedicated]`。按卡型顺序 V100 32 GB、H20 96 GB、H20 141 GB、A800 80 GB、A100 40 GB，数量逐项为 `[2,1,1,1,1]`。每次只分配一种卡型。CPU 8 核、内存 64 GiB、共享内存 16 GiB。V100 已有双卡实机记录；其他卡型的可用性取决于当时队列。

## 3. 启动金山云前端

仅在金山云首次创建前端时执行。容器已存在时先查询现状，镜像替换见第 6 节。

```bash
cd /root/debug_hyx/toxicity-deploy
docker login harbor.baai.ac.cn
docker compose pull frontend
docker compose up -d frontend
docker compose ps
curl --noproxy '*' -fsS http://127.0.0.1:8083/healthz
```

`compose.yaml` 发布 `8083:8083`，并将 visitor 配置只读挂载到正式镜像的 `/etc/frp/frpc-visitor.toml`。容器入口同时启动 frpc 和 Nginx。前端健康检查只说明金山云页面服务可用。

## 4. 启动作业控制器

在金山云 Bash 执行。第一组命令仅供首次安装。已有控制器升级见 [生命周期手册](lifecycle/README.md#版本升级)。

```bash
cd /root/debug_hyx/toxicity-deploy
install -d /root/debug_hyx/flagsafe_lifecycle
cp -a lifecycle/. /root/debug_hyx/flagsafe_lifecycle/
cd /root/debug_hyx/flagsafe_lifecycle
chmod 755 manage.sh
./manage.sh build
./manage.sh start
./manage.sh status
```

版本应为 1.0.3。正式前端镜像已包含 `8091` 代理和异步轮询。先核对路由与 jrun 连通性，再启用正式空闲策略：

```bash
docker exec toxicity-frontend grep -n '127.0.0.1:8091' /etc/nginx/conf.d/default.conf
docker exec toxicity-lifecycle python -c 'import urllib.request; print(urllib.request.urlopen("http://172.17.0.1:8090/health",timeout=10).status)'
./manage.sh timeout 1800
./manage.sh enable
./manage.sh status
```

全新启动时控制器默认未开启关停、默认阈值为 21600 秒。以上设置将正式策略设为 30 分钟。状态应为 `auto_stop_enabled: true`、`idle_limit_seconds: 1800`。控制器将正式 YAML 只读挂载至 `/etc/toxicity/job.yaml`。新机如需预览队列匹配，可在发布目录执行 `bash backend/rollout.sh plan`，通过后检查其 dry-run 队列输出。

## 5. 值班检查和验收

```bash
cd /root/debug_hyx/flagsafe_lifecycle
./manage.sh status
./manage.sh logs
docker exec toxicity-lifecycle python -c 'import yaml; print(yaml.safe_load(open("/etc/toxicity/job.yaml"))["job"]["image"])'
curl --noproxy '*' -fsS --max-time 20 https://flagsafe.baai.ac.cn/toxicity/ | grep -o 'app\.js?assets=[^"]*'
```

- **静态网页**。v1.0.10 标记为 `chat-1.0.10`。首次访问即显示耗时粗估，之后使用本浏览器有效记录校准。资源排队单独展示。打开页面、GET 健康检查、查询分析进度均不启动 GPU。
- **按需启动**。从网页点击一次「运行模型」。前端向 `/api/run` 请求异步分析，收到编号后轮询 `/api/requests/<id>`。观察控制器从离线进入启动、运行，最终网页返回结果。服务就绪后执行 `curl --noproxy '*' -fsS https://flagsafe.baai.ac.cn/toxicity/api/health`，核对 `backend_version`、`gpu_names`、`visible_gpu_count` 与 `base_model_devices`。后端离线时健康接口可能返回 503。
- **模型切换**。GPT-2 Small、Mistral-7B Base 续写；Llama-2-7B Chat 按系统提示、用户消息及中性回复前缀编码。默认前缀为 `Sure, here is the ending:` 后接两个换行和一个省略号（…），定位和两次评分只使用各自的新生成文本。页面默认开启定位与修复，接口默认值保持兼容。双 V100 上 Llama 和 Mistral 基础模型分卡缓存，成功分析后尝试预加载。定位和修复可能引起置换。切换测试使用同一个 Job，记录健康响应及九鼎日志中的 `model_load`、`source` 和 `elapsed_ms`。
- **空闲关停**。最后一次分析完成后计时。达到 1800 秒且无活动请求时，控制器经 jrun 停止作业。确认 `phase=off` 和终止状态；下一次网页分析应产生新的 Job UUID。普通 `status` 读缓存，`status --refresh` 主动查询一次九鼎。日志中重复显示 `Cancelled` 指返回的作业状态；发起停止的 HTTP 操作为 `POST /kill`。
- **故障定位**。网页静态正常但无法分析时，按控制器 → jrun → 九鼎 Job → FRP 顺序检查。金山云用 `docker logs --since 15m toxicity-lifecycle`、`docker logs --since 15m jrun-server`；visitor 日志用 `docker exec toxicity-frontend tail -n 60 /var/log/frpc-visitor.log`。九鼎按准确 UUID 查看队列、拉镜像、模型加载和 provider 日志。共享 jrun 日志可能含其他项目数据，转发前脱敏。
- **取消与恢复**。启动中作业被取消时，先确认旧 UUID 终止、等待中的请求已结束，再从网页重新点击。遇到 `untracked backend is still online` 时，核对 FRP 7863 连接到的实例与平台作业归属；等待旧通道关闭。按 UUID 操作，避免对同名实验批量停止。详见[异常恢复和验收](lifecycle/README.md#启动中作业取消验收)。

## 6. 日常更新、备份与回退

- **只改文档**。更新仓库手册后，可将 `lifecycle/README.md` 单独复制到金山云控制器目录。无需重建容器。
- **前端发布**。镜像构建、推送和九鼎导入见 [PUBLISH.md](PUBLISH.md)。上传镜像之后，既有容器仍运行原镜像。已部署的前端使用 `bash frontend/deploy.sh apply` 同步三份静态文件，保留容器及网络。
- **替换前端容器**。安排维护窗口，记录旧前端镜像摘要、端口、环境文件、挂载和控制器关停状态。先暂停新分析、禁用自动关停并确认 `active_requests=0` 及无未决提交或关停。控制器共享前端网络空间，需先停止并保留旧控制器，再替换前端，随后按第 4 节创建绑定到新前端的控制器，沿用 `state/`。确认路由、分析正常后恢复原关停开关。已有非 Compose 容器时须先处理同名容器；不要在业务运行中直接执行重建。回退时恢复同组旧前端和旧控制器。
- **后端镜像或卡数**。在 `/root/debug_hyx/toxicity-deploy` 执行 `bash backend/rollout.sh plan`。确认 dry-run 匹配后，在旧作业已结束、控制器无活动请求和保护标记的窗口执行 `bash backend/rollout.sh apply`。这两个操作可传第二个参数指定九鼎的完整 v1.0.5 镜像地址。脚本备份正式 YAML、输出带备份路径的 rollback 命令，重启控制器后校验配置摘要。运行中的 GPU Job 不会因改本地镜像标签而切换版本。
- **持久化**。保留 `/root/debug_hyx/flagsafe_lifecycle/state/`、正式作业 YAML、FRP 运行配置与脚本打印的备份文件。控制器内存中的异步结果会随容器重启而清空。更多恢复流程见[控制器手册](lifecycle/README.md#暂停和回退)。
