# Toxicity 的三份 jrun 配置

本目录属于金山云前端侧。浏览器只提交 `model_key`。控制器读取挂载在 `/etc/toxicity/jobs` 的三份 YAML 和 `plan.json`。Nginx 只发布 `frontend/site`。

| 模型 | 脱敏示例 | 九鼎 Job | STCP 通道 | visitor |
| --- | --- | --- | --- | --- |
| GPT-2 Small | [gpt2-small](gpt2-small.example.yaml) | flagsafe-toxicity-gpt2 | safelens-backend-b | 7863 |
| Llama-2-7B Chat | [llama2-7b-chat](llama2-7b-chat.example.yaml) | flagsafe-toxicity-llama2 | flagsafe-toxicity-llama2 | 7864 |
| Mistral-7B Base | [mistral-7b-base](mistral-7b-base.example.yaml) | flagsafe-toxicity-mistral | flagsafe-toxicity-mistral | 7865 |

## 配置来源

- [plan.yaml](plan.yaml) 定义路由、队列类别、卡型和卡数。jrun 0.3.0 按下标配对。顺序为专有 A100 40GB、闲时 A800 80GB、闲时 A100 40GB、闲时 V100 32GB。每个 Job 选一项、申请一张卡。闲时资源可能被回收。
- [job.template.yaml](job.template.yaml) 定义实验、离线模型路径、CPU 和内存。生成时会把基础名称替换为对应模型的独立作业名，写入 `queue_name: auto` 和三个等长数组。专有队列可排队，提交后实际状态和卡型按九鼎记录确认。
- [provision.py](../../lifecycle/provision.py) 与 [fleet.py](../../lifecycle/fleet.py) 读取运行参数和 [visitor 配置](../../config/frpc-visitor.toml.example)，按通道名与端口配对。一个 Job 只接收自己的通道密钥。provider 连接端口 80，使用 WebSocket 和 TLS，转发到 Job 内 127.0.0.1:8000。visitor 连接端口 3000。
- `*.example.yaml` 是生成的脱敏样例，不能直接提交。修改模板或路由后，从部署根目录运行 `python3 -B lifecycle/provision.py --examples` 更新样例，再运行 `bash scripts/test.sh`。如需更改通道、端口或允许的镜像版本，需同步维护 `fleet.py` 校验、visitor、控制器镜像和回归测试。

## 运行参数

从 [runtime.env.example](../../config/runtime.env.example) 复制到仓库外。文件权限设为 0600。采用逐行 `KEY=value`，无需引号，也无需执行 source。

| 参数 | 取值来源 |
| --- | --- |
| JIUDING_BACKEND_IMAGE | 九鼎镜像详情的 PRIVATE 完整地址。新安装推荐 `harbor.platform.baai-inner.ac.cn/airs-user/项目命名空间/toxicity-backend:v1.1.3`，把整行地址替换成平台实际值 |
| FRP_VISITOR_ADDR | 金山云容器可达的 FRPS 地址，仅主机名或 IPv4 |
| FRP_PROVIDER_ADDR | 九鼎 Job 可达的网关主机名，可能与 visitor 端不同 |
| FRP_SERVER_IP | 仅在 provider 端缺失 DNS 且平台确认了对应地址时填写，其他情况留空 |
| FRP_TOKEN | 项目 FRPS 的运行令牌 |
| FRP_B_SECRET_KEY | 上表 GPT-2 通道密钥 |
| FRP_LLAMA2_SECRET_KEY | 上表 Llama 通道密钥 |
| FRP_MISTRAL_SECRET_KEY | 上表 Mistral 通道密钥 |

## 生成和试算

在金山云执行[部署手册](../../README.md)第 3 节。输出目录含 `frontend.env`、`frpc-visitor.toml` 和 `jobs/`。启动时只向控制器挂载 `jobs/`。核对文件名即可，不要将凭据复制到终端记录。

可选试算在同一台金山云主机执行。工具核对本机 8090 的 OpenAPI 声明，每个模型只调用一次 `/submit?dry_run=true`，发送前将所有作业环境变量的值改为 `DRY_RUN_ONLY`，只输出调度摘要。不预留卡，也不验证真实密钥、挂载或推理。

```bash
python3 -B lifecycle/provision.py --env-file "$TOXICITY_HOME/release.env" --dry-run
```

`v1.1.3` 镜像自带当前应用。若保留旧的 `v1.0.4` 或 `v1.1.0`，控制器会生成两个带摘要校验的文件安装命令，需要先按[后端说明](../../backend/README.md)准备对应共享目录。平台使用的 `$$` 转义需保留，由 jrun 还原为 Job 内的 shell 变量。
