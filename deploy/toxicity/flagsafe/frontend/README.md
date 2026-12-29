# Toxicity 前端 v1.1.4

[部署入口](../README.md) · [Compose](../compose.yaml) · [jrun 配置](jrun/) · [Dockerfile](Dockerfile)

金山云的 `toxicity-frontend` 容器运行 Nginx 和 FRP visitor。同一台主机上的 `toxicity-lifecycle` 负责读 jrun 文件和申请任务。网页只用相对路径调用 API。浏览器不会收到服务器上的 YAML 或通道配置。

| 文件 | 维护内容 |
| --- | --- |
| [site/index.html](site/index.html) | 页面表单、分析流程和结果区域 |
| [site/app.js](site/app.js) | 三个模型的示例、Llama 对话展示、请求轮询、预计耗时和状态显示 |
| [site/styles.css](site/styles.css) | 页面样式和响应式布局 |
| [nginx.conf](nginx.conf) | 8083 接入，支持保留和移除 `/toxicity/` 前缀的网关。API 转发给 8091 |
| [start_frontend.sh](start_frontend.sh) | 启动和监控 Nginx 与 FRP 客户端，任一个异常退出时停止容器 |
| [jrun/](jrun/) | 三个模型的调度模板和示例，只有金山云控制器使用 |

## 从源码构建

以下命令在仓库 `deploy/toxicity/flagsafe` 下运行。先按[主手册](../README.md)准备运行目录、访问权限和控制器状态目录。构建阶段只需访问基础镜像和 FRP 安装包。

```bash
bash scripts/prepare-frpc.sh
node frontend/test_fleet.js
docker build --platform linux/amd64 -t toxicity-frontend:v1.1.4-handoff frontend
```

离线已有 FRP 安装包时，把其绝对路径作为脚本的唯一参数。使用本地前端镜像的新部署需要同时指定两个 Compose 文件。后续维护同样保留这两个参数。

```bash
docker compose -f compose.yaml -f compose.build.yaml config --quiet
docker compose -f compose.yaml -f compose.build.yaml build
docker compose -f compose.yaml -f compose.build.yaml up -d --no-build --wait
bash lifecycle/manage.sh timeout 1800
bash lifecycle/manage.sh enable
bash lifecycle/manage.sh status
```

以上流程用于新安装。现网升级先按[回退和切换说明](../PUBLISH.md)排空在途请求。重建前端后控制器也需随前端重建，以便加入新的网络命名空间。

## 核对页面

```bash
curl -fsS https://flagsafe.baai.ac.cn/toxicity/ | grep -F 'assets=chat-1.1.4'
curl -fsS https://flagsafe.baai.ac.cn/toxicity/api/models | python3 -m json.tool
for file in index.html app.js styles.css; do
  docker exec toxicity-frontend cat "/usr/share/nginx/html/$file" | cmp "frontend/site/$file" -
done
```

页面切换到 Llama 时显示 system、user 和固定的 assistant 前缀，编辑区只允许修改 user 内容。GPT-2 和 Mistral 使用原文续写。核对三种表单无需点击「运行模型」。

历史版本的 [deploy.sh](deploy.sh) 仅用于既有金山云容器的静态文件替换。替换前会备份并打印回退命令。以旧镜像重建容器会丢失手动复制的文件。常规发布应使用包含页面文件的镜像。
