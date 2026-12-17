# Toxicity 上传与发布

当前交付版本为前端 v1.0.9、后端 v1.0.4、控制器 v1.0.3。镜像用户直接按[部署手册](README.md)拉取。源代码上传 GitHub、部署文件上传金山云、镜像推送 Harbor、镜像导入九鼎是四个独立操作。

## 1. 从仓库上传部署文件到金山云

在 **Mac 本地终端**执行。首次获取分支：

```bash
git clone --branch flagsafe-deploy --single-branch https://github.com/YongxinHuang16/ConISS.git
cd ConISS
git status --short --branch
git rev-parse HEAD
ssh baai-flagsafe hostname
```

已有检出时，先确认工作区干净，再在仓库根目录执行 `git switch flagsafe-deploy` 和 `git pull --ff-only origin flagsafe-deploy`。SSH 应返回 `vm10-0-10-93`。缺少别名时，请向主机维护方获取该账号的堡垒机连接配置。

在 **Mac 的 ConISS 仓库根目录**执行。只打包指定提交中已纳入 Git 的部署文件，每次上传保留独立版本目录：

```bash
revision=$(git rev-parse --short=12 HEAD)
archive="toxicity-deploy-$revision.tar.gz"
git archive --format=tar.gz -o "/tmp/$archive" HEAD:deploy/toxicity/flagsafe
shasum -a 256 "/tmp/$archive"
ssh baai-flagsafe 'mkdir -p /root/debug_hyx/releases'
scp -O "/tmp/$archive" "baai-flagsafe:/root/debug_hyx/releases/$archive"
ssh baai-flagsafe "cd /root/debug_hyx/releases && sha256sum '$archive'"
```

两端摘要一致后，在同一个 Mac 终端执行：

```bash
ssh baai-flagsafe "cd /root/debug_hyx/releases && mkdir -p 'toxicity-$revision' && tar -xzf '$archive' -C 'toxicity-$revision' && test -s 'toxicity-$revision/lifecycle/manage.sh'"
```

**首次安装**可在同一终端建立稳定入口：

```bash
ssh baai-flagsafe "ln -sT '/root/debug_hyx/releases/toxicity-$revision' /root/debug_hyx/toxicity-deploy"
```

如果入口已存在，使用新版本目录进行审核或按维护窗口切换现有链接。不要用归档覆盖运行配置或 `state/`。随后按[部署手册](README.md)执行第 2 至 5 节。

## 2. 构建或复用镜像

在已登录项目 Harbor、可运行 Docker 的构建机上，从仓库 `deploy/toxicity/flagsafe` 目录执行。仓库中的前端 HTML、JS、CSS 和 Nginx 配置取自正式 v1.0.9 发布镜像。基础镜像提供 frpc、Nginx 与进程入口。

```bash
docker login harbor.baai.ac.cn
docker pull harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.5
docker build -t toxicity-frontend:v1.0.9 frontend
docker image inspect toxicity-frontend:v1.0.9 --format '{{.Id}}'
```

生产部署优先复用现有 Harbor 后端。若要**从源码重建后端**，需要已有 `toxicity-backend:v1.0.2` 作为业务基础镜像，其中包含 Python 依赖、`/app/start_backend.sh` 和业务模块。已有基础镜像时可跳过拉取与重标记，直接从 prefill 步骤构建：

```bash
docker pull harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.2
docker tag harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.2 toxicity-backend:v1.0.2
docker build -t toxicity-backend:prefill-rc1 backend/prefill
docker build -t toxicity-backend:v1.0.4 backend
docker image inspect toxicity-backend:v1.0.4 --format '{{.Id}}'
```

两个 Dockerfile 均校验前一层关键源文件的 SHA-256。校验失败时核对基础镜像版本。模型权重由九鼎共享挂载提供。

## 3. 推送团队 Harbor

对于当前已发布的版本，可直接执行本节末尾的清单查询。新发布使用新的版本标签，先核对本地镜像，再 tag、push。以下是本次版本使用的命令；不要用不同内容覆盖已交付的同名标签。

```bash
docker login harbor.baai.ac.cn
docker tag toxicity-frontend:v1.0.9 harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.9
docker push harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.9
docker tag toxicity-backend:v1.0.4 harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.4
docker push harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.4
```

分别记录 push 输出的 `digest: sha256:…`。从有项目读取权限的机器确认两个完整标签：

```bash
docker manifest inspect harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.9 >/dev/null && echo '前端镜像可读'
docker manifest inspect harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.4 >/dev/null && echo '后端镜像可读'
```

本次交付核对的 Harbor 前端清单摘要为 `sha256:f414d496a85ca73424d81b693948b0d4104f83d12601b7912dd91a344950b2d6`。源码重建可能生成不同的镜像清单摘要，需对实际发布物分别记录。

## 4. 在九鼎导入并登记

1. 登录[九鼎平台](https://platform-multi.baai.ac.cn/)，选择项目集 `baai-safety` 和项目 `baai-safety_research`。
2. 打开「AI 资产管理 → 镜像管理」。先查找目标名称和版本。已有成功记录时直接打开详情复制地址。新版本选择「添加镜像 → 基于现有镜像」。
3. 分别填入下表，镜像地址填完整的 Harbor 拉取地址。前端和后端单独提交。

| 名称 | 版本 | 类型 | 来源镜像 |
| --- | --- | --- | --- |
| `toxicity-frontend` | `v1.0.9` | CPU | `harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.0.9` |
| `toxicity-backend` | `v1.0.4` | GPU | `harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.0.4` |

4. 等平台显示构建成功，打开各镜像详情，复制 `harbor.platform.baai-inner.ac.cn/airs-user/…` 的完整地址，连同来源标签和摘要记入版本交付表。若平台无法读取来源，先核对项目、镜像标签和团队仓库读取权限。
5. 前端按主机实际拉取的仓库部署；后端 jrun YAML 的 `job.image` 使用九鼎给出的后端完整地址。审核实际运行版本时，检查公网首页静态标记和 GPU 健康接口。导入完成不会替换已经运行的容器或 Job。

## 5. 把后续部署修改上传到 GitHub

在有该仓库写权限的工作站执行，先进入 ConISS 根目录，确认分支和远端。HTTPS 登录使用该机器的 Git 凭据管理器，或已登录的 GitHub CLI。

```bash
git switch flagsafe-deploy
git pull --ff-only origin flagsafe-deploy
git remote get-url origin
git status --short
```

修改 `deploy/toxicity/flagsafe/` 下对应源码、示例和文档后：

```bash
git add deploy/toxicity/flagsafe
git diff --cached --stat
git diff --cached --check
git diff --cached
git commit -m "Update FlagSafe Toxicity deployment"
git push origin HEAD:refs/heads/flagsafe-deploy
git rev-parse HEAD
git ls-remote origin refs/heads/flagsafe-deploy
```

最后两条命令的提交哈希应一致。若远端有别人新提交，先拉取并整合，再重跑检查后正常推送。若启用分支保护，按仓库规则发起以 `flagsafe-deploy` 为目标的合并请求。运行时的密钥、原始正式 YAML、状态、原始日志和模型文件不属于交付源码。
