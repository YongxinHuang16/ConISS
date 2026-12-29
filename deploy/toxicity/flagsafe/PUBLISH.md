# Toxicity 构建、发布与回退

[现场接管和首次安装](README.md) · [前端](frontend/) · [后端](backend/) · [jrun](frontend/jrun/)

## 1. 已交付镜像

下表记录 2026-12-29 从团队 Harbor 回读并验证的 linux/amd64 镜像。九鼎登记状态和实际拉取路径以平台镜像详情为准。Harbor 的清单摘要和本地 Docker Image ID 是两项不同的标识。

| 名称 | 团队 Harbor 来源 | 清单摘要 |
| --- | --- | --- |
| 前端 | `harbor.baai.ac.cn/llm-safety-center/toxicity-frontend:v1.1.4` | `sha256:7863419f277743b1c66966e519c57714da0ce0ce0448365c3dc1bd608a555de4` |
| 后端 | `harbor.baai.ac.cn/llm-safety-center/toxicity-backend:v1.1.3` | `sha256:6dd774452654ee38445fcec02275d4fb44eb51691d4e28f3bdb157c3a5f1beaa` |

本分支提供从上游基础镜像重建的方案。上表镜像在交接前通过旧应用镜像逐层更新得到，现场也可能沿用旧镜像加启动文件或静态文件覆盖。重建时网关参数由运维设置，启动脚本、镜像分层和摘要可能有差异。新构建用独立标签，保留已发布的两个版本。

## 2. 从源码重建

工作目录为 `deploy/toxicity/flagsafe`。在有 Docker BuildKit、Python 3.11、PyYAML、Node.js 18+、Bash 和 curl 的 Linux amd64 构建机执行。无需模型权重或 GPU。金山云只需要前端和控制器，构建九鼎后端时才需要下载 CUDA 相关依赖。

```bash
bash scripts/prepare-frpc.sh
python3 -B scripts/prepare-wheels.py
python3 -B scripts/prepare-wheels.py --check
docker build --platform linux/amd64 -t toxicity-frontend:v1.1.4-handoff frontend
docker build --platform linux/amd64 -t toxicity-lifecycle:v1.1.3-handoff lifecycle
docker build --platform linux/amd64 -t toxicity-backend:v1.1.3-handoff backend
bash scripts/test.sh toxicity-backend:v1.1.3-handoff
```

- `prepare-frpc.sh` 从 frp v0.65.0 官方发布下载 Linux amd64 压缩包，校验压缩包和客户端摘要后复制到两个构建目录。也可将本地压缩包绝对路径传入脚本。Git 忽略二进制文件。
- `backend/requirements.txt` 列出直接依赖，`requirements.lock` 记录交付镜像相对指定 PyTorch 基础镜像增加或升级的 20 个包。预下载以锁文件校验每个 wheel。可把校验过的 wheel 放入构建机的 `backend/wheels/`。若目录内有 wheel，Docker 构建只使用该目录安装 Python 依赖。基础镜像及 Ubuntu 软件包仍需可访问的镜像源。
- `scripts/test.sh` 先检查 shell、网页和控制器。指定本地镜像时追加隔离的后端 CPU 测试。要覆盖 jrun 0.3.0 的全部测试，可在构建机虚拟环境里安装对应版本，或将已检出的 [jrun v0.3.0](https://github.com/AISafetyHub/jrun/tree/v0.3.0) 源码根目录加入 `PYTHONPATH`。未安装时 unittest 会标记相应测试为跳过。
- 服务器已部署的三个 Job 共用后端镜像。现场密钥文件、SSH 私钥、`frpc-visitor.toml`、原始 Job YAML、模型权重、控制器状态和日志都不进入镜像或 Git。

## 3. 发布新版本

1. 先修改对应服务的版本字段、静态资源版本参数和 Docker 标签。若后端版本升级，需同步更新 [fleet.py](lifecycle/fleet.py) 的镜像允许范围及 `commands()` 中自带源码版本的判断，更新 [jrun 样例](frontend/jrun/) 和测试，再重建控制器。检查工作树只含预期交付文件。
2. 为每个组件选择新的 SemVer 标签。确认预发布验证通过、目标标签尚不存在且当前 Docker 身份有团队项目写权限。不要覆盖第 1 节的交付标签。
3. 下列 Bash 命令用于发布刚构建的两个镜像。按提示输入本次批准的全新版本号，并确保与构建标签元数据一致。单独更新组件时只调用相应一行。

```bash
docker login harbor.baai.ac.cn
publish_toxicity_image() {
  local source="$1" component="$2" version destination remote
  read -r -p "$component 新版本（含 v） " version || return 1
  [[ "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || return 1
  [[ $(docker image inspect "$source" --format '{{index .Config.Labels "org.opencontainers.image.version"}}') == "$version" ]] || return 1
  destination="harbor.baai.ac.cn/llm-safety-center/$component:$version"
  if remote=$(docker buildx imagetools inspect "$destination" 2>&1); then
    echo '远端标签已存在，未推送'
    return 1
  fi
  case "$remote" in *": not found"*|*"manifest unknown"*) ;; *) echo '无法确认标签状态，未推送'; return 1 ;; esac
  docker tag "$source" "$destination" &&
  docker push "$destination" &&
  docker buildx imagetools inspect "$destination" &&
  docker pull --platform linux/amd64 "$destination" &&
  test "$(docker image inspect "$source" --format '{{.Id}}')" = "$(docker image inspect "$destination" --format '{{.Id}}')"
}
publish_toxicity_image toxicity-frontend:v1.1.4-handoff toxicity-frontend
publish_toxicity_image toxicity-backend:v1.1.3-handoff toxicity-backend
```

4. 在[九鼎平台](https://platform-multi.baai.ac.cn/)选择项目集 `baai-safety`、项目 `baai-safety_research`。进入「AI 资产管理 → 镜像管理」，先查同名版本。缺少时选择「添加镜像 → 基于现有镜像」，来源填写完整的 Harbor 地址。前端名称 `toxicity-frontend`，芯片 CPU。后端名称 `toxicity-backend`，芯片 GPU，框架 PyTorch。每个组件登记一次。
5. 两个版本构建成功后，从详情复制各自的完整拉取地址，记录 Git 提交、源镜像标签、摘要和九鼎地址。将后端地址写入仓库外配置中的 `JIUDING_BACKEND_IMAGE`。导入不会改变已提交的 Job。金山云 Compose 默认使用团队 Harbor 的前端摘要，新发布可通过 `TOXICITY_FRONTEND_IMAGE` 指向新摘要。

## 4. 维护窗口与回退

- 保存当前 Git 提交、原始启动目录、镜像摘要、运行目录、状态目录和自动关停策略。对既有金山云发布包使用其自带的[切换与回退步骤](BACKEND_CACHE.md)，保留原有容器和旧目录。新部署的 Compose 项目按以下流程维护。
- 在网关暂停新分析。用 `bash lifecycle/manage.sh status --refresh` 核对各模型 `active_requests=0`，无未决提交或等待停止。按 UUID 到九鼎确认旧作业已回收和通道已释放，避免两个控制器同时管理相同名称的任务。停掉控制器不会自动回收九鼎 Job。
- 在新目录生成并核对配置。继续使用此前的 Compose 项目名、状态目录和对应的 Compose 文件组合。已排空后可用 `docker compose up -d --no-build --force-recreate --wait` 重建两个服务。若前端网络命名空间发生变化，控制器需一并重建。
- 按[验收章节](README.md#4-启动与验收)验证。若失败，暂停新分析并核对新 Job 已回收，恢复之前的 Git 版本、原始配置和镜像摘要，然后使用原方式重建并复核，最后恢复网关。不要通过清空状态、跨模型复用 Job ID 或反复提交来恢复服务。

## 5. GitHub 维护

目标仓库是 [YongxinHuang16/ConISS](https://github.com/YongxinHuang16/ConISS/tree/flagsafe-deploy)，部署分支是 `flagsafe-deploy`。在 Git 根目录查看差异。只提交源文件、模板、测试和手册。先核对远端最新提交，出现分叉时保留双方修改并人工合并。

```bash
git branch --show-current
git fetch origin flagsafe-deploy
git status --short
git diff --check
git diff --stat FETCH_HEAD -- README.md deploy/toxicity/flagsafe
git diff --cached --name-only
```

审核并提交后使用 `git push origin HEAD:refs/heads/flagsafe-deploy`，再用 `git ls-remote origin refs/heads/flagsafe-deploy` 核对远端提交。发布分支与切换运行中服务分开执行。
