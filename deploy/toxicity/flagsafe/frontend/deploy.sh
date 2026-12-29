#!/usr/bin/env bash
# Update static assets without changing the live FRP network namespace.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=/usr/share/nginx/html
exec 9>/root/debug_hyx/toxicity-assets.lock
flock -n 9
case "${1:-}" in
  apply)
    src="$here/site"
    grep -Fq 'assets=chat-1.1.4' "$src/index.html"
    grep -Fq 'const ASSISTANT_PREFIX =' "$src/app.js" ;;
  rollback)
    src=${2:?需要部署时打印的备份路径}
    [[ "$src" == /root/debug_hyx/toxicity-assets-backup.???????? ]] ;;
  *) echo "用法 bash deploy.sh apply 或 rollback 备份路径"; exit 2 ;;
esac
files=(styles.css app.js index.html)
for file in "${files[@]}"; do test -s "$src/$file"; done
backup=$(mktemp -d /root/debug_hyx/toxicity-assets-backup.XXXXXXXX)
for file in "${files[@]}"; do
  docker cp "toxicity-frontend:$root/$file" "$backup/$file"
done
printf '前端回退命令 bash %q rollback %q\n' "$here/deploy.sh" "$backup"
install_files() {
  local file
  for file in "${files[@]}"; do
    docker exec -i -u 0 toxicity-frontend sh -ec '
      tmp=$(mktemp "$1/.asset.XXXXXXXX")
      cat > "$tmp"
      chmod 644 "$tmp"
      mv -f "$tmp" "$1/$2"
    ' sh "$root" "$file" < "$1/$file" || return 1
    docker exec toxicity-frontend cat "$root/$file" | cmp - "$1/$file" || return 1
  done
}
if ! install_files "$src"; then
  echo "写入未完成，正在恢复备份" >&2
  install_files "$backup"
  exit 1
fi
echo "容器静态资源与所选版本一致。重建容器时请使用对应版本的镜像。"
