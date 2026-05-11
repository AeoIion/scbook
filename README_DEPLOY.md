# 部署说明：商业地产书本智能问答

## 概览

- **目标主机**：192.168.132.170
- **端口**：8770（避开人民银行项目的 8080）
- **数据库**：`192.168.132.170:5434`，独立表 `scbook_chunks`（不影响 `rmyh_chunks`）
- **LLM/Embedding/Rerank**：复用 `192.168.132.78:8000/8001/8002`
- **Docker 镜像**：`scbook`（已启动）

## 一、目录结构

部署后，建议在 170 服务器上的目录结构：

```
/data/scbook/
├── search/                ← 本目录（代码）
│   ├── src/
│   ├── frontend/
│   ├── scripts/
│   ├── eval/
│   ├── start.sh
│   ├── Dockerfile
│   ├── .env               ← 由 .env.example 拷贝并改
│   └── requirements.txt
└── book_assets/           ← 书本素材
    ├── chapters/          (ch1.md ~ ch7.md)
    ├── chapters_explained/(ch1.md ~ ch7.md)
    ├── 学习指南_商业地产决策理论与战略实践.md
    └── 00_总思维导图.md
```

## 二、上传步骤

1. 在本地把 `search/` 整个目录打包：

   ```bash
   tar czf scbook-app.tar.gz -C C:/Users/Administrator/Downloads/03code/shopping_centre_theory_and_practice search
   ```

2. 把书本素材打包：

   ```bash
   tar czf scbook-assets.tar.gz \
       -C C:/Users/Administrator/Downloads/03code/shopping_centre_theory_and_practice \
       chapters chapters_explained \
       学习指南_商业地产决策理论与战略实践.md \
       00_总思维导图.md
   ```

3. scp 上传到 170：

   ```bash
   scp scbook-app.tar.gz scbook-assets.tar.gz user@192.168.132.170:/data/
   ```

4. 在 170 上解压：

   ```bash
   ssh user@192.168.132.170
   sudo mkdir -p /data/scbook/book_assets
   sudo tar xzf /data/scbook-app.tar.gz -C /data/scbook/
   sudo tar xzf /data/scbook-assets.tar.gz -C /data/scbook/book_assets/
   ```

## 三、配置 `.env`

```bash
cd /data/scbook/search
cp .env.example .env
# 编辑 .env，至少确认：
#   PG_PASSWORD（与 audit_user 实际口令一致）
#   KB_ROOT=/data/scbook/book_assets
```

## 四、容器启动

容器（镜像 `scbook`）已经在跑。把 `/data/scbook/search` 和 `/data/scbook/book_assets` 挂载进去：

```bash
docker run -d \
    --name scbook-app \
    --restart unless-stopped \
    -v /data/scbook/search:/app \
    -v /data/scbook/book_assets:/data/scbook/book_assets:ro \
    --env-file /data/scbook/search/.env \
    -p 8770:8770 \
    scbook \
    bash /app/start.sh
```

如果容器已用其他 mount 启动，则进入容器执行：

```bash
docker exec -it <scbook_container_id> bash
cd /app && pip install -r requirements.txt
bash start.sh
```

## 五、构建知识库（首次部署或更新书本素材后执行）

```bash
docker exec -it scbook-app bash -c "cd /app && python scripts/build_kb.py --kb all"
```

预计产出 ~386 chunk（kb_raw 243 + kb_explained 143），LLM 服务正常的话约 30-60 秒完成。

校验：

```bash
docker exec -it scbook-app bash -c "psql -h 192.168.132.170 -p 5434 -U audit_user -d audit_db \
    -c \"SELECT kb_id, count(*) FROM scbook_chunks GROUP BY kb_id;\""
```

预期：

```
   kb_id    | count
------------+-------
 kb_raw     |  243
 kb_explained | 143
```

## 六、跑评测

```bash
docker exec -it scbook-app bash -c "cd /app && python eval/run_eval.py \
    --api http://localhost:8770 \
    --dataset eval/book_eval_v1.json"
```

结果会写入 `/app/eval/results/eval_<timestamp>.json`，含每条 case 的回答、LLM 评分和总分。

## 七、健康检查 / 停止

```bash
curl http://192.168.132.170:8770/health
docker logs -f scbook-app
docker stop scbook-app
```

## 八、与人民银行项目的隔离

- **PG**：只新增 `scbook_chunks` 表，不动 `rmyh_chunks`。环境变量 `PG_TABLE` 控制。
- **端口**：本系统 8770，人民银行 8080，互不冲突。
- **LLM/Embedding/Rerank**：共用 78 集群（无状态服务，无冲突）。
