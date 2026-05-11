#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""书本知识库一次性构建脚本。

用法:
    cd search
    python scripts/build_kb.py [--kb all|kb_raw|kb_explained] [--skip-existing]
"""
import argparse
import os
import sys

# 将 search/ 加入 Python 路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
# 书本根目录是 search/ 的父目录
book_root = os.path.dirname(project_root)

from loguru import logger

logger.remove()
logger.add(sys.stderr, format="{time:HH:mm:ss} | {level} | {message}", level="INFO")


def main():
    parser = argparse.ArgumentParser(description="构建商业地产书本知识库索引")
    parser.add_argument("--kb", choices=["all", "kb_raw", "kb_explained"], default="all",
                        help="指定要构建的知识库（默认: all）")
    parser.add_argument("--skip-existing", action="store_true",
                        help="跳过同文件已写入的 chunk")
    args = parser.parse_args()

    from src.config import Config
    from src.knowledge.builder import KnowledgeBaseBuilder
    # 优先 KB_ROOT 环境变量；否则用 search/ 父目录（开发默认）
    effective_root = Config.KB_ROOT or book_root
    builder = KnowledgeBaseBuilder(project_root=effective_root)

    if args.kb == "all":
        stats = builder.build_all(skip_existing=args.skip_existing)
    else:
        builder.store.ensure_schema()
        if args.kb == "kb_raw":
            builder.build_kb_raw(skip_existing=args.skip_existing)
        elif args.kb == "kb_explained":
            builder.build_kb_explained(skip_existing=args.skip_existing)
        stats = builder.store.get_stats()

    logger.info(f"构建完成！各知识库 chunk 数量：{stats}")


if __name__ == "__main__":
    main()
