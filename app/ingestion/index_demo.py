import argparse
import json
from pathlib import Path

from app.core.config import (
    DEMO_DOCUMENT_ID,
    EMBEDDING_MODEL,
    SPLIT_STRATEGY_VERSION,
)
from app.ingestion.file_fingerprint import (
    read_file_with_fingerprint,
)
from app.ingestion.splitters.paragraph import (
    split_into_paragraphs,
)
from app.integrations.embedding import embed_text
from app.repositories.vector_repository import (
    VectorIndexNotReadyError,
    VersionPublishConflictError,
    activate_demo_version,
    begin_demo_import,
    cleanup_failed_demo_version,
    delete_demo_version,
    get_demo_import_task,
    mark_demo_import_failed,
    prepare_demo_version,
    rollback_demo_version,
)
from app.services.document_service import build_document_chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--version", required=True)
    prepare.add_argument("--file", required=True, type=Path)

    activate = commands.add_parser("activate")
    activate.add_argument("--version", required=True)

    publish_expectation = activate.add_mutually_exclusive_group(
        required=True,
    )

    publish_expectation.add_argument(
        "--expected-active",
        help="发布前预期正在生效的版本",
    )

    publish_expectation.add_argument(
        "--expect-no-active",
        action="store_true",
        help="明确表示预期当前没有生效版本",
    )

    status = commands.add_parser("status")
    status.add_argument("--version", required=True)

    rollback = commands.add_parser("rollback")
    rollback.add_argument("--version", required=True)
    rollback.add_argument(
        "--expected-active",
        required=True,
    )

    delete_version = commands.add_parser(
        "delete-version"
    )
    delete_version.add_argument(
        "--version",
        required=True,
    )
    delete_version.add_argument(
        "--keep-version",
        action="append",
        required=True,
        help="需要保留的版本，可重复提供",
    )

    cleanup_failed = commands.add_parser(
        "cleanup-failed"
    )
    cleanup_failed.add_argument(
        "--version",
        required=True,
    )
    cleanup_failed.add_argument(
        "--keep-version",
        action="append",
        required=True,
        help="需要保留的版本，可重复提供",
    )

    args = parser.parse_args()

    version = args.version.strip()
    if not version:
        parser.error("版本号不能为空")

    task_id: str | None = None
    run_token: str | None = None
    stage = "解析命令"

    try:
        if args.command == "status":
            stage = "查询任务状态"

            task = get_demo_import_task(
                DEMO_DOCUMENT_ID,
                EMBEDDING_MODEL,
                version,
            )

            if task is None:
                print(
                    f"{version} 没有导入任务记录，"
                    "可能是旧版数据或尚未创建任务"
                )
            else:
                print(
                    json.dumps(
                        task,
                        ensure_ascii=False,
                        indent=2,
                    )
                )

            return

        if args.command == "activate":
            stage = "发布版本"

            if args.expect_no_active:
                expected_active_version = None
            else:
                expected_active_version = (
                    args.expected_active.strip()
                )

                if not expected_active_version:
                    raise ValueError(
                        "预期生效版本号不能为空"
                    )

            changed = activate_demo_version(
                DEMO_DOCUMENT_ID,
                EMBEDDING_MODEL,
                version,
                expected_active_version=expected_active_version,
            )

            if changed:
                print(f"{version} 发布成功，已生效")
            else:
                print(
                    f"{version} 已经生效，"
                    "本次无需重复切换"
                )

            return

        if args.command == "rollback":
            stage = "回滚版本"

            expected_active_version = (
                args.expected_active.strip()
            )

            if not expected_active_version:
                raise ValueError(
                    "回滚前预期生效版本不能为空"
                )

            changed = rollback_demo_version(
                DEMO_DOCUMENT_ID,
                EMBEDDING_MODEL,
                target_version=version,
                expected_active_version=expected_active_version,
            )

            if changed:
                print(
                    f"已回滚到 {version}，"
                    "后续新读取使用该版本"
                )
            else:
                print(
                    f"{version} 已经生效，"
                    "本次无需重复回滚"
                )

            return

        if args.command in (
            "delete-version",
            "cleanup-failed",
        ):
            stage = "清理版本数据"

            keep_versions = {
                item.strip()
                for item in args.keep_version
            }

            if "" in keep_versions:
                raise ValueError(
                    "保留版本号不能为空"
                )

            if args.command == "delete-version":
                deleted_count = delete_demo_version(
                    DEMO_DOCUMENT_ID,
                    EMBEDDING_MODEL,
                    version,
                    keep_versions=keep_versions,
                )
            else:
                deleted_count = cleanup_failed_demo_version(
                    DEMO_DOCUMENT_ID,
                    EMBEDDING_MODEL,
                    version,
                    keep_versions=keep_versions,
                )

            print(
                f"{version} 清理完成，"
                f"删除 {deleted_count} 条向量；"
                "任务与执行记录继续保留"
            )
            return

        stage = "读取文件"

        raw, file_hash = read_file_with_fingerprint(
            args.file
        )

        stage = "领取导入任务"

        task_id, run_token = begin_demo_import(
            document_id=DEMO_DOCUMENT_ID,
            model=EMBEDDING_MODEL,
            version=version,
            file_hash=file_hash,
            split_strategy_version=SPLIT_STRATEGY_VERSION,
            max_attempts=3,
        )

        if run_token is None:
            print(
                f"{version} 已准备，复用任务 {task_id} "
                "的已有成功结果"
            )
            return

        print(
            f"开始执行导入任务 {task_id}",
            flush=True,
        )

        stage = "解码文本"
        content = raw.decode("utf-8")

        stage = "切分文档"

        chunks = build_document_chunks(
            paragraphs=split_into_paragraphs(content),
            document_id=DEMO_DOCUMENT_ID,
            version=version,
            filename=args.file.name,
            split_strategy_version=SPLIT_STRATEGY_VERSION,
        )

        stage = "生成向量"

        records = [
            (chunk, embed_text(chunk.content))
            for chunk in chunks
        ]

        stage = "提交索引"

        prepare_demo_version(
            DEMO_DOCUMENT_ID,
            EMBEDDING_MODEL,
            version,
            records,
            file_hash=file_hash,
            split_strategy_version=SPLIT_STRATEGY_VERSION,
            task_id=task_id,
            run_token=run_token,
        )

    except Exception as exc:
        failure = (
            f"{stage}失败，异常类型为 "
            f"{type(exc).__name__}"
        )

        if task_id is not None and run_token is not None:
            try:
                changed = mark_demo_import_failed(
                    task_id,
                    run_token,
                    failure,
                )
            except Exception as recording_error:
                parser.exit(
                    1,
                    f"{failure}；失败状态未能记录，"
                    f"记录异常类型为 "
                    f"{type(recording_error).__name__}\n",
                )

            if not changed:
                failure += (
                    "；任务状态未改写，"
                    "请查询任务当前状态"
                )

        if isinstance(exc, UnicodeDecodeError):
            message = "资料编码错误，请使用 UTF-8 保存"

        elif isinstance(exc, VersionPublishConflictError):
            message = (
                f"{exc}。请确认当前生效版本后，"
                "再决定是否重新发布"
            )

        elif isinstance(
                exc,
                (ValueError, VectorIndexNotReadyError),
        ):
            message = str(exc)

        else:
            message = failure

        parser.exit(1, f"{stage}：{message}\n")

    else:
        print(
            f"{version} 已准备，共 {len(records)} 个片段，"
            f"任务 {task_id} 已就绪"
        )


if __name__ == "__main__":
    main()