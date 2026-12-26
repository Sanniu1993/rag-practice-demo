import json
import math
import sqlite3
from contextlib import closing
from uuid import uuid4
from dataclasses import dataclass

from app.core.config import VECTOR_DB_PATH
from app.schemas.document import DocumentChunk
from app.core.failures import IndexInvalidError



class VectorIndexNotReadyError(RuntimeError):
    """当前模型没有可用的片段索引。"""

class VersionPublishConflictError(ValueError):
    """当前生效版本已变化，本次发布的前提不再成立。"""

class NoActiveVersionError(VectorIndexNotReadyError):
    """指定文档和模型尚未设置生效版本。"""

@dataclass
class DemoVectorSnapshot:
    """保存一次查询确定的文档、模型、版本及对应片段向量。"""

    document_id: str
    model: str
    version: str
    records: list[tuple[DocumentChunk, list[float]]]

def _ensure_version_tables(connection: sqlite3.Connection) -> None:
    """创建向量、活跃版本、文件指纹、导入任务及执行控制表。"""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_version_vectors (
            document_id TEXT NOT NULL,
            model TEXT NOT NULL,
            version TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            chunk_json TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            PRIMARY KEY (document_id, model, version, chunk_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_active_versions (
            document_id TEXT NOT NULL,
            model TEXT NOT NULL,
            version TEXT NOT NULL,
            PRIMARY KEY (document_id, model)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_prepared_files (
            document_id TEXT NOT NULL,
            model TEXT NOT NULL,
            version TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            split_strategy_version TEXT NOT NULL,
            PRIMARY KEY (document_id, model, version),
            UNIQUE (document_id, model, file_hash, split_strategy_version)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_import_tasks (
            task_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            model TEXT NOT NULL,
            version TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            split_strategy_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
            chunk_count INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime ('%Y-%m-%dT%H:%M:%fZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime ('%Y-%m-%dT%H:%M:%fZ', 'now')),
            UNIQUE (document_id, model, version)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_import_runs (
            task_id TEXT PRIMARY KEY,
            run_token TEXT NOT NULL,
            attempt_count INTEGER NOT NULL CHECK (attempt_count > 0),
            FOREIGN KEY (task_id) REFERENCES demo_import_tasks (task_id)
        )
        """
    )


def _demo_task_result_complete(
    connection: sqlite3.Connection,
    task_id: str,
) -> bool:
    """检查就绪任务的向量数量和文件指纹记录是否仍然完整匹配。"""
    row = connection.execute(
        """
        SELECT t.chunk_count,
               (SELECT COUNT(*)
                FROM demo_version_vectors AS v
                WHERE v.document_id = t.document_id
                  AND v.model = t.model
                  AND v.version = t.version),
               EXISTS (SELECT 1
                       FROM demo_prepared_files AS f
                       WHERE f.document_id = t.document_id
                         AND f.model = t.model
                         AND f.version = t.version
                         AND f.file_hash = t.file_hash
                         AND f.split_strategy_version
                           = t.split_strategy_version)
        FROM demo_import_tasks AS t
        WHERE t.task_id = ?
          AND t.status = 'ready'
        """,
        (task_id,),
    ).fetchone()

    if row is None:
        return False

    expected_count, actual_count, file_matches = row

    return (
        expected_count > 0
        and actual_count == expected_count
        and bool(file_matches)
    )


def begin_demo_import(
    document_id: str,
    model: str,
    version: str,
    file_hash: str,
    split_strategy_version: str,
    *,
    max_attempts: int = 3,
) -> tuple[str, str | None]:
    """原子领取新任务或失败重试任务，复用完整的成功结果，并限制执行次数。

    返回任务 ID 和本轮执行令牌；令牌为 None 表示复用已有成功结果。
    """
    if max_attempts < 1:
        raise ValueError("最大执行次数必须大于零")

    if not version.strip():
        raise ValueError("版本号不能为空")

    if not file_hash or not split_strategy_version.strip():
        raise ValueError("文件哈希和切分策略版本不能为空")

    with closing(sqlite3.connect(VECTOR_DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        _ensure_version_tables(connection)

        with connection:
            connection.execute("BEGIN IMMEDIATE")

            task = connection.execute(
                """
                SELECT *
                FROM demo_import_tasks
                WHERE document_id = ?
                  AND model = ?
                  AND version = ?
                """,
                (document_id, model, version),
            ).fetchone()

            if task is not None:
                if (
                    task["file_hash"] != file_hash
                    or task["split_strategy_version"]
                    != split_strategy_version
                ):
                    raise ValueError(
                        "同一版本的文件或切分策略已变化，"
                        "请使用新的版本号"
                    )

                task_id = task["task_id"]

                if task["status"] == "ready":
                    if not _demo_task_result_complete(
                        connection, task_id
                    ):
                        raise ValueError(
                            "任务曾经成功，但准备结果已失效，"
                            "请使用新的版本号"
                        )

                    return task_id, None

                if task["status"] == "processing":
                    raise ValueError(
                        "任务正在处理中，请勿重复执行"
                    )

                if task["status"] not in ("pending", "failed"):
                    raise ValueError("当前任务状态不允许执行")

            else:
                task_id = uuid4().hex

            _check_demo_import_available(
                connection,
                document_id,
                model,
                version,
                file_hash,
                split_strategy_version,
            )

            if task is None:
                connection.execute(
                    """
                    INSERT INTO demo_import_tasks (task_id,
                                                   document_id,
                                                   model,
                                                   version,
                                                   file_hash,
                                                   split_strategy_version,
                                                   status)
                    VALUES (?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (
                        task_id,
                        document_id,
                        model,
                        version,
                        file_hash,
                        split_strategy_version,
                    ),
                )

            previous_run = connection.execute(
                """
                SELECT attempt_count
                FROM demo_import_runs
                WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()

            if previous_run is not None:
                previous_attempts = previous_run["attempt_count"]
            elif task is not None and task["status"] == "failed":
                previous_attempts = 1
            else:
                previous_attempts = 0

            if previous_attempts >= max_attempts:
                raise ValueError(
                    f"任务已达到 {max_attempts} 次执行上限"
                )

            run_token = uuid4().hex

            connection.execute(
                """
                INSERT INTO demo_import_runs (task_id,
                                              run_token,
                                              attempt_count)
                VALUES (?, ?, ?) ON CONFLICT (task_id)
                DO
                UPDATE SET
                    run_token = excluded.run_token,
                    attempt_count = excluded.attempt_count
                """,
                (
                    task_id,
                    run_token,
                    previous_attempts + 1,
                ),
            )

            cursor = connection.execute(
                """
                UPDATE demo_import_tasks
                SET status        = 'processing',
                    chunk_count   = 0,
                    error_message = NULL,
                    updated_at    = strftime(
                            '%Y-%m-%dT%H:%M:%fZ', 'now'
                                    )
                WHERE task_id = ?
                  AND status IN ('pending', 'failed')
                """,
                (task_id,),
            )

            if cursor.rowcount != 1:
                raise ValueError("任务无法进入处理中状态")

    return task_id, run_token


def _check_demo_import_available(
    connection: sqlite3.Connection,
    document_id: str,
    model: str,
    version: str,
    file_hash: str,
    split_strategy_version: str,
) -> None:
    """检查版本号及文件与索引配置是否重复，发现冲突时拒绝准备。"""
    tables = {
        row[0]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name IN (
                           'demo_version_vectors',
                           'demo_prepared_files'
                )
            """
        ).fetchall()
    }

    if "demo_version_vectors" in tables:
        existing_version = connection.execute(
            """
            SELECT 1
            FROM demo_version_vectors
            WHERE document_id = ?
              AND model = ?
              AND version = ? LIMIT 1
            """,
            (document_id, model, version),
        ).fetchone()

        if existing_version is not None:
            raise ValueError(
                f"{version} 已准备，请使用新的版本号"
            )

    if "demo_prepared_files" not in tables:
        return

    existing_version = connection.execute(
        """
        SELECT 1
        FROM demo_prepared_files
        WHERE document_id = ?
          AND model = ?
          AND version = ? LIMIT 1
        """,
        (document_id, model, version),
    ).fetchone()

    if existing_version is not None:
        raise ValueError(
            f"{version} 已有准备记录，请使用新的版本号"
        )

    duplicate = connection.execute(
        """
        SELECT version
        FROM demo_prepared_files
        WHERE document_id = ?
          AND model = ?
          AND file_hash = ?
          AND split_strategy_version = ? LIMIT 1
        """,
        (
            document_id,
            model,
            file_hash,
            split_strategy_version,
        ),
    ).fetchone()

    if duplicate is not None:
        raise ValueError(
            f"相同文件与索引配置已准备为 {duplicate[0]}，"
            "无需重复导入"
        )


def _delete_demo_file_record(
    connection: sqlite3.Connection,
    document_id: str,
    model: str,
    version: str,
) -> None:
    """清除指定版本的文件指纹记录，使原文件与索引的对应关系失效。"""
    table = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'demo_prepared_files' LIMIT 1
        """
    ).fetchone()

    if table is None:
        return

    connection.execute(
        """
        DELETE
        FROM demo_prepared_files
        WHERE document_id = ?
          AND model = ?
          AND version = ?
        """,
        (document_id, model, version),
    )


def ensure_demo_import_available(
    document_id: str,
    model: str,
    version: str,
    file_hash: str,
    split_strategy_version: str,
) -> None:
    """通过只读连接提前检查重复导入，数据库尚不存在时允许继续。"""
    if not VECTOR_DB_PATH.is_file():
        return

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=ro"

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        _check_demo_import_available(
            connection,
            document_id,
            model,
            version,
            file_hash,
            split_strategy_version,
        )


def mark_demo_import_failed(
    task_id: str,
    run_token: str,
    error_message: str,
) -> bool:
    """仅允许当前执行令牌将处理中的任务标记失败，返回是否实际更新。"""
    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=rw"

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        with connection:
            cursor = connection.execute(
                """
                UPDATE demo_import_tasks
                SET status        = 'failed',
                    error_message = ?,
                    updated_at    = strftime(
                            '%Y-%m-%dT%H:%M:%fZ', 'now'
                                    )
                WHERE task_id = ?
                  AND status = 'processing'
                  AND EXISTS (SELECT 1
                              FROM demo_import_runs AS r
                              WHERE r.task_id
                                  = demo_import_tasks.task_id
                                AND r.run_token = ?)
                """,
                (
                    error_message[:500],
                    task_id,
                    run_token,
                ),
            )

            changed = cursor.rowcount == 1

    return changed


def get_demo_import_task(
    document_id: str,
    model: str,
    version: str,
) -> dict[str, object] | None:
    """只读查询导入任务，并根据文件记录和活跃版本指针计算当前有效状态。"""
    if not VECTOR_DB_PATH.is_file():
        return None

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=ro"

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row

        table = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'demo_import_tasks' LIMIT 1
            """
        ).fetchone()

        if table is None:
            return None

        row = connection.execute(
            """
            SELECT t.*,
                   CASE
                       WHEN t.status != 'ready'
                        THEN t.status
                       WHEN NOT EXISTS (SELECT 1
                                        FROM demo_prepared_files AS f
                                        WHERE f.document_id = t.document_id
                                          AND f.model = t.model
                                          AND f.version = t.version
                                          AND f.file_hash = t.file_hash
                                          AND f.split_strategy_version
                                            = t.split_strategy_version)
                           THEN 'invalidated'
                       WHEN EXISTS (SELECT 1
                                    FROM demo_active_versions AS a
                                    WHERE a.document_id = t.document_id
                                      AND a.model = t.model
                                      AND a.version = t.version)
                           THEN 'published'
                       ELSE 'ready'
                       END AS effective_status
            FROM demo_import_tasks AS t
            WHERE t.document_id = ?
              AND t.model = ?
              AND t.version = ?
            """,
            (document_id, model, version),
        ).fetchone()

    if row is None:
        return None

    return dict(row)


def prepare_demo_version(
    document_id: str,
    model: str,
    version: str,
    records: list[tuple[DocumentChunk, list[float]]],
    *,
    file_hash: str,
    split_strategy_version: str,
    task_id: str,
    run_token: str,
) -> None:
    """校验任务身份及执行令牌，在同一事务内写入向量、文件记录和就绪状态。

    对结果仍完整的已就绪任务直接返回，避免重复写入。
    """
    if not records:
        raise ValueError("没有可入库的片段")

    if not file_hash or not split_strategy_version.strip():
        raise ValueError("文件哈希和切分策略版本不能为空")

    rows = []
    for chunk, vector in records:
        if chunk.document_id != document_id or chunk.version != version:
            raise ValueError("片段的文档或版本与入库目标不一致")

        _validate_vector_for_update(vector)

        rows.append((
            document_id,
            model,
            version,
            chunk.chunk_id,
            chunk.model_dump_json(),
            json.dumps(vector, allow_nan=False),
        ))

    with closing(sqlite3.connect(VECTOR_DB_PATH)) as connection:
        _ensure_version_tables(connection)

        with connection:
            connection.execute("BEGIN IMMEDIATE")

            task = connection.execute(
                """
                SELECT t.status
                FROM demo_import_tasks AS t
                         JOIN demo_import_runs AS r
                              ON r.task_id = t.task_id
                WHERE t.task_id = ?
                  AND t.document_id = ?
                  AND t.model = ?
                  AND t.version = ?
                  AND t.file_hash = ?
                  AND t.split_strategy_version = ?
                  AND r.run_token = ?
                """,
                (
                    task_id,
                    document_id,
                    model,
                    version,
                    file_hash,
                    split_strategy_version,
                    run_token,
                ),
            ).fetchone()

            if task is None:
                raise ValueError(
                    "任务身份不匹配，或本次执行令牌已失效"
                )

            if task[0] == "ready":
                if not _demo_task_result_complete(
                    connection, task_id
                ):
                    raise ValueError("任务成功结果已失效")

                return

            if task[0] != "processing":
                raise ValueError("任务当前不允许提交")

            _check_demo_import_available(
                connection,
                document_id,
                model,
                version,
                file_hash,
                split_strategy_version,
            )

            connection.executemany(
                """
                INSERT INTO demo_version_vectors (document_id,
                                                  model,
                                                  version,
                                                  chunk_id,
                                                  chunk_json,
                                                  vector_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

            connection.execute(
                """
                INSERT INTO demo_prepared_files (document_id,
                                                 model,
                                                 version,
                                                 file_hash,
                                                 split_strategy_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    model,
                    version,
                    file_hash,
                    split_strategy_version,
                ),
            )

            cursor = connection.execute(
                """
                UPDATE demo_import_tasks
                SET status        = 'ready',
                    chunk_count   = ?,
                    error_message = NULL,
                    updated_at    = strftime(
                            '%Y-%m-%dT%H:%M:%fZ', 'now'
                                    )
                WHERE task_id = ?
                  AND status = 'processing'
                """,
                (len(records), task_id),
            )

            if cursor.rowcount != 1:
                raise ValueError("任务无法转为就绪状态")


def activate_demo_version(
    document_id: str,
    model: str,
    version: str,
    *,
    expected_active_version: str | None,
) -> bool:
    """发布完整就绪的版本，并检查当前生效版本是否符合预期。

    返回 True 表示本次切换了指针。
    返回 False 表示目标版本已经生效，无需重复切换。
    expected_active_version 为 None 表示预期尚无生效版本。
    """
    if not version.strip():
        raise ValueError("目标版本号不能为空")

    if (
        expected_active_version is not None
        and not expected_active_version.strip()
    ):
        raise ValueError("预期生效版本号不能为空")

    if not VECTOR_DB_PATH.is_file():
        raise VectorIndexNotReadyError("请先准备目标版本")

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=rw"

    with closing(
        sqlite3.connect(database_uri, uri=True)
    ) as connection:
        _ensure_version_tables(connection)

        with connection:
            connection.execute("BEGIN IMMEDIATE")

            task = connection.execute(
                """
                SELECT task_id, status
                FROM demo_import_tasks
                WHERE document_id = ?
                  AND model = ?
                  AND version = ?
                """,
                (document_id, model, version),
            ).fetchone()

            if task is None:
                raise VectorIndexNotReadyError(
                    f"{version} 没有导入任务记录，"
                    "不能通过当前发布流程激活"
                )

            task_id, status = task

            if status != "ready":
                raise VectorIndexNotReadyError(
                    f"{version} 尚未就绪，当前状态为 {status}"
                )

            if not _demo_task_result_complete(
                connection,
                task_id,
            ):
                raise VectorIndexNotReadyError(
                    f"{version} 的准备结果不完整或已失效"
                )

            active = connection.execute(
                """
                SELECT version
                FROM demo_active_versions
                WHERE document_id = ?
                  AND model = ?
                """,
                (document_id, model),
            ).fetchone()

            current_version = (
                active[0] if active is not None else None
            )

            if current_version == version:
                return False

            if current_version != expected_active_version:
                expected_label = (
                    expected_active_version
                    if expected_active_version is not None
                    else "无生效版本"
                )
                current_label = (
                    current_version
                    if current_version is not None
                    else "无生效版本"
                )

                raise VersionPublishConflictError(
                    "发布冲突："
                    f"预期当前为 {expected_label}，"
                    f"实际当前为 {current_label}"
                )

            connection.execute(
                """
                INSERT INTO demo_active_versions (
                    document_id,
                    model,
                    version
                )
                VALUES (?, ?, ?)
                ON CONFLICT (document_id, model)
                DO UPDATE SET
                    version = excluded.version
                """,
                (document_id, model, version),
            )

    return True


def load_active_demo_snapshot(
    document_id: str,
    model: str,
) -> DemoVectorSnapshot:
    """在同一读事务内确定生效版本并读取其全部片段向量。"""
    if not VECTOR_DB_PATH.is_file():
        raise VectorIndexNotReadyError(
            "请先准备并激活一个版本"
        )

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=ro"

    with closing(
            sqlite3.connect(database_uri, uri=True)
    ) as connection:
        with connection:
            connection.execute("BEGIN")

            tables = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name IN (
                               'demo_version_vectors',
                               'demo_active_versions'
                    )
                """
            ).fetchall()

            if len(tables) != 2:
                raise VectorIndexNotReadyError(
                    "请先准备并激活一个版本"
                )

            active = connection.execute(
                """
                SELECT version
                FROM demo_active_versions
                WHERE document_id = ?
                  AND model = ?
                """,
                (document_id, model),
            ).fetchone()

            if active is None:
                raise NoActiveVersionError(
                    "当前文档和模型没有生效版本"
                )

            version = active[0]

            rows = connection.execute(
                """
                SELECT chunk_id, chunk_json, vector_json
                FROM demo_version_vectors
                WHERE document_id = ?
                  AND model = ?
                  AND version = ?
                ORDER BY rowid
                """,
                (document_id, model, version),
            ).fetchall()

            if not rows:
                raise IndexInvalidError()

    records: list[tuple[DocumentChunk, list[float]]] = []

    for chunk_id, chunk_json, vector_json in rows:
        try:
            chunk = DocumentChunk.model_validate_json(chunk_json)
            vector = json.loads(vector_json)

            if not isinstance(vector, list):
                raise ValueError("数据库中的向量格式错误")

            _validate_vector_for_update(vector)

        except (ValueError, TypeError, OverflowError) as exc:
            raise IndexInvalidError() from exc

        if (
                chunk.document_id != document_id
                or chunk.version != version
                or chunk.chunk_id != chunk_id
        ):
            raise IndexInvalidError()

        records.append((chunk, vector))

    return DemoVectorSnapshot(
        document_id=document_id,
        model=model,
        version=version,
        records=records,
    )

def load_active_demo_vectors(
    document_id: str,
    model: str,
) -> list[tuple[DocumentChunk, list[float]]]:
    """兼容原有调用方式，返回本次生效版本快照中的片段向量。"""
    snapshot = load_active_demo_snapshot(
        document_id,
        model,
    )

    return snapshot.records

def rollback_demo_version(
    document_id: str,
    model: str,
    target_version: str,
    *,
    expected_active_version: str,
) -> bool:
    """将生效指针切回指定的完整版本，并检查当前版本符合预期。"""
    if not expected_active_version.strip():
        raise ValueError("回滚前预期生效版本不能为空")

    return activate_demo_version(
        document_id,
        model,
        target_version,
        expected_active_version=expected_active_version,
    )


def _ensure_demo_version_inactive(
    connection: sqlite3.Connection,
    document_id: str,
    model: str,
    version: str,
) -> None:
    """检查目标版本是否正在生效，阻止直接修改或删除活跃版本。"""
    active = connection.execute(
        """
        SELECT 1
        FROM demo_active_versions
        WHERE document_id = ?
          AND model = ?
          AND version = ? LIMIT 1
        """,
        (document_id, model, version),
    ).fetchone()

    if active is not None:
        raise ValueError(
            f"{version} 当前正在生效，不能直接修改或删除"
        )


def _validate_vector_for_update(vector: list[float]) -> None:
    """校验向量非空、元素为有限数值且不是零向量，供准备和更新操作复用。"""
    if not vector:
        raise ValueError("更新向量不能为空")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        for value in vector
    ):
        raise ValueError("向量必须由数值组成")

    if not all(math.isfinite(value) for value in vector):
        raise ValueError("向量必须包含有限数值")

    if not any(value != 0 for value in vector):
        raise ValueError("不能使用零向量")


def update_demo_chunk(
    model: str,
    chunk: DocumentChunk,
    vector: list[float],
) -> None:
    """事务内更新非活跃版本的单个片段及向量，并清除原文件指纹记录。"""
    if not VECTOR_DB_PATH.is_file():
        raise VectorIndexNotReadyError("请先准备目标版本")

    _validate_vector_for_update(vector)

    chunk_json = chunk.model_dump_json()
    vector_json = json.dumps(vector, allow_nan=False)

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=rw"

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")

            _ensure_demo_version_inactive(
                connection,
                chunk.document_id,
                model,
                chunk.version,
            )

            existing = connection.execute(
                """
                SELECT vector_json
                FROM demo_version_vectors
                WHERE document_id = ?
                  AND model = ?
                  AND version = ?
                  AND chunk_id = ?
                """,
                (
                    chunk.document_id,
                    model,
                    chunk.version,
                    chunk.chunk_id,
                ),
            ).fetchone()

            if existing is None:
                raise ValueError("目标片段不存在，无法更新")

            previous_vector = json.loads(existing[0])

            if len(vector) != len(previous_vector):
                raise ValueError(
                    "新向量维度与目标片段的原向量维度不一致"
                )

            connection.execute(
                """
                UPDATE demo_version_vectors
                SET chunk_json  = ?,
                    vector_json = ?
                WHERE document_id = ?
                  AND model = ?
                  AND version = ?
                  AND chunk_id = ?
                """,
                (
                    chunk_json,
                    vector_json,
                    chunk.document_id,
                    model,
                    chunk.version,
                    chunk.chunk_id,
                ),
            )

            _delete_demo_file_record(
                connection,
                chunk.document_id,
                model,
                chunk.version,
            )


def _ensure_demo_version_cleanup_allowed(
    connection: sqlite3.Connection,
    document_id: str,
    model: str,
    version: str,
    keep_versions: set[str],
) -> tuple[str, str] | None:
    """检查版本是否允许清理，返回目标任务的 ID 和状态。"""
    if not version.strip():
        raise ValueError("待清理版本号不能为空")

    if version in keep_versions:
        raise ValueError(
            f"{version} 位于保留列表中，不能清理"
        )

    _ensure_demo_version_inactive(
        connection,
        document_id,
        model,
        version,
    )

    task = connection.execute(
        """
        SELECT task_id, status
        FROM demo_import_tasks
        WHERE document_id = ?
          AND model = ?
          AND version = ?
        """,
        (document_id, model, version),
    ).fetchone()

    if task is None:
        return None

    task_id, status = task

    if status in ("pending", "processing"):
        raise ValueError(
            f"{version} 的任务处于 {status}，不能清理"
        )

    return task_id, status


def _delete_demo_version_data(
    connection: sqlite3.Connection,
    document_id: str,
    model: str,
    version: str,
) -> int:
    """删除指定版本的向量及文件指纹，保留任务和执行记录。"""
    cursor = connection.execute(
        """
        DELETE
        FROM demo_version_vectors
        WHERE document_id = ?
          AND model = ?
          AND version = ?
        """,
        (document_id, model, version),
    )

    deleted_count = cursor.rowcount

    _delete_demo_file_record(
        connection,
        document_id,
        model,
        version,
    )

    return deleted_count

def delete_demo_version(
    document_id: str,
    model: str,
    version: str,
    *,
    keep_versions: set[str],
) -> int:
    """删除明确指定的非生效、非保留版本，返回删除的向量数量。"""
    if not VECTOR_DB_PATH.is_file():
        raise VectorIndexNotReadyError(
            "数据库不存在，无法清理版本"
        )

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=rw"

    with closing(
            sqlite3.connect(database_uri, uri=True)
    ) as connection:
        _ensure_version_tables(connection)

        with connection:
            connection.execute("BEGIN IMMEDIATE")

            _ensure_demo_version_cleanup_allowed(
                connection,
                document_id,
                model,
                version,
                keep_versions,
            )

            deleted_count = _delete_demo_version_data(
                connection,
                document_id,
                model,
                version,
            )

    return deleted_count

def cleanup_failed_demo_version(
    document_id: str,
    model: str,
    version: str,
    *,
    keep_versions: set[str],
) -> int:
    """清理指定失败任务的残留数据，保留任务状态和执行次数。"""
    if not VECTOR_DB_PATH.is_file():
        raise VectorIndexNotReadyError(
            "数据库不存在，无法清理失败版本"
        )

    database_uri = f"{VECTOR_DB_PATH.as_uri()}?mode=rw"

    with closing(
            sqlite3.connect(database_uri, uri=True)
    ) as connection:
        _ensure_version_tables(connection)

        with connection:
            connection.execute("BEGIN IMMEDIATE")

            task = _ensure_demo_version_cleanup_allowed(
                connection,
                document_id,
                model,
                version,
                keep_versions,
            )

            if task is None:
                raise ValueError(
                    f"{version} 没有任务记录，"
                    "不能将其认定为失败残留"
                )

            _task_id, status = task

            if status != "failed":
                raise ValueError(
                    f"{version} 当前状态为 {status}，"
                    "只能清理 failed 任务的残留"
                )

            deleted_count = _delete_demo_version_data(
                connection,
                document_id,
                model,
                version,
            )

    return deleted_count
