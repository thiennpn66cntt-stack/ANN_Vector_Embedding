
import numpy as np


def exact_search(query_vecs, database_vecs, k=10, batch_size=32):
    query_vecs = np.asarray(query_vecs, dtype=np.float32)
    database_vecs = np.asarray(database_vecs, dtype=np.float32)

    if query_vecs.ndim != 2 or database_vecs.ndim != 2:
        raise ValueError("Query và database phải là ma trận 2 chiều.")

    if query_vecs.shape[1] != database_vecs.shape[1]:
        raise ValueError("Số chiều query và database không khớp.")

    if len(database_vecs) == 0:
        raise ValueError("Database không được rỗng.")

    if not isinstance(k, int) or k < 1 or k > len(database_vecs):
        raise ValueError("k phải nằm trong khoảng từ 1 đến số vector database.")

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size phải lớn hơn 0.")

    all_ids = []
    all_scores = []

    for start in range(0, len(query_vecs), batch_size):
        Q = query_vecs[start:start + batch_size]

        scores = Q @ database_vecs.T

        ids = np.argpartition(
            -scores,
            kth=k - 1,
            axis=1
        )[:, :k]

        batch_scores = np.take_along_axis(scores, ids, axis=1)

        order = np.argsort(-batch_scores, axis=1)

        ids = np.take_along_axis(ids, order, axis=1)
        batch_scores = np.take_along_axis(batch_scores, order, axis=1)

        all_ids.append(ids)
        all_scores.append(batch_scores)

    if len(all_ids) == 0:
        return (
            np.empty((0, k), dtype=np.int64),
            np.empty((0, k), dtype=np.float32)
        )

    return np.vstack(all_ids), np.vstack(all_scores)
