def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if rrf_k <= 0:
        raise ValueError(
            "rrf_k must be greater than zero."
        )

    fused_results = {}

    for ranked_list in ranked_lists:

        for rank, result in enumerate(
            ranked_list,
            start=1,
        ):

            key = (
                result["document_id"],
                result["chunk_index"],
            )

            if key not in fused_results:

                fused_results[key] = {
                    **result,
                    "rrf_score": 0.0,
                }

            # Preserve scores from both retrieval methods.

            for score_field in (
                "similarity_score",
                "bm25_score",
            ):

                if score_field in result:

                    fused_results[key][score_field] = (
                        result[score_field]
                    )

            fused_results[key]["rrf_score"] += (
                1.0 / (rrf_k + rank)
            )

    results = list(fused_results.values())

    results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return results[:top_k]