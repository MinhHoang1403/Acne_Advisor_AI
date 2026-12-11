from __future__ import annotations

import math

from qdrant_client import models

from src.ingestion.bm25 import (
    BM25_AVG_LEN,
    BM25_B,
    BM25_K1,
    BM25_MODEL,
    bm25_document,
    bm25_sparse_vector_config,
    reference_bm25_score,
)


def test_native_bm25_document_has_explicit_shared_options() -> None:
    document = bm25_document("Benzoyl peroxide trị mụn")

    assert document.model == BM25_MODEL == "qdrant/bm25"
    assert isinstance(document.options, models.Bm25Config)
    assert document.options.k == BM25_K1 == 1.2
    assert document.options.b == BM25_B == 0.75
    assert document.options.avg_len == BM25_AVG_LEN == 256.0
    assert document.options.tokenizer == models.TokenizerType.WORD
    assert document.options.language is None
    assert document.options.stemmer == models.DisabledStemmerParams(type=models.NoStemmer.NONE)
    assert document.options.stopwords == models.StopwordsSet()
    assert document.options.lowercase is True
    assert document.options.ascii_folding is True
    assert bm25_document("query").options == document.options


def test_native_bm25_collection_config_requires_idf() -> None:
    assert bm25_sparse_vector_config().modifier == models.Modifier.IDF


def test_reference_bm25_matches_hand_calculation() -> None:
    score = reference_bm25_score(
        query_terms=["acne"],
        document_terms=["acne", "acne", "care"],
        document_frequencies={"acne": 2},
        document_count=10,
        average_document_length=4.0,
    )
    idf = math.log(1 + (10 - 2 + 0.5) / (2 + 0.5))
    expected = idf * (2 * (1.2 + 1)) / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 4))
    assert score == expected


def test_reference_bm25_has_tf_saturation_and_length_normalization() -> None:
    one = reference_bm25_score(
        query_terms=["acne"], document_terms=["acne"],
        document_frequencies={"acne": 1}, document_count=10,
        average_document_length=2,
    )
    repeated = reference_bm25_score(
        query_terms=["acne"], document_terms=["acne", "acne"],
        document_frequencies={"acne": 1}, document_count=10,
        average_document_length=2,
    )
    very_long = reference_bm25_score(
        query_terms=["acne"], document_terms=["acne", *("other" for _ in range(20))],
        document_frequencies={"acne": 1}, document_count=10,
        average_document_length=2,
    )
    assert one < repeated < one * 2
    assert very_long < one


def test_bm25_parameters_are_pinned_to_the_contract_id() -> None:
    """Build ID chỉ băm tên contract BM25, không băm tham số.

    Đổi k1, b, avg_len… mà giữ tên contract thì build mới trùng ID với kho cũ và luồng cập nhật
    kho sẽ bỏ qua build lại. Khi test này hỏng: đổi ``BM25_CONTRACT_ID`` cùng lúc với tham số.
    """

    from src.ingestion.bm25 import BM25_CONTRACT_ID, bm25_config

    pinned = {
        "qdrant_native_bm25_word_no_stemmer_no_stopwords_ascii_folding": {
            "k": 1.2,
            "b": 0.75,
            "avg_len": 256.0,
            "tokenizer": "word",
            "language": None,
            "lowercase": True,
            "ascii_folding": True,
            "stemmer": {"type": "none"},
            "stopwords": {},
        }
    }
    config = bm25_config().model_dump(mode="json", exclude_none=True)
    assert BM25_CONTRACT_ID in pinned, "Contract BM25 mới: ghim tham số của nó vào test này"
    assert {key: config.get(key) for key in pinned[BM25_CONTRACT_ID]} == pinned[BM25_CONTRACT_ID]
