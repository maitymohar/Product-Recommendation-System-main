"""NCF recommendations and Qdrant similar-item search."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from etl.utils import PROJECT_ROOT
from model.ncf import NCF
from retrieval.qdrant_indexer import get_qdrant_client, load_item_metadata

logger = logging.getLogger(__name__)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


class VectorRecommender:
    """Ranks items with the NCF model; finds similar items through Qdrant."""

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        ckpt = checkpoint_path or (ARTIFACT_DIR / "latest_ncf.pt")
        maps_file = ARTIFACT_DIR / "latest_id_maps.json"

        if not ckpt.exists() or not maps_file.exists():
            raise FileNotFoundError("Model checkpoint or ID maps not found. Run model training and vector indexing first.")

        payload = torch.load(ckpt, map_location="cpu")
        self.num_users = payload["num_users"]
        self.num_items = payload["num_items"]
        self.embedding_dim = payload["embedding_dim"]
        mlp_layers = payload["mlp_layers"]

        self.model = NCF(self.num_users, self.num_items, self.embedding_dim, mlp_layers)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

        self._qdrant = None  # opened on first similarity search

        maps = json.loads(maps_file.read_text(encoding="utf-8"))
        if "warm_users" not in maps:
            raise ValueError("ID maps are from an older training run. Re-run model training.")
        self.user_id_map: dict[str, int] = maps["user_id_map"]  # external -> idx
        self.item_id_map: dict[str, int] = maps["item_id_map"]
        self.idx_to_item = {v: int(k) for k, v in self.item_id_map.items()}
        self.warm_users = set(maps["warm_users"])
        self.seen_items = {int(u): items for u, items in maps["seen_items"].items()}
        self.item_metadata = load_item_metadata().set_index("item_id")

    def recommend_for_user(self, external_user_id: int, top_k: int = 10) -> list[dict[str, Any]] | None:
        """Rank unseen items with the trained NCF. None if the user has no training history.

        The MLP score is not a distance between user and item embeddings, so
        nearest-neighbour search cannot stand in for it. The catalogue is small
        enough to score in full.
        """
        user_idx = self.user_id_map.get(str(external_user_id))
        if user_idx not in self.warm_users:
            return None

        scores = self.model.score_all_items(user_idx)
        scores[self.seen_items.get(user_idx, [])] = -np.inf
        ranked = [int(i) for i in np.argsort(-scores, kind="stable")[:top_k] if np.isfinite(scores[i])]
        return [self._describe(i, float(scores[i])) for i in ranked]

    def _describe(self, item_idx: int, score: float) -> dict[str, Any]:
        external_id = self.idx_to_item[item_idx]
        meta = self.item_metadata.loc[external_id]
        return {
            "item_idx": item_idx,
            "external_id": external_id,
            "title": str(meta["title"]),
            "genres": list(meta["genres"]),
            "score": round(score, 4),
        }

    def similar_items(self, external_item_id: int, top_k: int = 10) -> list[dict[str, Any]] | None:
        """Items with the closest embeddings, retrieved from Qdrant."""
        item_idx = self.item_id_map.get(str(external_item_id))
        if item_idx is None:
            return None
        vector = self.model.get_item_embeddings()[item_idx].tolist()
        hits = self.search_by_vector(vector, top_k=top_k + 1)
        return [hit for hit in hits if hit["item_idx"] != item_idx][:top_k]

    def search_by_vector(self, vector: list[float], top_k: int = 10) -> list[dict[str, Any]]:
        """Query Qdrant collection using query vector."""
        if self._qdrant is None:
            self._qdrant = get_qdrant_client()
        client, collection_name = self._qdrant
        # Use query_points API which works across all qdrant-client versions
        results = client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=top_k,
        ).points

        items = []
        for hit in results:
            payload = hit.payload or {}
            items.append({
                "item_idx": payload.get("item_idx"),
                "external_id": payload.get("external_id"),
                "title": payload.get("title", "Unknown"),
                "genres": payload.get("genres", []),
                "score": round(float(hit.score), 4),
            })
        return items


_RECOMMENDER: VectorRecommender | None = None


def get_recommender() -> VectorRecommender:
    global _RECOMMENDER
    if _RECOMMENDER is None:
        _RECOMMENDER = VectorRecommender()
    return _RECOMMENDER
