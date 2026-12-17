"""RDKit and lazy PyTDC cheminformatics property oracles with canonical caching."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Crippen, QED

RDLogger.DisableLog("rdApp.*")


class MoleculeOracle:
    """Evaluates molecular properties with SMILES canonicalization and caching.

    Supports RDKit-native properties (``"logp"``, ``"qed"``, ``"sa"`` via
    ``RDConfig.RDContribDir / "SA_Score"`` with fallback to TDC) and
    bioactivity oracles (``"gsk3b"``, ``"jnk3"`` via lazy ``tdc.Oracle``
    loading). Custom callables may be injected via ``custom_oracles`` for fast
    offline testing or custom scoring models.

    Args:
        properties: Default property names to evaluate when ``properties`` is
            not overridden in ``evaluate_single`` / ``evaluate_batch``.
        custom_oracles: Optional mapping from property name to a callable
            accepting a canonical SMILES string and returning a float score.
        use_cache: Whether to cache raw property scores keyed by canonical
            SMILES across calls.
    """

    SUPPORTED_PROPERTIES: tuple[str, ...] = ("logp", "qed", "sa", "gsk3b", "jnk3")
    _TDC_NAME_MAP: dict[str, str] = {
        "gsk3b": "GSK3B",
        "jnk3": "JNK3",
        "sa": "SA",
    }

    def __init__(
        self,
        properties: Sequence[str] = ("logp", "qed", "sa", "gsk3b"),
        custom_oracles: dict[str, Callable[[str], float]] | None = None,
        use_cache: bool = True,
    ) -> None:
        self.properties = self._validate_properties(properties)
        self.use_cache = bool(use_cache)

        normalized_custom: dict[str, Callable[[str], float]] = {}
        if custom_oracles is not None:
            for key, fn in custom_oracles.items():
                norm_key = key.strip().lower()
                if norm_key not in self.SUPPORTED_PROPERTIES:
                    raise ValueError(
                        f"Unsupported custom oracle property {key!r}. "
                        f"Supported properties: {self.SUPPORTED_PROPERTIES}."
                    )
                if not callable(fn):
                    raise TypeError(
                        f"Custom oracle for {key!r} must be callable."
                    )
                normalized_custom[norm_key] = fn
        self._custom_oracles = normalized_custom

        self._cache: dict[str, dict[str, float]] = {}
        self._tdc_oracles: dict[str, Any] = {}
        self._sascorer: Any | None = None
        self._sa_use_tdc: bool = False

    @classmethod
    def _validate_properties(cls, properties: Sequence[str]) -> tuple[str, ...]:
        """Normalize and validate requested property names."""
        if isinstance(properties, str):
            properties = (properties,)
        normalized = tuple(p.strip().lower() for p in properties)
        if not normalized:
            raise ValueError("properties must contain at least one property name.")
        invalid = [p for p in normalized if p not in cls.SUPPORTED_PROPERTIES]
        if invalid:
            raise ValueError(
                f"Unsupported properties {invalid}. "
                f"Supported properties: {cls.SUPPORTED_PROPERTIES}."
            )
        # Preserve order while deduplicating.
        return tuple(dict.fromkeys(normalized))

    @property
    def cache_size(self) -> int:
        """Number of unique canonical SMILES currently stored in the cache."""
        return len(self._cache)

    def clear_cache(self) -> None:
        """Clear all cached property evaluations."""
        self._cache.clear()

    @staticmethod
    def _parse_and_canonicalize(smiles: str) -> tuple[Chem.Mol | None, str | None]:
        """Parse a SMILES string and return ``(mol, canonical_smiles)`` or ``(None, None)``."""
        if not isinstance(smiles, str):
            return None, None
        stripped = smiles.strip()
        if not stripped:
            return None, None

        mol = Chem.MolFromSmiles(stripped)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None

        canon = Chem.MolToSmiles(mol, canonical=True)
        if not canon:
            return None, None
        return mol, canon

    def _get_sascorer(self) -> Any:
        """Lazily load RDKit's built-in ``sascorer`` or fall back to TDC SA."""
        if self._sa_use_tdc:
            return self._get_tdc_oracle("sa")
        if self._sascorer is not None:
            return self._sascorer

        sa_dir = Path(RDConfig.RDContribDir) / "SA_Score"
        try:
            if sa_dir.is_dir():
                sa_dir_str = str(sa_dir)
                if sa_dir_str not in sys.path:
                    sys.path.append(sa_dir_str)
                self._sascorer = importlib.import_module("sascorer")
                return self._sascorer
        except ImportError:
            pass

        self._sa_use_tdc = True
        return self._get_tdc_oracle("sa")

    def _get_tdc_oracle(self, prop: str) -> Any:
        """Lazily import PyTDC and instantiate the requested oracle."""
        if prop in self._tdc_oracles:
            return self._tdc_oracles[prop]

        try:
            from tdc import Oracle  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                f"PyTDC is required to evaluate '{prop}' when no custom oracle "
                "is provided. Install 'PyTDC' or pass 'custom_oracles' to "
                "MoleculeOracle."
            ) from exc

        oracle_name = self._TDC_NAME_MAP[prop]
        oracle_instance = Oracle(name=oracle_name)
        self._tdc_oracles[prop] = oracle_instance
        return oracle_instance

    def _compute_uncached(
        self,
        prop: str,
        uncached_canons: list[str],
        unique_mols: dict[str, Chem.Mol],
    ) -> list[float]:
        """Compute a single property over uncached unique valid canonical SMILES."""
        if not uncached_canons:
            return []

        if prop in self._custom_oracles:
            fn = self._custom_oracles[prop]
            return [float(fn(canon)) for canon in uncached_canons]

        if prop == "logp":
            return [float(Crippen.MolLogP(unique_mols[c])) for c in uncached_canons]

        if prop == "qed":
            return [float(QED.qed(unique_mols[c])) for c in uncached_canons]

        if prop == "sa":
            scorer = self._get_sascorer()
            if not self._sa_use_tdc:
                return [
                    float(scorer.calculateScore(unique_mols[c]))
                    for c in uncached_canons
                ]
            raw_vals = scorer(uncached_canons)
            return self._coerce_tdc_outputs(raw_vals, len(uncached_canons))

        tdc_oracle = self._get_tdc_oracle(prop)
        raw_vals = tdc_oracle(uncached_canons)
        return self._coerce_tdc_outputs(raw_vals, len(uncached_canons))

    @staticmethod
    def _coerce_tdc_outputs(raw_vals: Any, expected_len: int) -> list[float]:
        """Normalize scalar or sequence outputs from ``tdc.Oracle`` to ``list[float]``."""
        if isinstance(raw_vals, (int, float, np.floating, np.integer)):
            scores = [float(raw_vals)]
        else:
            scores = [float(v) for v in raw_vals]
        if len(scores) != expected_len:
            raise ValueError(
                f"Expected {expected_len} scores from TDC oracle, got {len(scores)}."
            )
        return scores

    def evaluate_batch(
        self,
        smiles_list: Sequence[str],
        properties: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate molecular properties over a batch of SMILES strings.

        Valid SMILES are canonicalized and deduplicated before invoking any
        oracles. Cached canonical SMILES skip oracle evaluation, and uncached
        unique molecules are batched together for TDC oracles.

        Args:
            smiles_list: Batch of input SMILES strings (may include invalid or
                duplicate entries).
            properties: Optional subset/override of properties to evaluate.
                Defaults to ``self.properties``.

        Returns:
            Dictionary containing:
                - ``valid_mask``: Boolean ``np.ndarray`` of shape ``(B,)``.
                - ``canonical_smiles``: ``list[str | None]`` of length ``B``.
                - ``raw_scores``: ``dict[str, np.ndarray]`` mapping each
                  property to a ``float64`` array of shape ``(B,)`` with
                  ``np.nan`` for invalid SMILES.
        """
        props = (
            self.properties
            if properties is None
            else self._validate_properties(properties)
        )
        batch_size = len(smiles_list)
        valid_mask = np.zeros(batch_size, dtype=bool)
        canonical_smiles: list[str | None] = [None] * batch_size
        unique_mols: dict[str, Chem.Mol] = {}

        for idx, smi in enumerate(smiles_list):
            mol, canon = self._parse_and_canonicalize(smi)
            if mol is not None and canon is not None:
                valid_mask[idx] = True
                canonical_smiles[idx] = canon
                if canon not in unique_mols:
                    unique_mols[canon] = mol

        raw_scores: dict[str, np.ndarray] = {}
        for prop in props:
            if self.use_cache:
                uncached = [
                    canon
                    for canon in unique_mols
                    if prop not in self._cache.get(canon, {})
                ]
            else:
                uncached = list(unique_mols.keys())

            computed = self._compute_uncached(prop, uncached, unique_mols)

            if self.use_cache:
                for canon, score in zip(uncached, computed):
                    self._cache.setdefault(canon, {})[prop] = score
                lookup = {
                    canon: self._cache[canon][prop] for canon in unique_mols
                }
            else:
                lookup = dict(zip(uncached, computed))

            arr = np.full(batch_size, np.nan, dtype=np.float64)
            for idx, canon in enumerate(canonical_smiles):
                if canon is not None:
                    arr[idx] = lookup[canon]
            raw_scores[prop] = arr

        return {
            "valid_mask": valid_mask,
            "canonical_smiles": canonical_smiles,
            "raw_scores": raw_scores,
        }

    def evaluate_single(
        self,
        smiles: str,
        properties: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate molecular properties for a single SMILES string.

        Args:
            smiles: Input SMILES string.
            properties: Optional subset/override of properties to evaluate.

        Returns:
            Dictionary containing:
                - ``valid``: Whether ``smiles`` parsed as a valid molecule.
                - ``canonical_smiles``: Canonical SMILES or ``None`` if invalid.
                - ``scores``: ``dict[str, float]`` mapping each requested
                  property to its raw score (``float("nan")`` if invalid).
        """
        batch_result = self.evaluate_batch([smiles], properties=properties)
        return {
            "valid": bool(batch_result["valid_mask"][0]),
            "canonical_smiles": batch_result["canonical_smiles"][0],
            "scores": {
                prop: float(arr[0])
                for prop, arr in batch_result["raw_scores"].items()
            },
        }
