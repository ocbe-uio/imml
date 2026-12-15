# License: BSD-3-Clause

import copy
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import remove_mods

FACTOR_PCA_COMPONENTS = 1
KMEANS_N_INIT = 10
MIN_FACTOR_GROUPS = 2


class Amputer(BaseEstimator, TransformerMixin):
    r"""
    Simulate block-wise missingness in a fully observed multi-modal dataset.

    With factor-based MNAR, samples are grouped by their feature values or outcomes.
    One group remains complete, and each other group receives a distinct missingness
    pattern. The factor controls sample selection; ``weights`` continues to control
    the number of modalities missing from each pattern.

    Parameters
    ----------
    p : float, default=0.1
        Target fraction of incomplete samples.
    mechanism : {'mem', 'mcar', 'mnar', 'pm'}, default='mem'
        Missingness mechanism: mutually exclusive missing, missing completely
        at random, missing not at random, or partial missing.
    weights : array-like, default=None
        Probabilities associated with each number of missing modalities. If not
        given, a uniform distribution is used. Only used for ``"mnar"`` or
        ``"mem"`` mechanisms.
    random_state : int, default=None
        If int, random_state is the seed used by the random number generator.
    factor : {'x', 'y', None}, default=None
        Grouping factor for ``mechanism="mnar"``. ``"x"`` standardizes each
        modality, extracts its first principal component, concatenates the
        components, and groups samples using KMeans. ``"y"`` groups samples by
        unique values in the one-dimensional outcome passed to :meth:`fit`.
        Factor-based MNAR selects incomplete samples according to these groups;
        the factor does not determine which modalities are missing. ``None``
        retains the existing random MNAR behavior.
    noise_ratio : float, default=0
        Finite fraction in [0, 1] of samples to reassign to another group's
        missingness pattern. The requested number of rows is rounded to an
        integer. A nonzero value is only supported for factor-based MNAR.
        Feasible reassignments preserve the p-based number of incomplete
        samples and can move rows between complete and incomplete patterns.
        If ``p=0`` and the rounded number of requested noisy rows is positive,
        reassignment is infeasible and raises ``ValueError``.

    Raises
    ------
    ValueError
        If ``mechanism`` is unsupported, ``p`` is outside [0, 1], ``factor`` is
        unsupported or used with another mechanism, or ``noise_ratio`` is not
        finite, outside [0, 1], or nonzero without factor-based MNAR.

    See Also
    --------
    :class:`~imml.ampute.RemoveMods`
    :class:`~imml.ampute.remove_mods`

    Example
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from imml.ampute import Amputer
    >>> Xs = [pd.DataFrame(np.random.default_rng(42).random((20, 10))) for i in range(3)]
    >>> y = np.repeat([0, 1], 10)
    >>> transformer = Amputer(p=0.2, mechanism="mnar", factor="y", random_state=42)
    >>> transformed_Xs = transformer.fit_transform(Xs, y=y)
    """

    def __init__(self, p: float = 0.1, mechanism: str = "mem", weights: list = None, random_state: int = None,
                 factor: str = None, noise_ratio: float = 0):

        mechanisms_options = ["mem", "mcar", "mnar", "pm"]
        if mechanism not in mechanisms_options:
            raise ValueError(f"Invalid mechanism. Expected one of: {mechanisms_options}. Got {mechanism} instead.")
        if p < 0 or p > 1:
            raise ValueError(f"Invalid p. Expected between 0 and 1.")
        if factor not in [None, "x", "y"]:
            raise ValueError("Invalid factor. Expected one of: 'x', 'y', or None.")
        if factor is not None and mechanism != "mnar":
            raise ValueError("The factor parameter is only supported when mechanism='mnar'.")
        if not np.isfinite(noise_ratio) or noise_ratio < 0 or noise_ratio > 1:
            raise ValueError("Invalid noise_ratio. Expected a finite value between 0 and 1.")
        if noise_ratio > 0 and (mechanism != "mnar" or factor is None):
            raise ValueError("noise_ratio is only supported with factor-based MNAR.")

        self.mechanism = mechanism
        self.p = p
        self.weights = weights
        self.random_state = random_state
        self.factor = factor
        self.noise_ratio = noise_ratio
        self.rng = np.random.default_rng(self.random_state)


    def fit(self, Xs: list, y=None):
        r"""
        Fit the transformer to the input data.

        Parameters
        ----------
        Xs : list of array-likes objects
            - Xs length: n_mods
            - Xs[i] shape: (n_samples, n_features_i)

            A list of different modalities.
        y : array-like of shape (n_samples,), default=None
            One-dimensional outcome used as the grouping factor when
            ``factor="y"``. It must be provided in this case and have the same
            number of samples as ``Xs``. The fitted values are used by
            :meth:`transform`; for other factor settings, ``y`` is ignored.

        Returns
        -------
        self : Amputer
            Fitted transformer.

        Raises
        ------
        ValueError
            If ``factor="y"`` and ``y`` is missing, not one-dimensional, or
            has a different number of samples than ``Xs``.
        """
        self.n_mods = len(Xs)
        if self.factor == "y":
            if y is None:
                raise ValueError("y must be provided when factor='y'.")
            y = np.asarray(y)
            if y.ndim != 1:
                raise ValueError("y must be one-dimensional when factor='y'.")
            if len(y) != len(Xs[0]):
                raise ValueError("y must have the same number of samples as Xs.")
            self.y_ = y.copy()
        return self


    def transform(self, Xs: list):
        r"""
        Ampute a fully observed multi-modal dataset.

        Parameters
        ----------
        Xs : list of array-likes objects
            - Xs length: n_mods
            - Xs[i] shape: (n_samples, n_features_i)

            A list of different modalities.

        Returns
        -------
        transformed_Xs : list of array-likes objects, shape (n_samples, n_features), length n_mods
            The amputed multi-modal dataset.

        Raises
        ------
        ValueError
            If the fitted outcome length does not match ``Xs``, or factor-based
            MNAR cannot satisfy ``p`` and the available missingness patterns.
            An infeasible noise reassignment also raises this error.

        Notes
        -----
        When ``factor="y"``, the outcome values retained by :meth:`fit` define
        the groups and must correspond to the samples in ``Xs`` in the same
        order.
        """
        n_samples = len(Xs[0])
        if self.p == 0 and int(round(self.noise_ratio * n_samples)) > 0:
            raise ValueError("noise_ratio is infeasible when p=0.")

        if self.p > 0:
            pandas_format = isinstance(Xs[0], pd.DataFrame)
            if pandas_format:
                rownames = Xs[0].index
                colnames = [X.columns for X in Xs]
                Xs = [X.values for X in Xs]
            sample_names = pd.Index(list(range(len(Xs[0]))))

            if self.mechanism == "mem":
                pseudo_observed_mod_indicator = self._mem_mask(sample_names=sample_names)
            elif self.mechanism == "mcar":
                pseudo_observed_mod_indicator = self._mcar_mask(sample_names=sample_names)
            elif self.mechanism == "pm":
                pseudo_observed_mod_indicator = self._pm_mask(sample_names=sample_names)
            elif self.mechanism == "mnar":
                pseudo_observed_mod_indicator = self._mnar_mask(sample_names=sample_names, Xs=Xs)

            pseudo_observed_mod_indicator = pseudo_observed_mod_indicator.astype(bool)
            transformed_Xs = remove_mods(Xs=Xs, observed_mod_indicator=pseudo_observed_mod_indicator)

            if pandas_format:
                transformed_Xs = [pd.DataFrame(X, index=rownames, columns=colnames[X_idx])
                                  for X_idx, X in enumerate(transformed_Xs)]
        else:
            transformed_Xs = Xs

        return transformed_Xs


    def _mem_mask(self, sample_names):
        pseudo_observed_mod_indicator = pd.DataFrame(np.ones((len(sample_names), self.n_mods)), index=sample_names)
        common_samples = pd.Series(sample_names, index=sample_names).sample(frac=1 - self.p, replace=False,
                                                                            random_state=self.random_state).index
        sampled_names = copy.deepcopy(common_samples)
        if self.weights is None:
            n_missings = int(len(sample_names.difference(sampled_names)) / self.n_mods)
            n_missings = [n_missings] * self.n_mods
        else:
            n_missings = [int(len(sample_names.difference(sampled_names)) * w) for w in self.weights]
        for X_idx,n_missing in enumerate(n_missings):
            x_per_mod = sample_names.difference(sampled_names)
            if X_idx != self.n_mods - 1:
                x_per_mod = pd.Series(x_per_mod, index=x_per_mod).sample(n=n_missing,
                                                                            replace=False,
                                                                            random_state=self.random_state).index
            sampled_names = sampled_names.append(x_per_mod)
            idxs_to_remove = common_samples.append(x_per_mod)
            idxs_to_remove = sample_names.difference(idxs_to_remove)
            pseudo_observed_mod_indicator.loc[idxs_to_remove, X_idx] = 0
        return pseudo_observed_mod_indicator


    def _mcar_mask(self, sample_names):
        pseudo_observed_mod_indicator = pd.DataFrame(np.ones((len(sample_names), self.n_mods)), index=sample_names)
        common_samples = pd.Series(sample_names, index=sample_names).sample(frac=1 - self.p, replace=False,
                                                                            random_state=self.random_state).index
        idxs_to_remove = sample_names.difference(common_samples)
        shape = pseudo_observed_mod_indicator.loc[idxs_to_remove].shape
        mask = self.rng.choice(2, size=shape)
        mask = pd.DataFrame(mask, index=idxs_to_remove)
        samples_to_fix = mask.nunique(axis=1).eq(1)
        if samples_to_fix.any():
            samples_to_fix = samples_to_fix[samples_to_fix]
            mods_to_fix = self.rng.integers(low=0, high=self.n_mods, size=len(samples_to_fix))
            for mod_idx in np.unique(mods_to_fix):
                samples = mods_to_fix == mod_idx
                samples = samples_to_fix[samples].index
                mask.loc[samples, mod_idx] = np.invert(mask.loc[samples, mod_idx].astype(bool)).astype(int)

        pseudo_observed_mod_indicator.loc[idxs_to_remove] = mask.astype(int)
        return pseudo_observed_mod_indicator


    def _mnar_mask(self, sample_names, Xs=None):
        if self.factor is not None:
            return self._factor_mnar_mask(sample_names=sample_names, Xs=Xs)

        mask = pd.DataFrame(np.ones((len(sample_names), self.n_mods)), index=sample_names)
        common_samples = pd.Series(sample_names, index=sample_names).sample(frac=1 - self.p, replace=False,
                                                                            random_state=self.random_state).index
        idxs_to_remove = sample_names.difference(common_samples)
        reference_var = self.rng.choice(range(1, self.n_mods), p = self.weights, size=len(idxs_to_remove))
        reference_var = pd.Series(reference_var, index=idxs_to_remove)
        n_mods_to_remove = {n_mods_to_remove: self.rng.choice(self.n_mods, size=n_mods_to_remove, replace=False)
                            for n_mods_to_remove in np.unique(reference_var)}
        for keys,values in n_mods_to_remove.items():
            mask.loc[reference_var[reference_var == keys].index, values] = 0

        return mask


    def _factor_groups(self, Xs):
        if self.factor == "y":
            if len(self.y_) != len(Xs[0]):
                raise ValueError("y must have the same number of samples as Xs.")
            return pd.factorize(self.y_, sort=False, use_na_sentinel=False)[0]

        n_samples = len(Xs[0])
        if n_samples < 2:
            raise ValueError("factor='x' requires at least two samples to form groups.")

        components = []
        for X in Xs:
            standardized_X = StandardScaler().fit_transform(np.asarray(X))
            components.append(PCA(n_components=FACTOR_PCA_COMPONENTS).fit_transform(standardized_X))
        factor_values = np.column_stack(components)

        missing_counts, missing_probabilities = self._mnar_pattern_distribution()
        pattern_capacity = sum(
            math.comb(self.n_mods, int(count))
            for count, probability in zip(missing_counts, missing_probabilities)
            if probability > 0
        )
        target_incomplete = n_samples - int(round((1 - self.p) * n_samples))
        max_clusters = min(
            max(MIN_FACTOR_GROUPS, int(math.sqrt(n_samples))),
            n_samples,
            target_incomplete + 1,
            pattern_capacity + 1,
        )
        if max_clusters < MIN_FACTOR_GROUPS:
            raise ValueError("factor='x' cannot form enough groups for the requested missingness rate.")

        cluster_counts = np.arange(MIN_FACTOR_GROUPS, max_clusters + 1)
        self.rng.shuffle(cluster_counts)
        for n_clusters in cluster_counts:
            seed = int(self.rng.integers(0, np.iinfo(np.int32).max))
            groups = KMeans(n_clusters=int(n_clusters), n_init=KMEANS_N_INIT, random_state=seed).fit_predict(
                factor_values
            )
            if self._has_feasible_complete_group(groups, target_incomplete):
                return groups

        raise ValueError("Unable to form groups that satisfy p and the available missingness patterns.")


    def _mnar_pattern_distribution(self):
        if self.n_mods == 1:
            missing_counts = np.array([1])
        else:
            missing_counts = np.arange(1, self.n_mods)
        if self.weights is None:
            probabilities = np.full(len(missing_counts), 1 / len(missing_counts))
        else:
            probabilities = np.asarray(self.weights, dtype=float).copy()
            if (probabilities.ndim != 1 or len(probabilities) != len(missing_counts)
                    or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or not np.isclose(probabilities.sum(), 1)):
                raise ValueError(f"Invalid weights. Expected {len(missing_counts)} probabilities that sum to 1.")
            probabilities /= probabilities.sum()
        return missing_counts, probabilities


    def _has_feasible_complete_group(self, groups, target_incomplete):
        if target_incomplete < len(np.unique(groups)) - 1:
            return False
        complete_count = len(groups) - target_incomplete
        return any(np.count_nonzero(groups == group) <= complete_count for group in np.unique(groups))


    def _factor_mnar_mask(self, sample_names, Xs):
        n_samples = len(sample_names)
        target_incomplete = n_samples - int(round((1 - self.p) * n_samples))
        mask = pd.DataFrame(np.ones((n_samples, self.n_mods)), index=sample_names)
        if target_incomplete == 0:
            return mask
        if target_incomplete == n_samples:
            raise ValueError("factor-based MNAR requires at least one complete sample.")

        groups = self._factor_groups(Xs)
        group_values = np.unique(groups)
        if len(group_values) < MIN_FACTOR_GROUPS:
            raise ValueError("factor-based MNAR requires at least two groups.")
        if target_incomplete < len(group_values) - 1:
            raise ValueError("p is too small to assign a missingness pattern to every non-complete group.")

        missing_counts, probabilities = self._mnar_pattern_distribution()
        pattern_capacity = sum(
            math.comb(self.n_mods, int(count))
            for count, probability in zip(missing_counts, probabilities)
            if probability > 0
        )
        if len(group_values) - 1 > pattern_capacity:
            raise ValueError("There are more groups than distinct missingness patterns supported by weights.")

        complete_count = n_samples - target_incomplete
        complete_groups = [group for group in group_values
                           if np.count_nonzero(groups == group) <= complete_count]
        if not complete_groups:
            raise ValueError("p cannot be achieved while keeping one factor group complete.")
        complete_group = self.rng.choice(complete_groups)
        incomplete_groups = [group for group in group_values if group != complete_group]
        patterns = self._sample_mnar_patterns(len(incomplete_groups))

        selected_positions = []
        group_positions = {}
        for group in incomplete_groups:
            positions = np.flatnonzero(groups == group)
            group_positions[group] = positions
            selected_positions.append(int(self.rng.choice(positions)))

        remaining_count = target_incomplete - len(selected_positions)
        if remaining_count:
            candidate_positions = np.concatenate(list(group_positions.values()))
            candidate_positions = np.setdiff1d(candidate_positions, selected_positions, assume_unique=False)
            selected_positions.extend(self.rng.choice(candidate_positions, size=remaining_count, replace=False))

        for group, pattern in zip(incomplete_groups, patterns):
            group_selected = [position for position in selected_positions if groups[position] == group]
            mask.iloc[group_selected] = pattern.astype(int)

        return self._add_mnar_noise(mask)


    def _add_mnar_noise(self, mask):
        n_noisy_samples = int(round(self.noise_ratio * len(mask)))
        if n_noisy_samples == 0:
            return mask

        pattern_positions = {}
        for position, pattern in enumerate(mask.to_numpy(dtype=bool)):
            pattern_positions.setdefault(tuple(pattern), []).append(position)
        patterns = list(pattern_positions)
        if len(patterns) < 2:
            raise ValueError("noise_ratio cannot be applied when fewer than two mask patterns are available.")

        self.rng.shuffle(patterns)
        pattern_counts = {pattern: 0 for pattern in patterns}
        max_pattern_count = n_noisy_samples // 2
        for _ in range(n_noisy_samples):
            available_patterns = [
                pattern for pattern in patterns
                if pattern_counts[pattern] < len(pattern_positions[pattern])
                and pattern_counts[pattern] < max_pattern_count
            ]
            if not available_patterns:
                raise ValueError("noise_ratio is infeasible while preserving the requested p.")
            min_pattern_count = min(pattern_counts[pattern] for pattern in available_patterns)
            least_used_patterns = [
                pattern for pattern in available_patterns if pattern_counts[pattern] == min_pattern_count
            ]
            selected_pattern = self.rng.choice(len(least_used_patterns))
            pattern_counts[least_used_patterns[selected_pattern]] += 1

        ordered_patterns = sorted(patterns, key=lambda pattern: -pattern_counts[pattern])
        selected_positions = []
        source_patterns = []
        for pattern in ordered_patterns:
            count = pattern_counts[pattern]
            if count:
                selected_positions.extend(self.rng.choice(pattern_positions[pattern], size=count, replace=False))
                source_patterns.extend([pattern] * count)

        rotation = max(pattern_counts.values())
        target_patterns = source_patterns[rotation:] + source_patterns[:rotation]
        for position, pattern in zip(selected_positions, target_patterns):
            mask.iloc[position] = np.asarray(pattern, dtype=int)

        return mask


    def _sample_mnar_patterns(self, n_patterns):
        missing_counts, probabilities = self._mnar_pattern_distribution()
        used_patterns = {int(count): set() for count in missing_counts}
        patterns = []
        for _ in range(n_patterns):
            available_counts = [
                int(count) for count, probability in zip(missing_counts, probabilities)
                if probability > 0
                and len(used_patterns[int(count)]) < math.comb(self.n_mods, int(count))
            ]
            if not available_counts:
                raise ValueError("weights do not support enough distinct missingness patterns.")
            available_probabilities = np.array([
                probabilities[np.flatnonzero(missing_counts == count)[0]] for count in available_counts
            ])
            available_probabilities /= available_probabilities.sum()
            missing_count = int(self.rng.choice(available_counts, p=available_probabilities))

            while True:
                missing_modalities = self.rng.choice(self.n_mods, size=missing_count, replace=False)
                pattern = np.ones(self.n_mods, dtype=bool)
                pattern[missing_modalities] = False
                pattern_key = tuple(pattern)
                if pattern_key not in used_patterns[missing_count]:
                    used_patterns[missing_count].add(pattern_key)
                    patterns.append(pattern)
                    break
        return patterns


    def _pm_mask(self, sample_names):
        pseudo_observed_mod_indicator = pd.DataFrame(np.ones((len(sample_names), self.n_mods)), index=sample_names)
        common_samples = pd.Series(sample_names, index=sample_names).sample(frac=1 - self.p, replace=False,
                                                                            random_state=self.random_state).index
        idxs_to_remove = sample_names.difference(common_samples)
        n_incomplete_modalities = self.rng.choice(np.arange(1, self.n_mods), size=1)[0]
        if (self.n_mods == 2) or (n_incomplete_modalities == 1):
            col = self.rng.choice(self.n_mods)
            pseudo_observed_mod_indicator.loc[idxs_to_remove, col] = 0
        else:
            mask = self.rng.choice(2, size=(len(idxs_to_remove), n_incomplete_modalities))
            mask = pd.DataFrame(mask, index=idxs_to_remove,
                                columns=self.rng.choice(self.n_mods, size=n_incomplete_modalities, replace=False))
            samples_to_fix = mask.nunique(axis=1).eq(1)
            if samples_to_fix.any():
                samples_to_fix = samples_to_fix[samples_to_fix]
                mods_to_fix = self.rng.choice(mask.columns, size=len(samples_to_fix))
                for mod_idx in np.unique(mods_to_fix):
                    samples = mods_to_fix == mod_idx
                    samples = samples_to_fix[samples].index
                    mask.loc[samples, mod_idx] = np.invert(mask.loc[samples, mod_idx].astype(bool)).astype(int)
            pseudo_observed_mod_indicator.loc[idxs_to_remove, mask.columns] = mask.astype(int)
        return pseudo_observed_mod_indicator
