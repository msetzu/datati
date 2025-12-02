import copy
from functools import partial
from typing import Dict, Optional

import datasets
from sklearn.preprocessing import TargetEncoder

from datati.dataset import Dataset
from datati.models import Modeler


class BinaryTargetModeler(Modeler):
    """Transform the given dataset by target encoding its categorical features. Applied to binary classes only.
    See MultiTargetModeler for more 3+ classes.

    Attributes:
        encoders: The trained target encoders
    """
    def __init__(self, encoders: Optional[TargetEncoder | Dict[str, TargetEncoder]] = None):
        super().__init__()
        self.encoders = TargetEncoder() if encoders is None else encoders

    def filter_features(self, dataset: Dataset, **kwargs) -> list[str]:
        features_of_interest = self.categorical_features(
            dataset,
            exclude_target_feature=kwargs.get("exclude_target_feature",True)
        )
        features_of_interest += self.string_features(
            dataset,
            exclude_target_feature=kwargs.get("exclude_target_feature", True)
        )
        if kwargs.get("encode_boolean_features", True):
            boolean_features = self.boolean_features(
                dataset,
                exclude_target_feature=kwargs.get("exclude_target_feature", True)
            )
            # need hard cast because datasets would force back the target encoding into boolean even with try_original_type
            for feature in boolean_features:
                dataset = dataset.cast_column(feature, datasets.Value("float"))
            features_of_interest += boolean_features

        if kwargs.get("exclude_target_feature", True) and dataset.target_feature in features_of_interest:
            features_of_interest.remove(dataset.target_feature)

        return features_of_interest


    def process(self, dataset: Dataset, **kwargs) -> Dataset:
        """Adapt the given `dataset` to be fed to the model of choice.

        Args:
            dataset: The dataset to process.

        Returns:
            The processed dataset.
        """
        def apply_encoding(instance, encoders) -> Dataset:
            for feature, encoder in encoders.items():
                instance[feature] = encoder.transform([[instance[feature]]])[0][0]

            return instance

        dataset_copy = copy.deepcopy(dataset)
        features_of_interest = self.filter_features(dataset_copy, **kwargs)

        if not isinstance(self.encoders, dict):
            self.encoders = { feature: copy.deepcopy(self.encoders) for feature in features_of_interest }
        for feature in features_of_interest:
            self.encoders[feature].fit(dataset_copy.to_pandas()[[feature]].values, dataset_copy.to_pandas()[dataset.target_feature].values)

        map_function = partial(apply_encoding, encoders=self.encoders)
        # automatically casts back to bool for booleans, try_original_type to fix
        dataset_copy = dataset_copy.map(map_function, try_original_type=False)

        return dataset_copy
