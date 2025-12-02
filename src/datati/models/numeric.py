import copy
from functools import partial

from datati.dataset import Dataset
from datati.models import Modeler, apply_single_feature_encoders


class UnivariateNumericModeler(Modeler):
    """Applies a single-feature encoder to numeric features. The encoders should support the sklearn
    fit and transform methods.

    Attributes:
        encoders: (dict) Dictionary feature => transforming function
    """
    def __init__(self, encoder):
        super().__init__()
        self.encoders = encoder

    def filter_features(self, dataset: Dataset, **kwargs) -> list[str]:
        return self.numeric_features(
            dataset,
            exclude_target_feature=kwargs.get("exclude_target_feature", True)
        )

    def process(self, dataset: Dataset, **kwargs) -> Dataset:
        """Apply the encoders to the numeric features of the given dataset.
        Args:
            dataset: The dataset to process.
            **kwargs: Keyword arguments.

        Returns:
            The processed dataset.
        """
        dataset_copy = copy.deepcopy(dataset)

        # filter in numeric features
        features_of_interest = self.filter_features(dataset_copy, **kwargs)
        if not isinstance(self.encoders, dict):
            self.encoders = { feature: copy.deepcopy(self.encoders) for feature in features_of_interest }

        # apply transformation
        for feature in features_of_interest:
            self.encoders[feature].fit(dataset_copy.to_pandas()[[feature]].values)

        map_function = partial(apply_single_feature_encoders, encoders=self.encoders)
        dataset_copy = dataset_copy.map(map_function)

        return dataset_copy
