"""Model the given dataset in a binary format by mapping all features to a 0-1 domain."""
import copy
from functools import partial
from typing import Any

from sklearn.preprocessing import OneHotEncoder

from datati.dataset import Dataset
from datati.models import Modeler
from datati.models.binners import BinsModeler
from datati.models.numeric import UnivariateNumericModeler
from datati.pipeline import Pipeline


class OneHotModeler(UnivariateNumericModeler):
    """Transform the given dataset by one-hot encoding the categorical features..

    Attributes:
        encoders: The encoders for each feature, as a dictionary `feature => encoder`.
        encode_integers (bool): Encode integers as well?
        encode_booleans (bool): Encode booleans as well?
        separator (str): Separator between feature name and feature value in the names of generated features.
        encode_as (str): Type of generated features.
    """
    def __init__(self,
                 encode_integers: bool = False,
                 encode_booleans: bool = True,
                 separator: str = "_ONEHOT_",
                 encode_as: str = "int"
    ):
        super(OneHotModeler, self).__init__(encoder=OneHotEncoder())

        self.encode_integers = encode_integers
        self.encode_booleans = encode_booleans
        self.separator = separator
        self.encode_as = encode_as

    def process(self, dataset: Dataset,  **kwargs) -> Dataset:
        """Convert features into one-hot encoding. Other than categorical features, can also encode integers
        (encode_integers ) and booleans (encode_booleans).

        Args:
            dataset: The dataset to process.
            **kwargs: Keyword arguments.

        Returns:
            The processed dataset.
        """
        def apply_encoding(instance, encoders: dict, features_order: list[str],
                           separator: str = "_ONEHOT_", encode_as: str = "int") -> dict[str, Any]:
            for feature, encoder in encoders.items():
                encoding = encoder.transform([[instance[feature]]])
                match encode_as:
                    case "int":
                        encoding = encoding.astype(int)
                    case "bool":
                        encoding = encoding.astype(bool)
                    case "str":
                        encoding = encoding.astype(str)
                    case _:
                        raise ValueError(f"Unknown encode_as type: {encode_as}")

                encoded_feature_names = [f"{feature}{separator}{encoded_category}"
                                         for encoded_category in encoder.categories_[0]]
                for i, encoded_feature_name in enumerate(encoded_feature_names):
                    instance[encoded_feature_name] = encoding[0][i]


            return {
                feature: instance[feature]
                for feature in features_order if feature not in encoders.keys()
            }


        dataset_copy = copy.deepcopy(dataset)
        features_of_interest = self.categorical_features(dataset_copy,
                                                         exclude_target_feature=kwargs.get("exclude_target_feature", True))
        features_of_interest += self.string_features(dataset_copy,
                                                     exclude_target_feature=kwargs.get("exclude_target_feature", True))
        if self.encode_booleans:
            features_of_interest += self.boolean_features(dataset_copy,
                                                          exclude_target_feature=kwargs.get("exclude_target_feature", True))
        if self.encode_integers:
            features_of_interest += self.integer_features(dataset_copy,
                                                          exclude_target_feature=kwargs.get("exclude_target_feature", True))
        self.encoders = {feature: OneHotEncoder(sparse_output=False) for feature in features_of_interest}

        # fit encoders
        for feature in features_of_interest:
            self.encoders[feature].fit(dataset_copy.to_pandas()[[feature]].values)

        # compute final feature ordering to preserve it
        final_feature_list = list()
        for feature in dataset.features:
            if feature in features_of_interest:
                final_feature_list += [f"{feature}{self.separator}{encoded_category}"
                                       for encoded_category in self.encoders[feature].categories_[0]]
            else:
                final_feature_list += [feature]

        map_function = partial(apply_encoding, encoders=self.encoders,
                               features_order=final_feature_list, separator=self.separator, encode_as=self.encode_as)
        dataset_copy = dataset_copy.map(map_function, remove_columns=list(self.encoders.keys()))

        return dataset_copy


class BinaryModeler(Modeler):
    """Encode dataset in a binary format.

    Attributes:
        bins_modeler (BinsModeler): Binning modeler mapping the original dataset to a binned format.
        onehot_modeler (OneHotModeler): One-hot encoding modeler mapping the binned dataset to a binary format.
    """
    def __init__(self, bins_modeler: BinsModeler):
        """
        Args:
            bins_modeler: Binning modeler mapping the original dataset to a binned format.
        """
        super(BinaryModeler, self).__init__()
        self.bins_modeler = bins_modeler
        self.onehot_modeler = OneHotModeler()


    def filter_features(self, dataset: Dataset, **kwargs) -> list[str]:
        pass


    def process(self, dataset: Dataset, **kwargs) -> Dataset:
        result = Pipeline(
            self.bins_modeler,
            self.onehot_modeler
        )(dataset, **kwargs)

        return result
