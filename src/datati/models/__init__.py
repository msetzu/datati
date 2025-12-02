"""Model the given dataset for the desired model of choice by transforming its features."""

from abc import abstractmethod, ABC

import datati.dataset
from datati.dataset import Dataset


class Modeler(ABC):
    """Process the given dataset for the model of choice."""
    def __init__(self):
        pass

    @abstractmethod
    def filter_features(self, dataset: Dataset, **kwargs) -> list[str]:
        """What features does the modeler apply to?"""
        pass

    def features_by_type(self, dataset: Dataset, feature_type: str, exclude_target_feature: bool = True) -> list[str]:
        """Return a list of the numeric features of the given dataset."""
        match feature_type:
            # used to identify bins
            case "integer":
                subtypes_indicators = datati.dataset._PA_INTEGER_TYPE_INDICATORS
            case "numerical":
                subtypes_indicators = datati.dataset._PA_NUMERIC_TYPE_INDICATORS
            case "boolean":
                subtypes_indicators = datati.dataset._PA_BOOLEAN_TYPE_INDICATORS
            case "string":
                subtypes_indicators = datati.dataset._PA_STRING_TYPE_INDICATORS
            case "categorical":
                subtypes_indicators = datati.dataset._PA_CATEGORY_TYPE_INDICATORS
            case _:
                raise ValueError(f"Unknown feature type {feature_type}")

        if exclude_target_feature:
            return [
                feature for feature in dataset.features
                if any([
                    is_subtype(dataset.features[feature].pa_type)
                    for is_subtype in subtypes_indicators
                ]) and feature != dataset.target_feature
            ]
        else:
            return [
                feature for feature in dataset.features
                if any([
                    is_subtype(dataset.features[feature].pa_type)
                    for is_subtype in subtypes_indicators
                ])
            ]


    def string_features(self, dataset: Dataset, exclude_target_feature: bool = True) -> list[str]:
        """Return a list of the numeric features of the given dataset."""
        return self.features_by_type(dataset, "string", exclude_target_feature=exclude_target_feature)

    def numeric_features(self, dataset: Dataset, exclude_target_feature: bool = True) -> list[str]:
        """Return a list of the numeric features of the given dataset."""
        return self.features_by_type(dataset, "numerical", exclude_target_feature=exclude_target_feature)

    def boolean_features(self, dataset: Dataset, exclude_target_feature: bool = True) -> list[str]:
        """Return a list of the numeric features of the given dataset."""
        return self.features_by_type(dataset, "boolean", exclude_target_feature=exclude_target_feature)

    def categorical_features(self, dataset: Dataset, exclude_target_feature: bool = True) -> list[str]:
        """Return a list of the numeric features of the given dataset."""
        return self.features_by_type(dataset, "categorical", exclude_target_feature=exclude_target_feature)

    def integer_features(self, dataset: Dataset, exclude_target_feature: bool = True) -> list[str]:
        return self.features_by_type(dataset, "integer", exclude_target_feature=exclude_target_feature)

    @abstractmethod
    def process(self, dataset: Dataset, **kwargs) -> Dataset:
        """Adapt the given `dataset` to be fed to the model of choice.

        Args:
            dataset: The dataset to process.
            **kwargs: Keyword arguments.

        Returns:
            The processed dataset.
        """
        pass

def apply_single_feature_encoders(instance, encoders: dict) -> Dataset:
    for feature, encoders in encoders.items():
        instance[feature] = encoders.transform([[instance[feature]]])[0][0]

    return instance