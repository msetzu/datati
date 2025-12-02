import datasets

from datati.dataset import Dataset
from datati.models.numeric import UnivariateNumericModeler


class BinsModeler(UnivariateNumericModeler):
    """Transform the given dataset by binning its numeric features.

    Attributes:
        encoders (dict): Dictionary feature => Binner
    """
    def __init__(self, binner, cast_to_str: bool = True):
        """
        Args:
            binner: Base Binner following the sklearn fit and transform interface. A copy of such binner will be fit
                    on each feature to bin. A dictionary `feature => binner` can also be used.
            cast_to_str: If `True`, convert each binned feature to string after binning. Defaults to `True`.
        """
        super(BinsModeler, self).__init__(binner)

        self.cast_to_str = cast_to_str

    def process(self, dataset: Dataset, **kwargs) -> Dataset:
        """
        Args:
            dataset: The dataset to process.
            **kwargs: Keyword arguments.

        Returns:
            The processed dataset.
        """
        dataset_copy = super().process(dataset, **kwargs)

        # bins converted to string
        if self.cast_to_str:
            for feature in self.encoders.keys():
                dataset_copy = dataset_copy.cast_column(feature, datasets.Value("string"))

        return dataset_copy
