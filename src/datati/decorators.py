import datasets
import datati

_NOTIMPLEMENTED_TRANSFORMATIONS = ()


def copy_dataset_metadata(function):
    """Copies dataset metadata after function application  """
    def copy_machine(self, *args, **kwargs):
        transformed_dataset = function(self, *args, **kwargs)
        transformed_dataset.copy_metadata_from(self)

        return transformed_dataset

    return copy_machine


def apply_datasets_transformation(function):
    """Applies transformation from the datasets library, then maps back to a datati.Dataset."""
    def apply_transformation(self, *args, **kwargs):
        transformation = getattr(datasets.Dataset, function.__name__)(self, *args, **kwargs).to_pandas()
        transformed_dataset = datati.dataset.Dataset.create(transformation)

        return transformed_dataset

    return apply_transformation
