from __future__ import annotations
import warnings

import datasets
import datati
import numpy as np
import openml
import pyarrow
from tqdm import tqdm

from datati.decorators import copy_dataset_metadata, apply_datasets_transformation

warnings.simplefilter(action="ignore", category=UserWarning)

import copy
import pathlib
from typing import Optional, Dict, TypeVar, Union, Sequence, Iterable, Callable

import pandas

from datasets import load_dataset as load_huggingface_dataset, Features
from pandas._typing import IgnoreRaise

T = TypeVar("T")
S = TypeVar("S")


#######################################
### Type categories ################### 
#######################################

### PyArrow: defined through type functions
# unsupported: will be removed
_PA_UNSUPPORTED_TYPE_INDICATORS = [
    # list
    pyarrow.types.is_binary,
    pyarrow.types.is_binary_view,
    pyarrow.types.is_large_binary,
    pyarrow.types.is_fixed_size_binary,
]

_PA_CATEGORY_TYPE_INDICATORS = [
    pyarrow.types.is_dictionary,
    pyarrow.types.is_list,
    pyarrow.types.is_large_list,
    pyarrow.types.is_fixed_size_list,
]

_PA_STRING_TYPE_INDICATORS = [
    # string
    pyarrow.types.is_large_unicode,
    pyarrow.types.is_large_string,
    pyarrow.types.is_string_view,
    pyarrow.types.is_string
]

_PA_NUMERIC_TYPE_INDICATORS = [
    # integer
    pyarrow.types.is_integer,
    # floating point
    pyarrow.types.is_floating,
    pyarrow.types.is_decimal,
]

_PA_INTEGER_TYPE_INDICATORS = [
    pyarrow.types.is_integer,
]

_PA_BOOLEAN_TYPE_INDICATORS = [
    pyarrow.types.is_boolean,
]

_PA_DATE_TYPE_INDICATORS = [
    pyarrow.types.is_date,
]



class Dataset(datasets.Dataset):
    """Dataset class.

    Attributes:
        one_hot_encoding_dictionary: Encoding dictionary for one-hot variables.
        bins_encoding_dictionary: Encoding dictionary for binned variables.
        target_encoding_dictionary: Encoding dictionary for target variables.
        target_feature: The target feature of this dataset.
    """
    def __init__(self, data: pyarrow.dataset.Dataset, target_feature: Optional[str] = None):
        """Create a Dataset. Do NOT invoke this method directly. Use Dataset.create instead."""
        super().__init__(data.data.table)  # from pyarrow Dataset to datati.Dataset

        self.target_feature = target_feature
        self.one_hot_encoding_dictionary = dict()
        self.bins_encoding_dictionary = dict()
        self.target_encoding_dictionary = dict()

    @staticmethod
    def cast_to_base_types(d: pyarrow.dataset.Dataset | datasets.Dataset) -> pyarrow.dataset.Dataset:
        """Casts to base types."""
        if isinstance(d, pyarrow.dataset.Dataset):
            base_dataset = d
        elif isinstance(d, datasets.Dataset):
            base_dataset = d.with_format("arrow")
        else:
            raise ValueError(f"Invalid type: {type(d)}")

        cast_d = base_dataset
        cast_features = base_dataset.features.copy()
        for feature in tqdm(cast_features):
            # convert categorical
            if any([is_category(d.features[feature].pa_type) for is_category in _PA_STRING_TYPE_INDICATORS]):
                cast_d = cast_d.cast_column(feature, datasets.Value("string"))

            # convert boolean
            elif any([is_bool(d.features[feature].pa_type) for is_bool in _PA_BOOLEAN_TYPE_INDICATORS]):
                cast_d = cast_d.cast_column(feature, datasets.Value("bool"))

        return cast_d

    def __eq__(self, other):
        if not isinstance(other, Dataset):
            return False
        return len(self) == len(other) \
            and all(self.iloc[i] == other.iloc[i] for i in range(len(self)))

    def __hash__(self):
        return hash(str(self.to_pandas()))

    @copy_dataset_metadata
    def __copy__(self, **kwargs) -> Dataset:
        datasets_copy = copy.copy(self.to_pandas())
        base_copy = datati.dataset.Dataset.create(
            datasets_copy,
            target_feature=self.target_feature,
            load_from=None
        )

        return base_copy

    @copy_dataset_metadata
    def __deepcopy__(self, memodict=None) -> Dataset:
        datasets_deepcopy = copy.deepcopy(self.to_pandas())
        base_deepcopy = datati.dataset.Dataset.create(
            datasets_deepcopy,
            target_feature=self.target_feature,
        )

        return base_deepcopy

    ################
    ## Conversion ##
    ################
    def to_pandas(self, batch_size: Optional[int] = None, batched: bool = False):
        return super().to_pandas(batch_size, batched)

    ###########
    ## Types ##
    ###########
    def copy_metadata_from(self, dataset: Dataset) -> Dataset:
        """Copy metadata from the given dataset, modifying this dataset.

        Args:
            dataset: The dataset to copy metadata from.

        Returns:
            This dataset, with overwritten metadata.
        """
        self.bins_encoding_dictionary = copy.deepcopy(dataset.bins_encoding_dictionary)
        self.one_hot_encoding_dictionary = copy.deepcopy(dataset.one_hot_encoding_dictionary)
        self.target_encoding_dictionary = copy.deepcopy(dataset.target_encoding_dictionary)
        self.target_feature = copy.deepcopy(dataset.target_feature)

        return self

    @copy_dataset_metadata
    def astype(self, dtype, copy: bool = True, errors: IgnoreRaise = "raise") -> Dataset:
        return datati.dataset.Dataset.create(
            self.to_pandas().astype(dtype, copy=copy, errors=errors),
            load_from=None
        )

    ################
    ## Override ##
    ################
    def train_test_split(
            self,
            test_size: float | int | None = None,
            train_size: float | int | None = None,
            shuffle: bool = True,
            stratify_by_column: Optional[str] = None,
            seed: Optional[int] = None,
            generator: Optional[np.random.Generator] = None,
            keep_in_memory: bool = False,
            load_from_cache_file: Optional[bool] = None,
            train_indices_cache_file_name: Optional[str] = None,
            test_indices_cache_file_name: Optional[str] = None,
            writer_batch_size: Optional[int] = 1000,
            train_new_fingerprint: Optional[str] = None,
            test_new_fingerprint: Optional[str] = None,
    ) -> pyarrow.dataset.dataset_dict.DatasetDict:
        """Split this dataset into two, possibly stratifying with a set of given features.

        Args:
             test_size (`Union[float, int, None]`, *optional*):
                Size of the test split
                If `float`, should be between `0.0` and `1.0` and represent the proportion of the dataset to include in the test split.
                If `int`, represents the absolute number of test samples.
                If `None`, the value is set to the complement of the train size.
                If `train_size` is also `None`, it will be set to `0.25`.
            train_size (`Union[float, int, None]`, *optional*):
                Size of the train split
                If `float`, should be between `0.0` and `1.0` and represent the proportion of the dataset to include in the train split.
                If `int`, represents the absolute number of train samples.
                If `None`, the value is automatically set to the complement of the test size.
            shuffle (`bool`, *optional*, defaults to `True`):
                Whether or not to shuffle the data before splitting.
            stratify_by_column (`str`, *optional*, defaults to `None`):
                The column name of labels to be used to perform stratified split of data.
            seed (`int`, *optional*):
                A seed to initialize the default BitGenerator if `generator=None`.
                If `None`, then fresh, unpredictable entropy will be pulled from the OS.
                If an `int` or `array_like[ints]` is passed, then it will be passed to SeedSequence to derive the initial BitGenerator state.
            generator (`numpy.random.Generator`, *optional*):
                Numpy random Generator to use to compute the permutation of the dataset rows.
                If `generator=None` (default), uses `np.random.default_rng` (the default BitGenerator (PCG64) of NumPy).
            keep_in_memory (`bool`, defaults to `False`):
                Keep the splits indices in memory instead of writing it to a cache file.
            load_from_cache_file (`Optional[bool]`, defaults to `True` if caching is enabled):
                If a cache file storing the splits indices
                can be identified, use it instead of recomputing.
            train_cache_file_name (`str`, *optional*):
                Provide the name of a path for the cache file. It is used to store the
                train split indices instead of the automatically generated cache file name.
            test_cache_file_name (`str`, *optional*):
                Provide the name of a path for the cache file. It is used to store the
                test split indices instead of the automatically generated cache file name.
            writer_batch_size (`int`, defaults to `1000`):
                Number of rows per write operation for the cache file writer.
                This value is a good trade-off between memory usage during the processing, and processing speed.
                Higher value makes the processing do fewer lookups, lower value consume less temporary memory while running `map`.
            train_new_fingerprint (`str`, *optional*, defaults to `None`):
                The new fingerprint of the train set after transform.
                If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments
            test_new_fingerprint (`str`, *optional*, defaults to `None`):
                The new fingerprint of the test set after transform.
                If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments


        Returns:
            Indexes of each split.
        """
        train_split, test_split = super().train_test_split(
            test_size = test_size,
            train_size = train_size,
            shuffle = shuffle,
            stratify_by_column = stratify_by_column,
            seed = seed,
            generator = generator,
            keep_in_memory = keep_in_memory,
            load_from_cache_file = load_from_cache_file,
            train_indices_cache_file_name = train_indices_cache_file_name,
            test_indices_cache_file_name = test_indices_cache_file_name,
            writer_batch_size = writer_batch_size,
            train_new_fingerprint = train_new_fingerprint,
            test_new_fingerprint = test_new_fingerprint,
        )

        train_dataset = datati.dataset.Dataset.create(train_split)
        test_dataset = datati.dataset.Dataset.create(test_split)
        train_dataset.copy_metadata_from(self)
        test_dataset.copy_metadata_from(self)

        return train_dataset, test_dataset

    @copy_dataset_metadata
    def sort(
            self,
            column_names: Union[str, Sequence[str]],
            reverse: Union[bool, Sequence[bool]] = False,
            null_placement: str = "at_end",
            keep_in_memory: bool = False,
            load_from_cache_file: Optional[bool] = None,
            indices_cache_file_name: Optional[str] = None,
            writer_batch_size: Optional[int] = 1000,
            new_fingerprint: Optional[str] = None,
    ) -> "Dataset":
        """Create a new dataset sorted according to a single or multiple columns.

        Args:
            column_names (`Union[str, Sequence[str]]`):
                Column name(s) to sort by.
            reverse (`Union[bool, Sequence[bool]]`, defaults to `False`):
                If `True`, sort by descending order rather than ascending. If a single bool is provided,
                the value is applied to the sorting of all column names. Otherwise a list of bools with the
                same length and order as column_names must be provided.
            null_placement (`str`, defaults to `at_end`):
                Put `None` values at the beginning if `at_start` or `first` or at the end if `at_end` or `last`

                <Added version="1.14.2"/>
            keep_in_memory (`bool`, defaults to `False`):
                Keep the sorted indices in memory instead of writing it to a cache file.
            load_from_cache_file (`Optional[bool]`, defaults to `True` if caching is enabled):
                If a cache file storing the sorted indices
                can be identified, use it instead of recomputing.
            indices_cache_file_name (`str`, *optional*, defaults to `None`):
                Provide the name of a path for the cache file. It is used to store the
                sorted indices instead of the automatically generated cache file name.
            writer_batch_size (`int`, defaults to `1000`):
                Number of rows per write operation for the cache file writer.
                Higher value gives smaller cache files, lower value consume less temporary memory.
            new_fingerprint (`str`, *optional*, defaults to `None`):
                The new fingerprint of the dataset after transform.
                If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments
        """
        sorted = super().sort(
            column_names = column_names,
            reverse = reverse,
            null_placement = null_placement,
            keep_in_memory = keep_in_memory,
            load_from_cache_file = load_from_cache_file,
            indices_cache_file_name = indices_cache_file_name,
            writer_batch_size = writer_batch_size,
            new_fingerprint = new_fingerprint,
        )

        return datati.dataset.Dataset.create(sorted.to_pandas())

    @copy_dataset_metadata
    def shuffle(
            self,
            seed: Optional[int] = None,
            generator: Optional[np.random.Generator] = None,
            keep_in_memory: bool = False,
            load_from_cache_file: Optional[bool] = None,
            indices_cache_file_name: Optional[str] = None,
            writer_batch_size: Optional[int] = 1000,
            new_fingerprint: Optional[str] = None,
    ) -> Dataset:
        """Create a new dataset shuffled according to a single or multiple columns.

        Currently shuffling uses numpy random generators.
        You can either supply a NumPy BitGenerator to use, or a seed to initiate NumPy's default random generator (PCG64).

        Shuffling takes the list of indices `[0:len(my_dataset)]` and shuffles it to create an indices mapping.
        However as soon as your [`Dataset`] has an indices mapping, the speed can become 10x slower.
        This is because there is an extra step to get the row index to read using the indices mapping, and most importantly, you aren't reading contiguous chunks of data anymore.
        To restore the speed, you'd need to rewrite the entire dataset on your disk again using [`Dataset.flatten_indices`], which removes the indices mapping.

         Args:
            seed (`int`, *optional*):
                A seed to initialize the default BitGenerator if `generator=None`.
                If `None`, then fresh, unpredictable entropy will be pulled from the OS.
                If an `int` or `array_like[ints]` is passed, then it will be passed to SeedSequence to derive the initial BitGenerator state.
            generator (`numpy.random.Generator`, *optional*):
                Numpy random Generator to use to compute the permutation of the dataset rows.
                If `generator=None` (default), uses `np.random.default_rng` (the default BitGenerator (PCG64) of NumPy).
            keep_in_memory (`bool`, default `False`):
                Keep the shuffled indices in memory instead of writing it to a cache file.
            load_from_cache_file (`Optional[bool]`, defaults to `True` if caching is enabled):
                If a cache file storing the shuffled indices
                can be identified, use it instead of recomputing.
            indices_cache_file_name (`str`, *optional*):
                Provide the name of a path for the cache file. It is used to store the
                shuffled indices instead of the automatically generated cache file name.
            writer_batch_size (`int`, defaults to `1000`):
                Number of rows per write operation for the cache file writer.
                This value is a good trade-off between memory usage during the processing, and processing speed.
                Higher value makes the processing do fewer lookups, lower value consume less temporary memory while running `map`.
            new_fingerprint (`str`, *optional*, defaults to `None`):
                The new fingerprint of the dataset after transform.
                If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments.
        """
        return datati.dataset.Dataset.create(
            super().shuffle(
                seed = seed,
                generator = generator,
                keep_in_memory = keep_in_memory,
                load_from_cache_file = load_from_cache_file,
                indices_cache_file_name = indices_cache_file_name,
                writer_batch_size = writer_batch_size,
                new_fingerprint = new_fingerprint,
            ).to_pandas()
        )

    @apply_datasets_transformation
    def select(
            self,
            indices: Iterable,
            keep_in_memory: bool = False,
            indices_cache_file_name: Optional[str] = None,
            writer_batch_size: Optional[int] = 1000,
            new_fingerprint: Optional[str] = None,
    ) -> Dataset:
        """Create a new dataset with rows selected following the list/array of indices.

        Args:
            indices (`range`, `list`, `iterable`, `ndarray` or `Series`):
                Range, list or 1D-array of integer indices for indexing.
                If the indices correspond to a contiguous range, the Arrow table is simply sliced.
                However passing a list of indices that are not contiguous creates indices mapping, which is much less efficient,
                but still faster than recreating an Arrow table made of the requested rows.
            keep_in_memory (`bool`, defaults to `False`):
                Keep the indices mapping in memory instead of writing it to a cache file.
            indices_cache_file_name (`str`, *optional*, defaults to `None`):
                Provide the name of a path for the cache file. It is used to store the
                indices mapping instead of the automatically generated cache file name.
            writer_batch_size (`int`, defaults to `1000`):
                Number of rows per write operation for the cache file writer.
                This value is a good trade-off between memory usage during the processing, and processing speed.
                Higher value makes the processing do fewer lookups, lower value consume less temporary memory while running `map`.
            new_fingerprint (`str`, *optional*, defaults to `None`):
                The new fingerprint of the dataset after transform.
                If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments.
        """
        pass

    ####################################################################################################################
    ### Selection ######################################################################################################
    ####################################################################################################################
    def head(self, n: int = 5):
        """Return first n rows of dataset. Creates a new Dataset with n rows.

                Args:
                    n: Number of rows to return. Defaults to 5.
                """
        return self.select(list(range(n)))

    def tail(self, n: int = 5):
        """Return last n rows of dataset. Creates a new Dataset with n rows.

                Args:
                    n: Number of rows to return. Defaults to 5.
                """
        return self.select(list(range(self.shape[0] - n, self.shape[0])))


    ####################################################################################################################
    ### Shaping ########################################################################################################
    ####################################################################################################################
    @copy_dataset_metadata
    @apply_datasets_transformation
    def flatten(self, new_fingerprint: Optional[str] = None, max_depth=16) -> Dataset:
        """Flatten the table.
            Each column with a struct type is flattened into one column per struct field.
            Other columns are left unchanged.

            Args:
                new_fingerprint (`str`, *optional*):
                    The new fingerprint of the dataset after transform.
                    If `None`, the new fingerprint is computed using a hash of the previous fingerprint, and the transform arguments.

            Returns:
                A copy of the dataset with flattened columns.
        """
        pass

    ####################################################################################################################
    ### Casting ########################################################################################################
    ####################################################################################################################
    @copy_dataset_metadata
    @apply_datasets_transformation
    def cast(
        self,
        features: Features,
        batch_size: Optional[int] = 1000,
        keep_in_memory: bool = False,
        load_from_cache_file: Optional[bool] = None,
        cache_file_name: Optional[str] = None,
        writer_batch_size: Optional[int] = 1000,
        num_proc: Optional[int] = None,
    ) -> Dataset:
        """ Cast the dataset to a new set of features.

        Args:
            features ([`Features`]):
                New features to cast the dataset to.
                The name of the fields in the features must match the current column names.
                The type of the data must also be convertible from one type to the other.
                For non-trivial conversion, e.g. `str` <-> `ClassLabel` you should use [`~datasets.Dataset.map`] to update the Dataset.
            batch_size (`int`, defaults to `1000`):
                Number of examples per batch provided to cast.
                If `batch_size <= 0` or `batch_size == None` then provide the full dataset as a single batch to cast.
            keep_in_memory (`bool`, defaults to `False`):
                Whether to copy the data in-memory.
            load_from_cache_file (`bool`, defaults to `True` if caching is enabled):
                If a cache file storing the current computation from `function`
                can be identified, use it instead of recomputing.
            cache_file_name (`str`, *optional*, defaults to `None`):
                Provide the name of a path for the cache file. It is used to store the
                results of the computation instead of the automatically generated cache file name.
            writer_batch_size (`int`, defaults to `1000`):
                Number of rows per write operation for the cache file writer.
                This value is a good trade-off between memory usage during the processing, and processing speed.
                Higher value makes the processing do fewer lookups, lower value consume less temporary memory while running [`~datasets.Dataset.map`].
            num_proc (`int`, *optional*, defaults to `None`):
                Number of processes for multiprocessing. By default it doesn't
                use multiprocessing.
        """
        pass

    ####################################################################################################################
    ### Mapping ########################################################################################################
    ####################################################################################################################
    @copy_dataset_metadata
    @apply_datasets_transformation
    def map(
        self,
        function: Optional[Callable] = None,
        with_indices: bool = False,
        with_rank: bool = False,
        input_columns: Optional[Union[str, list[str]]] = None,
        batched: bool = False,
        batch_size: Optional[int] = 1000,
        drop_last_batch: bool = False,
        remove_columns: Optional[Union[str, list[str]]] = None,
        keep_in_memory: bool = False,
        load_from_cache_file: Optional[bool] = None,
        cache_file_name: Optional[str] = None,
        writer_batch_size: Optional[int] = 1000,
        features: Optional[Features] = None,
        disable_nullable: bool = False,
        fn_kwargs: Optional[dict] = None,
        num_proc: Optional[int] = None,
        suffix_template: str = "_{rank:05d}_of_{num_proc:05d}",
        new_fingerprint: Optional[str] = None,
        desc: Optional[str] = None,
        try_original_type: Optional[bool] = True,
    ) -> Dataset:
        pass

    @staticmethod
    def create(
            data: Optional[pandas.DataFrame, datasets.Dataset, pathlib.Path] = None,
            load_from: Optional[str] = None,
            config: Optional[str | int] = None, split: Optional[str] = "train",
            target_feature: Optional[str] = None,
            loading_options: Optional[Dict] = None,
            force_feature_cast: bool = True,
    ) -> Dataset:
        """Create a Dataset.

        Args:
            data: Name or path of the dataset. Use the path for local datasets.
            load_from: None for given datasets, one of "huggingface" or "local" otherwise.
            config: Configuration, used for Huggingface datasets (load_from must be "huggingface"), or name/id for OpenML datasets (load_from must be "openml").
            split: Split, used for Huggingface datasets (load_from must be "huggingface").
            target_feature: Name of the target feature of the dataset, if any. None otherwise. Defaults to None.
            loading_options: Keyword arguments provided to pandas.read_X for loading. (load_from must be "local").
            force_feature_cast: Force casting to base features. May be slow on high dimensional datasets (>100 features). Defaults to True.
        """
        warnings.simplefilter(action="ignore", category=UserWarning)

        if load_from is not None:
            match load_from:
                case "huggingface":
                    d = load_huggingface_dataset(data, config)[split]
                    if force_feature_cast:
                        d = Dataset.cast_to_base_types(d.with_format("arrow"))

                case "openml":
                    openml_dataset = openml.datasets.get_dataset(config)
                    data, label, categorical_features_mask, _ = openml_dataset.get_data(
                        target = openml_dataset.default_target_attribute,
                        dataset_format="dataframe"
                    )
                    d = pandas.concat([data, label], axis="columns")
                    target_feature = d.columns[-1]
                    d = d.astype({
                        feature: "category"
                        for i, feature in enumerate(d.columns.tolist()[:-1]) if categorical_features_mask[i]
                    })
                    label_set = d[target_feature].unique().tolist()
                    labels = d[target_feature].values
                    d.drop(target_feature, axis="columns", inplace=True)
                    # todo: check for highly fragmented dataset
                    d[target_feature] = [label_set.index(x) for x in labels]
                    d = d.astype({
                        target_feature: "int"
                    })
                    # sparse datasets
                    if any([isinstance(dtype, pandas.SparseDtype) for dtype in d.dtypes]):
                        d = datasets.Dataset.from_pandas(pandas.DataFrame(d.values, columns=d.columns))
                    else:
                        d = datasets.Dataset.from_pandas(d)
                    # sometimes the class is given as other types, e.g., strings "yes"/"no"

                    if force_feature_cast:
                        d = Dataset.cast_to_base_types(d)

                case "local":
                    data_path = pathlib.Path(data)
                    loading_options = loading_options if loading_options is not None else dict()
                    match data_path.suffix[1:]:
                        case "csv":
                            d = pandas.read_csv(data, **loading_options).infer_objects()
                        case "json":
                            d = pandas.read_json(data, **loading_options).infer_objects()
                        case "parquet":
                            d = pandas.read_parquet(data, **loading_options).infer_objects()
                        case _:
                            raise ValueError(f"Only csv, json and parquet are currently supported.")

                    if force_feature_cast:
                        d = Dataset.cast_to_base_types(datasets.Dataset.from_pandas(d))

                case _:
                    raise ValueError(f"Only huggingface and local datasets are currently supported.")

        else:
            if isinstance(data, pandas.DataFrame):
                if force_feature_cast:
                    d = Dataset.cast_to_base_types(datasets.Dataset.from_pandas(data))
                else:
                    d = datasets.Dataset.from_pandas(data)

            elif isinstance(data, datasets.Dataset):
                if force_feature_cast:
                    d = Dataset.cast_to_base_types(data.with_format("arrow"))
                else:
                    d = data

            elif isinstance(data, pyarrow.Table):
                if force_feature_cast:
                    d = Dataset.cast_to_base_types(data)
                else:
                    d = data

            else:
                raise ValueError(f"Invalid type: {type(data)}")

        return Dataset(d, target_feature=target_feature)
