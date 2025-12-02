import copy

from datasets import load_dataset
from sklearn.preprocessing import KBinsDiscretizer

import datati
from datati.dataset import Dataset
from datati.models.binners import BinsModeler
from datati.models.binary import OneHotModeler, BinaryModeler
from datati.models.target import BinaryTargetModeler

d_datasets = load_dataset("mstz/adult", "income")["train"]
d = datati.dataset.Dataset.create(
    "mstz/adult",
    load_from="huggingface",
    config="income",
    target_feature="over_threshold"
)

binner = BinsModeler(binner=KBinsDiscretizer(n_bins=5, encode="ordinal"))
onehoter = OneHotModeler()
binarizer = BinaryModeler(bins_modeler=binner)
targeter = BinaryTargetModeler()

binned_d = binner.process(d, exclude_target_feature=True)
onehot_d = onehoter.process(d, exclude_target_feature=True, encode_integers=False, encode_as="int")
binary_d = binarizer.process(d)
target_d = targeter.process(d, encode_boolean_features=True)


d1 = copy.copy(d)
d2 = copy.deepcopy(d)

res1 = d1.select([0, 10, 234])
res_3 = d_datasets.filter(lambda x: x["age"] > 30).to_pandas()
res2 = d1.filter(lambda x: x["age"] > 30)
res_4 = d_datasets.select([0, 10, 234]).to_pandas()

print(d.sort(["age"]))
print(d.head())
print(d.tail())

print("done")

openml_datasets = [
    46913,
    46921,
    46906,
    46954,
    46918,
    46941,
    46917,
    46952,
    46931,
    46963,
    46927,
    46904,
    46907,
    46980,
    46938,
    46940,
    46930,
    46956,
    46958,
    46912,
    46933,
    46960,
    46915,
    46953,
    46950,
    46964,
    46962,
    46969,
    46916,
    46911,
    46932,
    46979,
    46924,
    46947,
    46937,
    46942,
    46935,
    46934,
    46961,
    46919,
    46905,
    46910,
    46928,
    46949,
    46939,
    46923,
    46922,
    46908,
    46955,
    46920,
    46929
]

ds = [
    Dataset.create(
        load_from="openml",
        config=dataset_id,
        force_feature_cast=False,
    )
    for dataset_id in openml_datasets
]

pass