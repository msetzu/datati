import copy
import os.path

import openml.exceptions
from datasets import load_dataset
from sklearn.preprocessing import KBinsDiscretizer

import datati
from datati.dataset import Dataset
from datati.models.binners import BinsModeler
from datati.models.binary import OneHotModeler, BinaryModeler
from datati.models.target import BinaryTargetModeler

# d_datasets = load_dataset("mstz/adult", "income")["train"]
# d = datati.dataset.Dataset.create(
#     "mstz/adult",
#     load_from="huggingface",
#     config="income",
#     target_feature="over_threshold"
# )
#
# binner = BinsModeler(binner=KBinsDiscretizer(n_bins=5, encode="ordinal"))
# onehoter = OneHotModeler()
# binarizer = BinaryModeler(bins_modeler=binner)
# targeter = BinaryTargetModeler()
#
# binned_d = binner.process(d, exclude_target_feature=True)
# onehot_d = onehoter.process(d, exclude_target_feature=True, encode_integers=False, encode_as="int")
# binary_d = binarizer.process(d)
# target_d = targeter.process(d, encode_boolean_features=True)
#
#
# d1 = copy.copy(d)
# d2 = copy.deepcopy(d)
#
# res1 = d1.select([0, 10, 234])
# res_3 = d_datasets.filter(lambda x: x["age"] > 30).to_pandas()
# res2 = d1.filter(lambda x: x["age"] > 30)
# res_4 = d_datasets.select([0, 10, 234]).to_pandas()
#
# print(d.sort(["age"]))
# print(d.head())
# print(d.tail())
#
# print("done")

openml_datasets = [
    3,
    4,
    5,
    6,
    7,
    9,
    10,
    11,
    12,
    14,
    15,
    16,
    18,
    22,
    23,
    24,
    25,
    27,
    28,
    29,
    30,
    31,
    32,
    35,
    37,
    39,
    40,
    41,
    42,
    43,
    45,
    47,
    48,
    49,
    50,
    53,
    54,
    59,
    219,
    2068,
    2074,
    2076,
    2079,
    2280,
    2285,
    2867,
    3021,
    3022,
    3481,
    3485,
    # 3510,
    # 3512,
    # 3540,
    # 3543,
    # 3549,
    # 3560,
    # 3561,
    # 3566,
    # 3567,
    # 3573,
    # 3602,
    # 3620,
    # 3647,
    # 3686,
    # 3711,
    # 3731,
    # 3735,
    # 3739,
    # 3748,
    # 3779,
    # 3797,
    # 3889,
    # 3891,
    # 3896,
    # 3897,
    # 3902,
    # 3903,
    # 3904,
    # 3913,
    # 3917,
    # 3918,
    # 3950,
    # 3952,
    # 3953,
    # 3954,
    4729,
    4774,
    4828,
    4850,
    4883,
    5012,
    5040,
    5514,
    7592,
    7593,
    9890,
    9892,
    9910,
    9945,
    9946,
    9952,
    9956,
    9957,
    9960,
    9964,
    9965,
    9971,
    9974,
    9976,
    9977,
    9978,
    9979,
    9981,
    9984,
    9985,
    9986,
    9987,
    10089,
    10093,
    10101,
    12732,
    14951,
    14952,
    14954,
    14964,
    14965,
    14967,
    14969,
    14970,
    34539,
    46904,
    46905,
    46906,
    46907,
    46908,
    46910,
    46911,
    46912,
    46913,
    46915,
    46916,
    46917,
    46918,
    46919,
    46920,
    46921,
    46922,
    46923,
    46924,
    46927,
    46928,
    46929,
    46930,
    46931,
    46932,
    46933,
    46934,
    46935,
    46937,
    46938,
    46939,
    46940,
    46941,
    46942,
    46947,
    46949,
    46950,
    46952,
    46953,
    46954,
    46955,
    46956,
    46958,
    46960,
    46961,
    46962,
    46963,
    46964,
    46969,
    46979,
    46980,
    52948,
    125920,
    125921,
    125922,
    145793,
    145799,
    145847,
    145977,
    145984,
    146024,
    146032,
    146047,
    146063,
    146065,
    146192,
    146195,
    146206,
    146210,
    146212,
    146606,
    146607,
    146800,
    146817,
    146818,
    146819,
    146820,
    146821,
    146822,
    146824,
    146825,
    167119,
    167120,
    167121,
    167124,
    167125,
    167140,
    167141,
    167211,
    168329,
    168330,
    168331,
    168332,
    168335,
    168337,
    168338,
    168340,
    168868,
    168908,
    168909,
    168910,
    168911,
    168912,
    189354,
    189355,
    189356,
    190408,
    190410,
    190418,
    190420,
    359942,
    360948,
    360966,
    361002,
    361003,
    361089
]


for dataset_id in openml_datasets:
    print(dataset_id)
    try:
        # skip already done
        if os.path.exists(f"results/{dataset_id}.success")\
            or os.path.exists(f"results/{dataset_id}.OpenMLServerNoResult.error") \
            or os.path.exists(f"results/{dataset_id}.OpenMLPrivateDatasetError.error"):
            continue

        onehoter = OneHotModeler(
            encode_as="int",
            encode_booleans=True,
            encode_integers=False
        )
        d = Dataset.create(
            load_from="openml",
            config=dataset_id,
            force_feature_cast=False,
        )
        d = onehoter.process(d, exclude_target_feature=True)
        with open(f"results/{dataset_id}.success", "w") as log:
            log.write("")
    except openml.exceptions.OpenMLServerNoResult as e:
        with open(f"results/{dataset_id}.OpenMLServerNoResult.error", "w") as log:
            log.write(str(e))
    except openml.exceptions.OpenMLPrivateDatasetError as e:
        with open(f"results/{dataset_id}.OpenMLPrivateDatasetError.error", "w") as log:
            log.write(str(e))

