import numpy as np

from assetwright import skeleton
from assetwright.skinning import without_other_limbs


def row(**bones):
    weights = np.zeros(len(skeleton.NAMES))
    for name, share in bones.items():
        weights[skeleton.INDEX[name.replace("_R", ".R").replace("_L", ".L")]] = share
    return weights


def test_thigh_is_untied_from_the_hand_beside_it():
    trusted = np.stack([row(thigh_R=1)] * 2)
    fixed = without_other_limbs(np.stack([row(thigh_R=0.4, hand_R=0.6), row(hand_R=1)]), trusted)
    np.testing.assert_allclose(fixed, trusted)


def test_skin_the_trusted_weights_do_not_put_on_another_limb_is_left_alone():
    weights = np.stack([row(upper_arm_L=1), row(thigh_L=0.5, thigh_R=0.5)])
    trusted = np.stack([row(shoulder_L=1), row(thigh_L=0.6, thigh_R=0.4)])
    np.testing.assert_allclose(without_other_limbs(weights, trusted), weights)
