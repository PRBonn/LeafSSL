from torchvision.transforms import v2
import random


def random_posterize(img, min_bits, max_bits):
    bits = random.randint(min_bits, max_bits)
    return v2.functional.posterize(img, bits)

min_posterize_bits = 3
max_posterize_bits = 5
posterize_p=0.5
affine_degrees=10
affine_translate=0.1
affine_p=0.3

MoummadTransform = v2.Compose(
    [
        v2.RandomApply(
            [
                v2.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.2,
                    hue=0.1,
                )
            ],
            p=0.8,
        ),
        v2.RandomApply(
            [
                v2.Lambda(lambda img: random_posterize(img, min_posterize_bits, max_posterize_bits))
            ],
            p=posterize_p,
        ),
        v2.RandomApply(
            [
                v2.RandomAffine(
                    degrees=affine_degrees,
                    translate=(affine_translate, affine_translate),
                )
            ],
            p=affine_p,
        ),
    ]
)