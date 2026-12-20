from torchvision.transforms import v2, InterpolationMode
import torch
import yaml


class Transformations:

    def __init__(self, config_path):

        with open(config_path, "r") as file:
            self.config = yaml.safe_load(file)

        self.image_size = self.config["data"]["image_size"]

    def get_transformations(self, train=True):

        transform_list = [
            v2.Resize(
                size=(self.image_size, self.image_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True
            )
        ]

        if train:

            transform_list.extend([

                v2.RandomHorizontalFlip(p=0.5),

                v2.RandomRotation(
                    degrees=15,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0
                ),

                v2.RandomPhotometricDistort(
                    brightness=(0.8, 1.2),
                    contrast=(0.8, 1.2),
                    saturation=(0.8, 1.2),
                    hue=(-0.05, 0.05),
                    p=0.5
                )

            ])

        transform_list.append(
            v2.ToDtype(torch.float32, scale=True)
        )

        return v2.Compose(transform_list)


if __name__ == "__main__":

    transformations = Transformations("config/config.yaml")

    train_transform = transformations.get_transformations(train=True)
    eval_transform = transformations.get_transformations(train=False)

    print(train_transform)
    print(eval_transform)