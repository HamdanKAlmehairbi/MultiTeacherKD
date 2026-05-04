from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


def _build_train_transform(augmentation):
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if augmentation == "heavy":
        ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    elif augmentation != "light":
        raise ValueError(f"unknown augmentation: {augmentation}")
    ops.extend([transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    return transforms.Compose(ops)


def build_cifar100_loaders(root, batch_size, num_workers, pin_memory,
                           augmentation="light", sampler_weights=None,
                           persistent_workers=None):
    train_tf = _build_train_transform(augmentation)
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    train_set = datasets.CIFAR100(root=root, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR100(root=root, train=False, download=True, transform=test_tf)
    # persistent_workers only makes sense when num_workers > 0
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    pw = bool(persistent_workers and num_workers > 0)
    if sampler_weights is not None:
        sampler = WeightedRandomSampler(weights=sampler_weights,
                                        num_samples=len(train_set),
                                        replacement=True)
        train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler,
                                  num_workers=num_workers, pin_memory=pin_memory,
                                  drop_last=True, persistent_workers=pw)
    else:
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory,
                                  drop_last=True, persistent_workers=pw)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             persistent_workers=pw)
    return train_loader, test_loader
